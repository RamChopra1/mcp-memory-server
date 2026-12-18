"""The MCP server: wires the job and memory stores to MCP tools and resources."""

from __future__ import annotations

import argparse
import functools
import json
import logging
import os
from collections.abc import Awaitable, Callable
from typing import Annotated, Any

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from . import __version__
from .db import DEFAULT_DB_PATH, connect
from .embedders import EMBEDDER_CHOICES, Embedder, make_embedder
from .extract import EXTRACTOR_CHOICES, Extractor, make_extractor
from .jobboards import Board, BoardResult, JobListing
from .jobboards import find_jobs as search_boards
from .jobs import Clock, Contact, JobStore, Posting, Status, utc_now
from .memory import Memory, MemoryStore, Mode, RecallHit, RememberResult
from .resumes import Document, JobDescription, Kind, ResumeStore, read_resume_file, unsupported_claims

INSTRUCTIONS = (
    "Tools for a job hunt. Postings, contacts and deadlines are structured records. "
    "Memory is for everything else the user tells you that should survive across sessions "
    "(preferences, plans, who said what). Call `recall` before answering questions about "
    "the user's past statements, and `remember` when they share a durable fact."
)


class FindJobsResult(BaseModel):
    companies: list[BoardResult]  # which board each company was found on, or why not
    jobs: list[JobListing]
    saved: list[Posting]  # postings added because save=True
    more: int  # matching jobs left out by ``limit``


class TailoringPack(BaseModel):
    posting: Posting
    job_description: str | None  # None: ask the user to paste it, then set_job_description
    base_resume: str
    saved_resume: str | None  # latest tailored resume for this posting, if any
    saved_cover_letter: str | None
    related_memories: list[str]  # what the user said before about this company or role
    instructions: str


class SavedDocument(BaseModel):
    document: Document
    file: str  # markdown file written for the user to review and turn into a PDF
    unsupported_claims: list[str]  # numbers and names that are not in the base resume
    apply_url: str | None


TAILOR_INSTRUCTIONS = (
    "Rewrite the base resume for this job: lead with the experience that matches the job, reuse the "
    "job's own words where they truly describe the user's work, and keep it to one page in markdown. "
    "Never add a skill, tool, employer, title, date or number that is not in the base resume. Then "
    "call save_application_document. If it reports unsupported_claims, remove them or ask the user "
    "whether they are true. Show the user the result; they submit the application themselves."
)


IsoDate = Annotated[str, Field(description="ISO date, YYYY-MM-DD, e.g. 2026-01-20")]


def create_server(
    db_path: str = ":memory:",
    embedder: Embedder | None = None,
    clock: Clock = utc_now,
    extractor: Extractor | None = None,
    http: httpx.AsyncClient | None = None,
    files_dir: str | None = None,
) -> MCPServer:
    """Build the server around a SQLite file. ``:memory:`` is handy for tests."""
    conn = connect(db_path)
    jobs = JobStore(conn, clock)
    memory = MemoryStore(conn, embedder, clock, extractor)
    resumes = ResumeStore(conn, clock, files_dir)
    mcp = MCPServer("jobhunt", instructions=INSTRUCTIONS, version=__version__)

    def tool(fn: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        """Register a tool; a ValueError from the stores becomes a readable tool error.

        The SDK hides the text of unexpected exceptions from the model. ToolError is
        the sanctioned way to say "you called this wrong", so the model can self-correct.
        """

        @functools.wraps(fn)
        async def guarded(*args: Any, **kwargs: Any) -> Any:
            try:
                return await fn(*args, **kwargs)
            except ValueError as exc:
                raise ToolError(str(exc)) from exc

        return mcp.tool()(guarded)

    # -- postings -----------------------------------------------------------------

    @tool
    async def add_posting(
        company: str,
        role: str,
        link: str | None = None,
        location: str | None = None,
        deadline: IsoDate | None = None,
        status: Status = "saved",
        notes: str = "",
    ) -> Posting:
        """Save a job posting the user is considering or has applied to."""
        return jobs.add_posting(company, role, link, location, deadline, status, notes)

    @tool
    async def update_posting(
        posting_id: int,
        company: str | None = None,
        role: str | None = None,
        link: str | None = None,
        location: str | None = None,
        deadline: IsoDate | None = None,
        status: Status | None = None,
        notes: Annotated[str | None, Field(description="Replaces the existing notes")] = None,
    ) -> Posting:
        """Change fields of a saved posting. Only the fields you pass are changed."""
        return jobs.update_posting(
            posting_id,
            company=company,
            role=role,
            link=link,
            location=location,
            deadline=deadline,
            status=status,
            notes=notes,
        )

    @tool
    async def list_postings(status: Status | None = None, company: str | None = None) -> list[Posting]:
        """List saved postings, optionally filtered by status or by company name (substring)."""
        return jobs.list_postings(status, company)

    @tool
    async def search_postings(query: str) -> list[Posting]:
        """Find postings whose company, role, location or notes contain the text."""
        return jobs.search_postings(query)

    @tool
    async def upcoming_deadlines(
        within_days: Annotated[int, Field(ge=0, le=3650, description="Look-ahead window in days")] = 14,
    ) -> list[Posting]:
        """Postings that are still open and have a deadline from today through the next N days."""
        return jobs.upcoming_deadlines(within_days)

    @tool
    async def find_jobs(
        companies: Annotated[
            list[str],
            Field(
                min_length=1,
                max_length=20,
                description="Company names or job-board slugs, e.g. ['shopify', 'cohere']",
            ),
        ],
        keywords: Annotated[
            str | None,
            Field(
                description="Comma-separated alternatives matched against the title, e.g. 'intern, new grad'"
            ),
        ] = None,
        location: Annotated[str | None, Field(description="e.g. 'Toronto' or 'remote'")] = None,
        board: Annotated[Board | None, Field(description="Only this board; default tries all three")] = None,
        save: Annotated[bool, Field(description="Also save new matches as postings")] = False,
        limit: Annotated[int, Field(ge=1, le=100)] = 25,
    ) -> FindJobsResult:
        """Look up open roles at the given companies on their public Greenhouse, Lever or Ashby job
        boards. Jobs already saved as postings are marked ``already_saved``. Companies not on any of
        these boards come back with an error; search the web for those instead."""
        client = http or httpx.AsyncClient(timeout=15.0, follow_redirects=True)
        try:
            results, found = await search_boards(client, companies, keywords, location, board)
        finally:
            if http is None:
                await client.aclose()
        known = {p.link for p in jobs.list_postings() if p.link}
        for job in found:
            job.already_saved = job.url in known
        shown = found[:limit]
        saved = []
        if save:
            for job in shown:
                if not job.already_saved:
                    posting = jobs.add_posting(
                        job.company, job.title, job.url, job.location, notes=f"Found on {job.board}"
                    )
                    if job.description:
                        resumes.set_description(posting.id, job.description, job.board)
                    saved.append(posting)
                    job.already_saved = True
        return FindJobsResult(companies=results, jobs=shown, saved=saved, more=len(found) - len(shown))

    # -- resume and applications -------------------------------------------------

    @tool
    async def import_resume(
        path: Annotated[
            str, Field(description="Path to a .pdf, .md or .txt resume, e.g. ~/Documents/resume.pdf")
        ],
    ) -> Document:
        """Read the user's resume from a file and keep it as their base resume."""
        return resumes.save_base(read_resume_file(path))

    @tool
    async def save_resume(text: str) -> Document:
        """Keep pasted resume text as the user's base resume (replaces the previous one)."""
        return resumes.save_base(text)

    @tool
    async def get_resume() -> Document:
        """The user's base resume."""
        base = resumes.base()
        if base is None:
            raise ValueError("No resume yet: call import_resume with a file path, or save_resume with text")
        return base

    @tool
    async def set_job_description(posting_id: int, text: str) -> JobDescription:
        """Store the full job description for a saved posting (e.g. pasted by the user)."""
        jobs.get_posting(posting_id)
        return resumes.set_description(posting_id, text, "user")

    @tool
    async def tailoring_pack(posting_id: int) -> TailoringPack:
        """Everything needed to tailor a resume and cover letter to one saved posting: the posting,
        its job description, the base resume, earlier tailored versions, related memories, and
        instructions. Write the tailored text yourself, then call save_application_document."""
        posting = jobs.get_posting(posting_id)
        base = resumes.base()
        if base is None:
            raise ValueError("No resume yet: call import_resume with a file path, or save_resume with text")
        description = resumes.description(posting_id)
        resume, letter = resumes.latest(posting_id, "resume"), resumes.latest(posting_id, "cover_letter")
        hits = memory.recall(f"{posting.company} {posting.role}", 5)
        return TailoringPack(
            posting=posting,
            job_description=description.text if description else None,
            base_resume=base.text,
            saved_resume=resume.text if resume else None,
            saved_cover_letter=letter.text if letter else None,
            related_memories=[hit.memory.text for hit in hits],
            instructions=TAILOR_INSTRUCTIONS,
        )

    @tool
    async def save_application_document(posting_id: int, kind: Kind, text: str) -> SavedDocument:
        """Save a tailored resume or cover letter for a posting and write it to a markdown file.
        Flags numbers and names that the base resume does not contain, so nothing is invented."""
        posting = jobs.get_posting(posting_id)
        base = resumes.base()
        if base is None:
            raise ValueError("No resume yet: call import_resume with a file path, or save_resume with text")
        allowed = "\n".join([base.text, posting.company, posting.role, posting.location or ""])
        document, path = resumes.save_for_posting(posting, kind, text)
        return SavedDocument(
            document=document,
            file=str(path),
            unsupported_claims=unsupported_claims(allowed, text),
            apply_url=posting.link,
        )

    # -- contacts -----------------------------------------------------------------

    @tool
    async def add_contact(
        name: str,
        company: str | None = None,
        how_met: str | None = None,
        last_contact: IsoDate | None = None,
        notes: str = "",
    ) -> Contact:
        """Save a person met during the job hunt (recruiter, referrer, interviewer)."""
        return jobs.add_contact(name, company, how_met, last_contact, notes)

    @tool
    async def update_contact(
        contact_id: int,
        name: str | None = None,
        company: str | None = None,
        how_met: str | None = None,
        last_contact: IsoDate | None = None,
        notes: Annotated[str | None, Field(description="Replaces the existing notes")] = None,
    ) -> Contact:
        """Change fields of a saved contact, e.g. set last_contact after talking to them."""
        return jobs.update_contact(
            contact_id,
            name=name,
            company=company,
            how_met=how_met,
            last_contact=last_contact,
            notes=notes,
        )

    @tool
    async def list_contacts(company: str | None = None) -> list[Contact]:
        """List saved contacts, optionally only those at a company (substring match)."""
        return jobs.list_contacts(company)

    # -- memory -------------------------------------------------------------------

    @tool
    async def remember(
        text: Annotated[
            str, Field(description="One self-contained fact, e.g. 'Acme deadline moved to Jan 20'")
        ],
        tags: list[str] | None = None,
        subject: Annotated[
            str | None,
            Field(
                description="Short key for what the fact is about, e.g. 'acme deadline'. A new "
                "memory with the same subject replaces the old one. Pass it for facts that can change."
            ),
        ] = None,
    ) -> RememberResult:
        """Store a fact for later sessions. If it updates an earlier fact on the same subject,
        the older memory is marked superseded and no longer returned by recall."""
        return memory.remember(text, tags, source="mcp", subject=subject)

    @tool
    async def recall(
        query: Annotated[str, Field(description="What to look for, in natural language")],
        k: Annotated[int, Field(ge=1, le=50, description="Maximum memories to return")] = 5,
        mode: Annotated[
            Mode | None,
            Field(
                description="keyword (BM25), embedding, or hybrid. Default: hybrid if embeddings are set up"
            ),
        ] = None,
        recency_days: Annotated[
            float | None,
            Field(
                gt=0,
                description="If set, prefer newer memories: scores are scaled by exp(-age_days/recency_days)",
            ),
        ] = None,
        tag: str | None = None,
    ) -> list[RecallHit]:
        """Search long-term memory. Returns the best-matching current memories, highest score first."""
        return memory.recall(query, k, mode, recency_days, tag)

    @tool
    async def forget(memory_id: int) -> Memory:
        """Permanently delete a memory by id (see list_memories). Returns the deleted memory."""
        return memory.forget(memory_id)

    @tool
    async def list_memories(
        tag: str | None = None,
        include_superseded: Annotated[bool, Field(description="Also show replaced memories")] = False,
        limit: Annotated[int, Field(ge=1, le=500)] = 50,
    ) -> list[Memory]:
        """List memories, newest first, optionally only those with a tag."""
        return memory.list_memories(tag, include_superseded, limit)

    # -- resources ----------------------------------------------------------------

    @mcp.resource("jobs://postings", name="postings", mime_type="application/json")
    async def postings_resource() -> str:
        """All saved postings as JSON."""
        return json.dumps([p.model_dump() for p in jobs.list_postings()], indent=2)

    @mcp.resource("jobs://deadlines", name="deadlines", mime_type="application/json")
    async def deadlines_resource() -> str:
        """Open postings with a deadline in the next 30 days, soonest first, as JSON."""
        return json.dumps([p.model_dump() for p in jobs.upcoming_deadlines(30)], indent=2)

    return mcp


def main(argv: list[str] | None = None) -> None:
    """Entry point for the ``jobhunt-mcp`` command."""
    parser = argparse.ArgumentParser(prog="jobhunt-mcp", description="Job hunt MCP server with memory.")
    parser.add_argument("--db", default=os.environ.get("JOBHUNT_DB", DEFAULT_DB_PATH), help="SQLite file")
    parser.add_argument(
        "--embedder",
        choices=EMBEDDER_CHOICES,
        default=None,
        help="memory embedder (default: $JOBHUNT_EMBEDDER or none = keyword search only)",
    )
    parser.add_argument(
        "--extractor",
        choices=EXTRACTOR_CHOICES,
        default=None,
        help="fact extractor for remember (default: $JOBHUNT_EXTRACTOR or none = word-overlap heuristic)",
    )
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="streamable-http only")
    parser.add_argument("--port", type=int, default=8000, help="streamable-http only")
    args = parser.parse_args(argv)

    # stdout carries the protocol on stdio, so logs go to stderr (the default handler).
    logging.basicConfig(level=logging.INFO)
    server = create_server(args.db, make_embedder(args.embedder), extractor=make_extractor(args.extractor))
    if args.transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
