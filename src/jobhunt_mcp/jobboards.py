"""Find open roles on company job boards through their public, documented JSON APIs.

Many companies host their careers page on Greenhouse, Lever or Ashby, and each of those offers a
public read-only API for the company's open jobs (no key, no scraping):

- Greenhouse: https://boards-api.greenhouse.io/v1/boards/{slug}/jobs
- Lever:      https://api.lever.co/v0/postings/{slug}?mode=json
- Ashby:      https://api.ashbyhq.com/posting-api/job-board/{slug}

The slug is usually the company name in lowercase ("shopify"); it is the last part of the
company's careers URL on that board.
"""

from __future__ import annotations

import asyncio
import html
import re
from collections.abc import Callable
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

Board = Literal["greenhouse", "lever", "ashby"]
BOARDS: tuple[Board, ...] = ("greenhouse", "lever", "ashby")


class JobListing(BaseModel):
    company: str
    title: str
    location: str | None = None
    url: str
    board: Board
    remote: bool = False
    already_saved: bool = False
    # kept for saving with the posting, left out of tool output (it can be pages long)
    description: str | None = Field(default=None, exclude=True)


class BoardResult(BaseModel):
    company: str
    board: Board | None = None  # None: the company was not found on any board tried
    error: str | None = None


def slugify(company: str) -> str:
    return re.sub(r"[^a-z0-9-]", "", company.lower().replace(" ", ""))


def board_url(board: Board, slug: str) -> str:
    return {
        "greenhouse": f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true",
        "lever": f"https://api.lever.co/v0/postings/{slug}?mode=json",
        "ashby": f"https://api.ashbyhq.com/posting-api/job-board/{slug}",
    }[board]


def html_to_text(markup: str) -> str:
    """Plain text from job-board HTML (Greenhouse escapes it once more)."""
    text = html.unescape(html.unescape(markup))
    text = re.sub(r"(?i)<br\s*/?>|</p>|</li>|</h\d>", "\n", text)
    text = re.sub(r"(?i)<li[^>]*>", "- ", text)
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def _greenhouse(company: str, data: Any) -> list[JobListing]:
    out = []
    for job in data.get("jobs", []):
        location = (job.get("location") or {}).get("name")
        out.append(
            JobListing(
                company=company,
                title=job.get("title", ""),
                location=location,
                url=job.get("absolute_url", ""),
                board="greenhouse",
                remote="remote" in (location or "").lower(),
                description=html_to_text(job["content"]) if job.get("content") else None,
            )
        )
    return out


def _lever(company: str, data: Any) -> list[JobListing]:
    out = []
    for job in data if isinstance(data, list) else []:
        categories = job.get("categories") or {}
        location = categories.get("location")
        out.append(
            JobListing(
                company=company,
                title=job.get("text", ""),
                location=location,
                url=job.get("hostedUrl", ""),
                board="lever",
                remote=job.get("workplaceType") == "remote" or "remote" in (location or "").lower(),
                description="\n\n".join(
                    p for p in (job.get("descriptionPlain"), job.get("additionalPlain")) if p
                )
                or None,
            )
        )
    return out


def _ashby(company: str, data: Any) -> list[JobListing]:
    out = []
    for job in data.get("jobs", []):
        if job.get("isListed") is False:
            continue
        out.append(
            JobListing(
                company=company,
                title=job.get("title", ""),
                location=job.get("location"),
                url=job.get("jobUrl", ""),
                board="ashby",
                remote=bool(job.get("isRemote")),
                description=job.get("descriptionPlain"),
            )
        )
    return out


_PARSERS: dict[Board, Callable[[str, Any], list[JobListing]]] = {
    "greenhouse": _greenhouse,
    "lever": _lever,
    "ashby": _ashby,
}


async def fetch_company(
    client: httpx.AsyncClient, company: str, board: Board | None = None
) -> tuple[BoardResult, list[JobListing]]:
    """All open jobs for one company. Without ``board``, tries each board until one knows it."""
    slug = slugify(company)
    if not slug:
        return BoardResult(company=company, error="empty company name"), []
    last_error = None
    for name in (board,) if board else BOARDS:
        try:
            response = await client.get(board_url(name, slug))
        except httpx.HTTPError as exc:
            last_error = f"{name}: {type(exc).__name__}"
            continue
        if response.status_code == 404:
            continue  # not on this board
        if response.status_code >= 400:
            last_error = f"{name}: HTTP {response.status_code}"
            continue
        try:
            jobs = _PARSERS[name](company, response.json())
        except (ValueError, AttributeError):
            last_error = f"{name}: unexpected reply"
            continue
        return BoardResult(company=company, board=name), jobs
    return BoardResult(company=company, error=last_error), []


def matches(job: JobListing, keywords: str | None, location: str | None) -> bool:
    """``keywords``: comma-separated alternatives; every word of one alternative must be in the
    title ("ml intern, machine learning" matches "ML Intern, Summer" and "Machine Learning Engineer").
    ``location``: substring of the location; "remote" also matches jobs flagged remote."""
    if keywords:
        title = set(re.findall(r"[a-z0-9+#]+", job.title.lower()))
        options = [re.findall(r"[a-z0-9+#]+", k.lower()) for k in keywords.split(",")]
        if not any(words and all(w in title for w in words) for words in options):
            return False
    if location:
        wanted = location.lower().strip()
        if wanted not in (job.location or "").lower() and not (wanted == "remote" and job.remote):
            return False
    return True


async def find_jobs(
    client: httpx.AsyncClient,
    companies: list[str],
    keywords: str | None = None,
    location: str | None = None,
    board: Board | None = None,
) -> tuple[list[BoardResult], list[JobListing]]:
    fetched = await asyncio.gather(*(fetch_company(client, c, board) for c in companies))
    results = [result for result, _ in fetched]
    jobs = [job for _, found in fetched for job in found if matches(job, keywords, location)]
    return results, jobs
