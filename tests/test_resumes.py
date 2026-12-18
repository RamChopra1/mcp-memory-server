"""Resume import, tailoring pack and the invented-claims check."""

from __future__ import annotations

import httpx
import pytest
from mcp import Client

from jobhunt_mcp.jobboards import html_to_text
from jobhunt_mcp.resumes import read_resume_file, unsupported_claims
from jobhunt_mcp.server import create_server

from .test_jobboards import handler

pytestmark = pytest.mark.anyio

BASE = """# Ram Example
## Experience
- Built a retrieval benchmark in Python with SQLite, 180 questions, 3 retrieval modes.
- Led a team of 4 on a Next.js app used by 10 students.
## Skills
Python, TypeScript, SQLite, React
"""


@pytest.fixture
async def client(clock, tmp_path):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with Client(create_server(":memory:", None, clock, http=http, files_dir=str(tmp_path))) as c:
        yield c


async def call(client, name, **args):
    result = await client.call_tool(name, args)
    assert not result.is_error, result
    return result.structured_content


def test_unsupported_claims_catches_new_numbers_and_tools():
    tailored = BASE.replace("team of 4", "team of 6") + "\nAlso: shipped models in PyTorch and Kubernetes.\n"
    assert unsupported_claims(BASE, tailored) == ["6", "kubernetes", "pytorch"]
    reworded = (
        "- Built a Python and SQLite retrieval benchmark: 180 questions, 3 modes.\n- Skills: React, Python"
    )
    assert unsupported_claims(BASE, reworded) == []


def test_reads_text_and_rejects_other_formats(tmp_path):
    md = tmp_path / "resume.md"
    md.write_text(BASE)
    assert read_resume_file(str(md)).startswith("# Ram Example")
    with pytest.raises(ValueError, match=r"\.pdf, \.md or \.txt"):
        docx = tmp_path / "resume.docx"
        docx.write_bytes(b"PK")
        read_resume_file(str(docx))


def test_reads_a_pdf(tmp_path):
    from pypdf import PdfWriter

    path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(path)
    with pytest.raises(ValueError, match="No text found"):
        read_resume_file(str(path))


def test_html_to_text():
    assert html_to_text(
        "&lt;p&gt;Hi &amp;amp; bye&lt;/p&gt;&lt;ul&gt;&lt;li&gt;Python&lt;/li&gt;&lt;/ul&gt;"
    ) == ("Hi & bye\n- Python")


async def test_tailoring_flow_end_to_end(client, tmp_path):
    error = await client.call_tool("tailoring_pack", {"posting_id": 1})
    assert error.is_error
    path = tmp_path / "resume.md"
    path.write_text(BASE)
    await call(client, "import_resume", path=str(path))
    found = await call(client, "find_jobs", companies=["Acme"], keywords="intern", save=True)
    posting_id = found["saved"][0]["id"]
    await call(client, "remember", text="I really want to work at Acme on ML models")

    pack = await call(client, "tailoring_pack", posting_id=posting_id)
    assert "PyTorch" in pack["job_description"] and pack["base_resume"].startswith("# Ram Example")
    assert pack["saved_resume"] is None and "Never add" in pack["instructions"]
    assert any("Acme" in m for m in pack["related_memories"])

    tailored = BASE + "- Trained models in PyTorch at Acme.\n"
    saved = await call(
        client, "save_application_document", posting_id=posting_id, kind="resume", text=tailored
    )
    assert saved["unsupported_claims"] == ["pytorch"]  # Acme is the posting's company: fine
    assert saved["apply_url"] == "https://gh/1"
    assert (tmp_path / saved["file"].split("/")[-1]).read_text().startswith("# Ram Example")
    again = await call(client, "tailoring_pack", posting_id=posting_id)
    assert again["saved_resume"].endswith("PyTorch at Acme.")


async def test_pasted_job_description(client):
    await call(client, "save_resume", text=BASE)
    await call(client, "add_posting", company="Globex", role="Data Intern")
    await call(client, "set_job_description", posting_id=1, text="We want SQL and dashboards.")
    pack = await call(client, "tailoring_pack", posting_id=1)
    assert pack["job_description"] == "We want SQL and dashboards."
