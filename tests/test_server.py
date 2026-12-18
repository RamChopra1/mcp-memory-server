"""The MCP server, driven through real MCP client sessions."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

from jobhunt_mcp.embedders import FakeEmbedder
from jobhunt_mcp.server import create_server

EXPECTED_TOOLS = {
    "add_posting",
    "update_posting",
    "list_postings",
    "search_postings",
    "upcoming_deadlines",
    "find_jobs",
    "import_resume",
    "save_resume",
    "get_resume",
    "set_job_description",
    "tailoring_pack",
    "save_application_document",
    "add_contact",
    "update_contact",
    "list_contacts",
    "remember",
    "recall",
    "forget",
    "list_memories",
}

pytestmark = pytest.mark.anyio


@pytest.fixture
async def client(clock):
    async with Client(create_server(":memory:", FakeEmbedder(), clock)) as c:
        yield c


async def test_lists_all_tools_with_schemas(client):
    listing = await client.list_tools()
    tools = {t.name: t for t in listing.tools}
    assert set(tools) == EXPECTED_TOOLS
    for tool in tools.values():
        assert tool.description, f"{tool.name} has no description"
        assert tool.input_schema["type"] == "object"
    add = tools["add_posting"].input_schema
    assert add["required"] == ["company", "role"]
    assert "applied" in add["properties"]["status"]["enum"]
    assert tools["recall"].input_schema["properties"]["k"]["maximum"] == 50
    assert tools["remember"].output_schema["properties"]["superseded_ids"]


async def test_job_tools_round_trip(client):
    added = await client.call_tool(
        "add_posting", {"company": "Acme", "role": "ML Intern", "deadline": "2026-12-20"}
    )
    assert not added.is_error
    assert added.structured_content["id"] == 1
    await client.call_tool("add_posting", {"company": "Globex", "role": "Data Intern", "status": "applied"})

    updated = await client.call_tool("update_posting", {"posting_id": 2, "notes": "referred by Sam"})
    assert updated.structured_content["notes"] == "referred by Sam"
    assert updated.structured_content["status"] == "applied"

    listed = await client.call_tool("list_postings", {"status": "applied"})
    assert [p["company"] for p in listed.structured_content["result"]] == ["Globex"]
    found = await client.call_tool("search_postings", {"query": "referred"})
    assert [p["company"] for p in found.structured_content["result"]] == ["Globex"]
    soon = await client.call_tool("upcoming_deadlines", {"within_days": 7})
    assert [p["company"] for p in soon.structured_content["result"]] == ["Acme"]


async def test_contact_tools(client):
    await client.call_tool("add_contact", {"name": "Priya Nair", "company": "Acme", "how_met": "career fair"})
    await client.call_tool("update_contact", {"contact_id": 1, "last_contact": "2026-12-10"})
    listed = await client.call_tool("list_contacts", {"company": "acme"})
    [contact] = listed.structured_content["result"]
    assert contact["last_contact"] == "2026-12-10"
    assert contact["how_met"] == "career fair"


async def test_memory_tools_with_supersede(client):
    first = await client.call_tool(
        "remember", {"text": "Acme application deadline is Jan 15", "tags": ["acme"]}
    )
    assert first.structured_content["superseded_ids"] == []
    second = await client.call_tool("remember", {"text": "Acme deadline moved to Jan 20"})
    assert second.structured_content["superseded_ids"] == [1]

    recalled = await client.call_tool("recall", {"query": "when is the Acme deadline", "k": 3})
    hits = recalled.structured_content["result"]
    assert [h["memory"]["text"] for h in hits] == ["Acme deadline moved to Jan 20"]

    listed = await client.call_tool("list_memories", {"include_superseded": True})
    assert [m["id"] for m in listed.structured_content["result"]] == [2, 1]

    forgotten = await client.call_tool("forget", {"memory_id": 2})
    assert forgotten.structured_content["id"] == 2
    again = await client.call_tool("recall", {"query": "acme deadline", "mode": "keyword"})
    assert [h["memory"]["id"] for h in again.structured_content["result"]] == [1]


async def test_errors_are_readable_by_the_model(client):
    bad_date = await client.call_tool("add_posting", {"company": "Acme", "role": "x", "deadline": "Jan 5"})
    assert bad_date.is_error
    assert "ISO date" in bad_date.content[0].text

    missing = await client.call_tool("forget", {"memory_id": 404})
    assert missing.is_error
    assert "No memory with id 404" in missing.content[0].text

    invalid = await client.call_tool("add_posting", {"company": "Acme"})  # role missing
    assert invalid.is_error

    bad_enum = await client.call_tool("add_posting", {"company": "A", "role": "B", "status": "dreaming"})
    assert bad_enum.is_error


async def test_keyword_only_server_explains_missing_embedder(clock):
    async with Client(create_server(":memory:", None, clock)) as c:
        await c.call_tool("remember", {"text": "Acme recruiter is Priya"})
        ok = await c.call_tool("recall", {"query": "recruiter"})
        assert not ok.is_error
        hybrid = await c.call_tool("recall", {"query": "recruiter", "mode": "hybrid"})
        assert hybrid.is_error
        assert "needs an embedder" in hybrid.content[0].text


async def test_resources(client):
    listing = await client.list_resources()
    assert {str(r.uri) for r in listing.resources} == {"jobs://postings", "jobs://deadlines"}

    await client.call_tool("add_posting", {"company": "Acme", "role": "ML", "deadline": "2026-12-20"})
    await client.call_tool("add_posting", {"company": "Far", "role": "ML", "deadline": "2027-06-01"})
    postings = await client.read_resource("jobs://postings")
    assert [p["company"] for p in json.loads(postings.contents[0].text)] == ["Acme", "Far"]
    deadlines = await client.read_resource("jobs://deadlines")
    assert [p["company"] for p in json.loads(deadlines.contents[0].text)] == ["Acme"]


def _console_script() -> str:
    found = shutil.which("jobhunt-mcp", path=str(Path(sys.executable).parent))
    assert found, "jobhunt-mcp console script is not installed in this environment"
    return found


async def test_jobhunt_mcp_command_serves_over_stdio(tmp_path):
    """Start the real `jobhunt-mcp` process and talk to it like Claude Desktop would."""
    params = StdioServerParameters(
        command=_console_script(),
        args=["--db", str(tmp_path / "jobhunt.db"), "--embedder", "fake"],
    )
    async with Client(params) as c:
        listing = await c.list_tools()
        assert {t.name for t in listing.tools} == EXPECTED_TOOLS
        await c.call_tool("remember", {"text": "Initech role pays $130k"})
        hit = await c.call_tool("recall", {"query": "Initech pay"})
        assert hit.structured_content["result"][0]["memory"]["text"] == "Initech role pays $130k"
    assert (tmp_path / "jobhunt.db").exists()


async def test_data_survives_a_server_restart(tmp_path):
    params = StdioServerParameters(command=_console_script(), args=["--db", str(tmp_path / "j.db")])
    async with Client(params) as c:
        await c.call_tool("add_posting", {"company": "Acme", "role": "ML Intern"})
    async with Client(params) as c:
        listed = await c.call_tool("list_postings", {})
    assert [p["company"] for p in listed.structured_content["result"]] == ["Acme"]
