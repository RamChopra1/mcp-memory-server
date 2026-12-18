"""find_jobs against canned replies shaped like the three boards' documented APIs (no network)."""

from __future__ import annotations

import httpx
import pytest
from mcp import Client

from jobhunt_mcp.jobboards import JobListing, matches, slugify
from jobhunt_mcp.server import create_server

pytestmark = pytest.mark.anyio

GREENHOUSE = {
    "jobs": [
        {"id": 1, "title": "Machine Learning Intern", "absolute_url": "https://gh/1",
         "location": {"name": "Toronto, ON"}, "updated_at": "2026-12-01T00:00:00Z",
         "content": "&lt;p&gt;Build models in &lt;b&gt;PyTorch&lt;/b&gt;.&lt;/p&gt;"},
        {"id": 2, "title": "Senior Backend Engineer", "absolute_url": "https://gh/2",
         "location": {"name": "Remote - Canada"}},
    ],
    "meta": {"total": 2},
}  # fmt: skip
LEVER = [
    {"id": "a", "text": "ML Intern (Summer 2027)", "hostedUrl": "https://lever/a",
     "categories": {"location": "Vancouver", "commitment": "Intern"}, "workplaceType": "onsite"},
    {"id": "b", "text": "Data Scientist", "hostedUrl": "https://lever/b",
     "categories": {"location": "Anywhere"}, "workplaceType": "remote"},
]  # fmt: skip
ASHBY = {
    "apiVersion": "1",
    "jobs": [
        {"title": "AI Engineer Intern", "location": "Toronto", "jobUrl": "https://ashby/x",
         "isRemote": False, "isListed": True, "employmentType": "Intern"},
        {"title": "Hidden Intern", "location": "Toronto", "jobUrl": "https://ashby/y", "isListed": False},
    ],
}  # fmt: skip


def handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if url == "https://boards-api.greenhouse.io/v1/boards/acme/jobs?content=true":
        return httpx.Response(200, json=GREENHOUSE)
    if url == "https://api.lever.co/v0/postings/globex?mode=json":
        return httpx.Response(200, json=LEVER)
    if url == "https://api.ashbyhq.com/posting-api/job-board/initech":
        return httpx.Response(200, json=ASHBY)
    return httpx.Response(404, json={"error": "not found"})


@pytest.fixture
async def client(clock):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with Client(create_server(":memory:", None, clock, http=http)) as c:
        yield c


async def call(client, **args):
    result = await client.call_tool("find_jobs", args)
    assert not result.is_error, result
    return result.structured_content


async def test_finds_each_board_and_reports_unknown_companies(client):
    out = await call(client, companies=["Acme", "Globex", "Initech", "Nowhere Inc"])
    boards = {c["company"]: c["board"] for c in out["companies"]}
    assert boards == {"Acme": "greenhouse", "Globex": "lever", "Initech": "ashby", "Nowhere Inc": None}
    titles = {j["title"] for j in out["jobs"]}
    assert "Hidden Intern" not in titles and len(titles) == 5


async def test_filters_by_keywords_and_location(client):
    out = await call(client, companies=["Acme", "Globex", "Initech"], keywords="intern", location="toronto")
    assert sorted(j["title"] for j in out["jobs"]) == ["AI Engineer Intern", "Machine Learning Intern"]
    remote = await call(client, companies=["Acme", "Globex"], location="remote")
    assert sorted(j["title"] for j in remote["jobs"]) == ["Data Scientist", "Senior Backend Engineer"]


async def test_save_adds_postings_once(client):
    first = await call(client, companies=["Acme"], keywords="intern", save=True)
    assert [p["role"] for p in first["saved"]] == ["Machine Learning Intern"]
    again = await call(client, companies=["Acme"], keywords="intern", save=True)
    assert again["saved"] == [] and again["jobs"][0]["already_saved"]
    listed = await client.call_tool("list_postings", {})
    assert len(listed.structured_content["result"]) == 1


async def test_limit_reports_how_many_more(client):
    out = await call(client, companies=["Acme", "Globex"], limit=1)
    assert len(out["jobs"]) == 1 and out["more"] == 3


def test_keyword_alternatives_need_all_their_words():
    job = JobListing(company="c", title="ML Intern, Summer", url="u", board="lever")
    assert matches(job, "ml intern", None)
    assert matches(job, "new grad, intern", None)
    assert not matches(job, "data intern", None)


def test_slugify():
    assert slugify("Hugging Face") == "huggingface" and slugify("  Shopify ") == "shopify"
