# Job Hunt MCP Server with Memory: plan

An MCP server that gives any MCP client (Claude Desktop, Claude Code, others) tools for a job hunt:
saved postings, deadlines, contacts, notes, plus a memory layer that remembers facts across
sessions. Then a benchmark that measures whether the agent recalls the right memory, with ablations.

## Why (evidence)

- DataRobot "MCP Memory Intern": "Building and improving MCP servers and clients", "Experimenting
  with agent memory"; strong plus "You have built or used an MCP server or client, even a small one."
- Thirdlayer (YC): "A searchable, self-updating memory store for continuously learning agents."
- Cognisos: "Run and analyze memory/recall benchmarks", "ablations".
- ShyftLabs (Toronto): "Work with MCP servers", "persistent memory and state-management".
- X intern posts: "MCP + memory + tool integrations".

## 1. Requirements

Functional
- R1 MCP server over stdio (and streamable HTTP option) using the official Python MCP SDK.
- R2 Job hunt tools: add/update/list/search postings (company, role, link, location, deadline,
  status, notes), contacts (name, company, how met, last contact), upcoming deadlines.
- R3 Memory tools: `remember(text, tags)`, `recall(query, k)`, `forget(id)`, `list_memories(tag)`;
  memory items have created/updated time, source, and supersede older facts on conflict
  (for example "deadline moved to Jan 20").
- R4 Retrieval modes: keyword (SQLite FTS5 BM25), embedding (local model), hybrid (reciprocal rank
  fusion), with recency weighting option.
- R5 Resources: `jobs://postings`, `jobs://deadlines` for clients that read resources.
- R6 Benchmark: synthetic multi-session histories with planted facts, updated facts and
  distractors; questions asked sessions later; measures recall@k of the right memory and
  end-to-end answer accuracy with a model; ablations across retrieval modes and with no memory.

Non-functional
- N1 Works with no embedding model installed (keyword mode), embeddings optional extra.
- N2 All data in one local SQLite file; nothing leaves the machine.
- N3 Tool descriptions and input schemas clear enough that a model calls them right
  (tested with the benchmark's tool-use accuracy).
- N4 Offline tests with a fake embedder and fake model.

## 2. Features (v1)

1. `jobhunt-mcp` command; install snippet for Claude Desktop / Claude Code config.
2. Tools listed in R2/R3 with JSON-schema inputs and structured outputs; clear errors.
3. Conflict handling: `remember` checks for a near-duplicate memory on the same subject and marks
   the older one superseded (kept for history, hidden from recall by default).
4. Benchmark CLI: `jobhunt-bench generate --n 100 --seed 1`, `jobhunt-bench run --mode hybrid`,
   `jobhunt-bench report` (table of recall@1/@5, accuracy, 95% CI, per question type:
   single fact, updated fact, multi-hop, temporal).
5. Embedders: `none`, `fake` (tests), `ollama` (e.g. nomic-embed-text), `sentence-transformers`.

## 3. Design

```
MCP client ──stdio/http──> server.py (FastMCP)
                              ├─ jobs.py    (postings, contacts, deadlines)  ─┐
                              └─ memory.py  (remember/recall/forget)          ├─> SQLite (+FTS5, vectors as blobs)
                                    └─ retrieval.py (bm25 | embed | hybrid+recency)
benchmark/: generator.py -> histories + questions ; runner.py -> recall + answer via model ; report.py
```

Layout
```
mcp-memory-server/
  pyproject.toml README.md PLAN.md NOTES.md LICENSE .env.example
  src/jobhunt_mcp/ server.py jobs.py memory.py retrieval.py embedders.py db.py
  src/jobhunt_bench/ generator.py runner.py report.py fake_llm.py
  tests/
```

Vectors: stored as float32 blobs; cosine search in numpy (fine up to ~50k memories).
Hybrid: reciprocal rank fusion (k=60) of BM25 and cosine lists; recency multiplies by
exp(-age_days/half_life).

## 4. Milestones

1. DB + jobs tools + memory with keyword mode + MCP server + tests.
2. Embedders + hybrid + conflict handling.
3. Benchmark generator + runner + report.
4. ram: connect it to Claude Desktop on the Mac for real use; run benchmark with local models.

## 5. Done when

- Offline tests pass; server starts and lists tools via the MCP SDK test client.
- Benchmark with fake embedder runs end to end and writes a results table.
