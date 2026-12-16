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

---

# v2 plan (draft, 2026-12-16)

Goal: turn the v1 benchmark into an evaluation a reviewer can trust, add one real ML component, and
compare models. Every claim in the README should come with a held-out number and a significance test.

## 1. Requirements

- V1 **Dev/test split.** `generate --split dev|test` uses disjoint seeds; prompts and thresholds are tuned
  on dev only. README numbers come from test.
- V2 **Paired significance.** For any two conditions on the same questions: paired cluster bootstrap of
  the accuracy difference (resample histories) and McNemar's exact test. `report --compare A B`.
- V3 **Harder data.** Implicit updates with no change words ("Acme pushed the deadline back a week" →
  the gold answer is computed), paraphrased questions, and a `--long` option with 500+ memories per
  history (more companies, more distractors). Template-based and seeded, so it stays offline and testable.
- V4 **LLM fact extraction.** Optional at `remember` time: a model turns text into
  `(entity, attribute, value)` triples; superseding uses the (entity, attribute) key. Off by default;
  falls back to the v1 heuristic. Benchmark condition `hybrid-extract`.
- V5 **Model comparison.** `run --model-name` recorded in results; report groups by model. Latency and
  tokens per answer recorded per question.
- V6 **Engineering.** GitHub Actions CI (pytest + ruff), badge; results summary at the top of README;
  architecture diagram; demo GIF.

## 2. Features

1. `jobhunt-bench generate --split test --difficulty hard [--long]`
2. `jobhunt-bench report --compare embedding keyword` → difference, 95% CI, McNemar p-value
3. `JOBHUNT_EXTRACTOR=ollama` for the server; `hybrid-extract` benchmark condition
4. Per-question `latency_ms`, `prompt_tokens`, `completion_tokens`; per-model report tables
5. CI workflow and README rework

## 3. Design

```
generator.py  ── difficulty: easy (v1) | hard (implicit updates, paraphrases) ; split → seed offset
memory.py     ── remember(): extractor? → triples → supersede on (entity, attribute) key
extract.py    ── Extractor protocol: none | fake (regex, tests) | ollama (JSON-mode prompt)
runner.py     ── records model name, latency, tokens
stats.py      ── paired_bootstrap(a, b, groups), mcnemar(a, b)
report.py     ── --compare, per-model tables
```

## 4. Done when

- Offline tests cover the hard generator, extractor (fake), paired stats (known cases) and CI passes.
- On ram's Mac: test-split table for llama3.1 8B and qwen3 8B, with `--compare` lines for the key claims.

## Not in v2 (maybe v3)

Public benchmark subset (LongMemEval/LoCoMo: check license and size first), cross-encoder reranker,
agentic query rewriting.
