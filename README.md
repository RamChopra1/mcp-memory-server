# jobhunt-mcp

[![tests](https://github.com/RamChopra1/mcp-memory-server/actions/workflows/tests.yml/badge.svg)](https://github.com/RamChopra1/mcp-memory-server/actions/workflows/tests.yml)

An [MCP](https://modelcontextprotocol.io) server that gives Claude Desktop, Claude Code or any
other MCP client tools for a job hunt (saved postings, contacts, deadlines) plus a **long-term
memory** that survives across sessions. A benchmark, `jobhunt-bench`, measures whether the right
memory comes back and whether the answer is right, with ablations over retrieval modes.

## At a glance

- **What:** an MCP server (job postings, contacts, deadlines, long-term memory) that plugs into
  Claude Desktop or Claude Code, plus a benchmark that measures whether memory actually helps.
- **Result so far:** with memory, a local 8B model (llama3.1) answers 66-75% of questions about
  earlier sessions correctly; without it, 1%. [Details below](#results-with-a-real-model-llama31-8b--nomic-embed-text-via-ollama-macbook-20-histories-180-questions).
- **v2 (hard test set):** 0.63 with hybrid memory. LLM fact extraction, checked against the note and with date math done in code, reaches 0.72 overall and 0.85 on updated facts (hybrid: 0.35); on a fresh unseen set, 0.65 vs 0.55 overall and 0.75 vs 0.25 on updates. [Details](#v2-results-held-out-hard-test-set-llama31-8b--nomic-embed-text-20-histories-180-questions).
- **v2 adds:** a held-out test split, harder data (updates worded as "pushed back a week"), paired
  significance tests, LLM fact extraction, and per-model latency and token costs.

```mermaid
flowchart LR
    C[MCP client<br/>Claude Desktop / Code] -- stdio or HTTP --> S[server.py]
    S --> J[jobs.py<br/>postings, contacts]
    S --> M[memory.py<br/>remember / recall / forget]
    M --> X[extract.py<br/>facts: entity, attribute, value]
    M --> R[retrieval.py<br/>BM25 + embeddings, RRF]
    J & M & X & R --> D[(SQLite<br/>FTS5, vectors, facts)]
    B[jobhunt-bench<br/>generate, run, report] --> M
```

## Why

Chat assistants forget everything between sessions, and "remember this" features are usually a
black box. This project is a small, inspectable version: one local SQLite file, three retrieval
modes you can compare, supersede-on-conflict so "deadline moved to Jan 20" replaces "Jan 15",
and a seeded benchmark so changes to retrieval can be measured instead of guessed.

Nothing leaves your machine. Embeddings are optional; with none configured, memory search is
SQLite FTS5 BM25.

## Install

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this repo> && cd mcp-memory-server
uv sync                      # core: keyword memory, no ML dependencies
uv run pytest                # all tests run offline
uv run jobhunt-mcp --help
```

Optional embedders:

| `JOBHUNT_EMBEDDER` | Needs |
| --- | --- |
| `none` (default) | nothing: keyword (BM25) search only |
| `ollama` | a running [Ollama](https://ollama.com) with `ollama pull nomic-embed-text` (override with `OLLAMA_EMBED_MODEL`, `OLLAMA_BASE_URL`) |
| `sentence-transformers` | `uv sync --extra sentence-transformers` (large download; model from `ST_MODEL`) |
| `fake` | nothing; a hashing embedder for tests and demos, not semantic |

Settings: `JOBHUNT_DB` (default `~/.jobhunt-mcp/jobhunt.db`), `JOBHUNT_EMBEDDER`, or the flags
`--db`, `--embedder`. See `.env.example`.

**Fact extraction (optional, off by default).** `JOBHUNT_EXTRACTOR=ollama` (or `--extractor ollama`)
makes `remember` ask a local model (`EXTRACTOR_MODEL`, default `llama3.1`, at `OLLAMA_BASE_URL`) for
`(entity, attribute, value)` facts. A new memory then supersedes active memories that hold the same
(entity, attribute), and relative updates ("pushed the deadline back a week") are resolved against
the known facts. Every proposed fact is checked against the note (company and value must appear in it), and
relative date changes are computed in code, not by the model. Facts show up in `recall` and `list_memories`. An explicit `subject` still wins; if
extraction fails or finds nothing, the word-overlap heuristic applies and the memory is stored anyway.

## Connect it to a client

The server speaks MCP over **stdio** by default. `uv --directory ... run jobhunt-mcp` works from
any working directory.

### Claude Desktop

Edit `claude_desktop_config.json` (macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`,
Windows: `%APPDATA%\Claude\claude_desktop_config.json`; or Settings > Developer > Edit Config) and add the server
under `mcpServers`. Use the absolute path to this folder and restart Claude Desktop:

```json
{
  "mcpServers": {
    "jobhunt": {
      "command": "uv",
      "args": ["--directory", "/ABSOLUTE/PATH/TO/mcp-memory-server", "run", "jobhunt-mcp"],
      "env": {
        "JOBHUNT_DB": "/Users/you/.jobhunt-mcp/jobhunt.db",
        "JOBHUNT_EMBEDDER": "ollama"
      }
    }
  }
}
```

Drop the `env` block (or set `JOBHUNT_EMBEDDER` to `none`) for keyword-only memory. If Claude
Desktop cannot find `uv`, use its full path (`which uv`) as `command`. This is the same shape the
MCP Python SDK writes with its own `mcp install` command.

### Claude Code

```bash
claude mcp add jobhunt -e JOBHUNT_EMBEDDER=ollama -- \
  uv --directory /ABSOLUTE/PATH/TO/mcp-memory-server run jobhunt-mcp
claude mcp list
```

Put the server name first: `-e` takes several values and would otherwise swallow it. Add
`--scope project` to write a shareable `.mcp.json` in the current project, or `--scope user` to
make it available everywhere.

### OpenCode

Add the server to `~/.config/opencode/opencode.jsonc` (all projects) or `opencode.jsonc` in a project,
then restart OpenCode ([docs](https://opencode.ai/docs/mcp-servers/)):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "jobhunt": {
        "type": "local",
        "command": ["uv", "--directory", "/ABSOLUTE/PATH/TO/mcp-memory-server", "run", "jobhunt-mcp"],
        "environment": { "JOBHUNT_EMBEDDER": "ollama", "JOBHUNT_EXTRACTOR": "ollama" }
      }
    }
  }
}
```

Older OpenCode versions have no `servers` level: put `"jobhunt": {...}` straight under `"mcp"` and add
`"enabled": true`.

### VS Code (Copilot agent mode)

Easiest: Command Palette > **MCP: Add Server** > **Add from another application**, which imports the
server from Claude Code or Claude Desktop if it is already set up there. Or add it by hand to
`~/.copilot/mcp-config.json` (all workspaces) or `.mcp.json` in a workspace
([docs](https://code.visualstudio.com/docs/agents/reference/mcp-configuration)):

```json
{
  "mcpServers": {
    "jobhunt": {
      "type": "stdio",
      "command": "uv",
      "args": ["--directory", "/ABSOLUTE/PATH/TO/mcp-memory-server", "run", "jobhunt-mcp"],
      "env": { "JOBHUNT_EMBEDDER": "ollama", "JOBHUNT_EXTRACTOR": "ollama" }
    }
  }
}
```

Then open Chat in **Agent** mode; the jobhunt tools appear in the tools list.

### Any other MCP client

Cursor, VS Code, Windsurf, Gemini CLI and others take the same command:
`uv --directory /ABSOLUTE/PATH/TO/mcp-memory-server run jobhunt-mcp`, with the same environment
variables. Point every client at the same `JOBHUNT_DB` and they share one memory: a deadline saved
in one app is known in the others.

### Streamable HTTP

```bash
uv run jobhunt-mcp --transport streamable-http --host 127.0.0.1 --port 8000
# endpoint: http://127.0.0.1:8000/mcp
claude mcp add --transport http jobhunt http://127.0.0.1:8000/mcp
```

## Tools

Structured output on every tool; bad input comes back as a readable tool error
(for example `deadline must be an ISO date like 2026-01-20, got 'Jan 5'`) so the model can retry.

| Tool | What it does |
| --- | --- |
| `add_posting` | Save a posting: company, role, link, location, deadline (ISO date), status, notes |
| `update_posting` | Change any fields of a posting by id |
| `list_postings` | List postings, filter by status or company |
| `search_postings` | Substring search over company, role, location, notes |
| `upcoming_deadlines` | Open postings with a deadline in the next N days (default 14) |
| `find_jobs` | Look up open roles at named companies on their public Greenhouse, Lever or Ashby job boards; filter by title keywords and location; `save=True` adds new matches as postings |
| `import_resume` / `save_resume` / `get_resume` | Keep the user's base resume (from a .pdf, .md or .txt file, or pasted text) |
| `set_job_description` | Store a pasted job description for a saved posting (`find_jobs` stores it automatically) |
| `tailoring_pack` | Posting, job description, base resume, earlier tailored versions, related memories and instructions, in one call |
| `save_application_document` | Save a tailored resume or cover letter, write it to a markdown file, and flag numbers and names the base resume does not contain |
| `add_contact` | Save a person: name, company, how met, last contact |
| `update_contact` | Change contact fields, e.g. after you talk to them |
| `list_contacts` | List contacts, optionally by company |
| `remember` | Store a fact (text, tags, optional `subject`); supersedes older facts on the same subject |
| `recall` | Search memory: `query`, `k`, `mode` (keyword / embedding / hybrid), `recency_days`, `tag` |
| `forget` | Delete a memory by id (memories it had superseded become active again) |
| `list_memories` | List memories newest first, filter by tag, optionally include superseded ones |

`find_jobs` uses each board's public, documented API (no key, no scraping). Many tech companies host
their careers page on one of the three; for the rest, `companies` comes back with `board: null` and the
model can fall back to web search. Try: "Check Shopify, Cohere and Wealthsimple for intern roles in
Toronto and save the new ones."

**Tailoring a resume.** The client's model writes the tailored resume; the server supplies the inputs and
checks the output. `save_application_document` returns `unsupported_claims`: numbers and names (like
`PyTorch` or a team size of 6) that appear in the tailored text but nowhere in the base resume, so a
model that "matches the job" by inventing experience gets caught. Files go to `~/.jobhunt-mcp/applications/`
(`JOBHUNT_FILES_DIR`). The server never submits an application: the user reviews the files and applies
at `apply_url` themselves. Try: "Import my resume from ~/Documents/resume.pdf, then tailor it to the
Cohere internship I saved."

Resources: `jobs://postings` (all postings) and `jobs://deadlines` (open deadlines in the next 30 days), both JSON.

### How memory works

- **Keyword**: SQLite FTS5 BM25 with Porter stemming. If this Python's SQLite lacks FTS5 the
  server falls back to an equivalent pure-Python BM25 (no stemming) and still works.
- **Embedding**: cosine similarity over float32 vectors stored as blobs, computed with numpy.
  Vectors are keyed by embedder name; switching embedders re-embeds lazily on the next recall.
- **Hybrid**: reciprocal rank fusion of the two rankings, `score = sum 1 / (60 + rank)`.
- **Recency** (optional): multiplies a score by `exp(-age_days / recency_days)`.
- **Conflicts**: `remember` marks older active memories as superseded when they have the same
  explicit `subject`, or (no subject given) when they share at least two content words and at least
  80% of the shorter memory's content words. Superseded memories stay in the database for
  history and are hidden from `recall` unless asked for. The tool description tells the model to
  pass a `subject` for facts that can change, which is the reliable path; the word-overlap
  heuristic is a fallback.
- **Facts** (optional extractor): each memory is also stored as `(entity, attribute, value)` facts.
  A new memory supersedes older ones only when it restates *all* of their facts, so "Acme deadline is
  now Dec 9" hides "Acme deadline is Dec 2" but not a note that also held the interview date. The
  extractor sees the current facts, so "pushed back a week" becomes an absolute date.

## Benchmark

```bash
uv run jobhunt-bench generate --n 100 --seed 1      # bench_out/dataset.json (100 histories, ~900 questions)
uv run jobhunt-bench run                            # all conditions, fake embedder + fake model, ~20 s
uv run jobhunt-bench report --out bench_out/report.md
```

`jobhunt-bench rescore` re-grades saved predictions with the current answer checker and prints
a few wrong answers per question type. It makes no model calls, so a change to grading never
needs a slow re-run.
`jobhunt-bench ask --history 0 --question 3` answers one question with the real model and
prints the whole exchange (prompt, tool calls, tool replies, answer), for debugging one case.

Long real-model runs are safe to stop and restart. `run` checks the model server before it starts,
saves after every history, and `--resume` skips histories that are already done. A slow or busy model
server is retried 3 times (waits of 5, 15 and 45 s); set `LLM_TIMEOUT` (seconds, default 300) to wait
longer per request. Replies are capped at `LLM_MAX_TOKENS` (default 512) so a model that starts
repeating itself cannot run for many minutes. A question that still fails after every retry is scored
wrong with a `[model error]` prediction and the run goes on; it stops only if every call fails for two
histories in a row. Run one benchmark at a time against a local Ollama: two runs share one model and
queue behind each other.

`generate` flags: `--split dev|test` (default `dev`; `test` draws from a disjoint seed stream, so the
same `--seed` never gives overlapping histories: tune on dev, report on test), `--difficulty easy|hard`
(`hard` words some date updates relative to the old value, "Acme pushed the application deadline back a
week", and paraphrases the questions) and `--long` (20 companies, 12 sessions, 500+ statements per
history). The defaults reproduce the v1 dataset exactly. `jobhunt-bench report --compare A B` matches two
conditions on the same questions and prints accuracies, their difference with a paired cluster-bootstrap
95% interval, McNemar's exact p and the discordant counts, overall and per question type
(`--model NAME` picks one model when the results hold several).

**Data.** Each history is six sessions of short statements about six companies (recruiter,
deadline, interview date, location, pay). About 40% of dates are changed in a later session
("Update: the Acme application deadline moved to Nov 9."). Distractors: mentions of a company that
state no fact, and off-topic chatter. After the last session, ~9 questions are asked:

| Type | Example | Needs |
| --- | --- | --- |
| `single` | What does the Quantloop role pay? | one fact |
| `updated` | What is the Strideforge application deadline? | the newest of two conflicting facts |
| `multihop` | What is the salary at the company where Jonas Moreau is my recruiter? | two facts, two searches |
| `temporal` | Which interview is earlier, Cobaltgrid or Junopath? | two dates, compared |

**Conditions** (`--mode`): `none` (no-memory baseline), `keyword`, `embedding`, `hybrid`,
`hybrid-recency` (time constant `--recency-days`, default 180), `hybrid-no-supersede`
(hybrid with conflict handling off), `hybrid-extract` (hybrid plus fact extraction and superseding on
the fact key; `--extractor fake|ollama|none`, default `fake`, a regex stand-in built from the generator
templates; the model sees "text [fact: entity attribute = value]"). `--embedder` defaults to `fake`; `--model` defaults to `fake`.

**Per-model results.** Each result records `model` (`$LLM_MODEL`, or `fake`), `latency_ms`,
`prompt_tokens`, `completion_tokens` and `model_calls` (summed over the tool loop; tokens are empty if
the server reports no `usage`). Re-running a condition replaces only that (condition, model), so two
models can share one `results.json`.

**Metrics.** *recall@k*: fraction of the gold memories (the statements needed to answer) found
in the top k when searching with the question text; because that is one search, multi-hop recall
cannot exceed 0.5 without the second hop. *Answer accuracy*: the model's final answer contains
the gold answer. Every cell is a mean with a 95% percentile-bootstrap interval from resampling whole
histories (2000 resamples, seeded), because questions about one history are correlated. The report has one table overall and one per question type.

**Real models.** `--model openai` uses any OpenAI-compatible endpoint (`LLM_BASE_URL`,
`LLM_API_KEY`, `LLM_MODEL`, e.g. Ollama's `http://localhost:11434/v1`). The model gets a
`recall_memory` tool and may call it several times. Combine with `--embedder ollama`:

```bash
LLM_MODEL=llama3.1 uv run jobhunt-bench run --model openai --embedder ollama
```

### Results with a real model (llama3.1 8B + nomic-embed-text via Ollama, MacBook, 20 histories, 180 questions)

Answer accuracy, 95% cluster-bootstrap intervals over histories (`jobhunt-bench generate --n 20 --seed 1`):

| mode | all | single | updated | multi-hop | temporal |
| --- | --- | --- | --- | --- | --- |
| none (no memory) | 0.01 [0.00, 0.02] | 0.00 | 0.00 | 0.00 | 0.03 |
| keyword | 0.66 [0.62, 0.71] | 1.00 | 1.00 | 0.12 | 0.35 |
| embedding | **0.75** [0.71, 0.79] | 1.00 | 1.00 | **0.47** | 0.40 |
| hybrid | 0.72 [0.67, 0.78] | 1.00 | 1.00 | 0.35 | 0.40 |
| hybrid-recency (180 d) | 0.63 [0.56, 0.69] | 0.78 | 0.97 | 0.30 | 0.38 |
| hybrid-no-supersede | 0.68 [0.64, 0.72] | 1.00 | 1.00 | 0.20 | 0.38 |

What it shows:

- **Memory is the difference between 1% and 66-75%.** With no memory the model almost always says it
  does not know, as it should.
- **Single and updated facts are solved** by every mode without recency weighting.
- **Superseding did not matter for a real model here**: with both the old and the new date retrieved,
  llama3.1 still picked the update every time, because the update says "moved to" or "rescheduled to".
  The fake model could not do that (0.00 without superseding). Superseding should matter more when updates
  are not worded as updates; this dataset does not test that.
- **Multi-hop is where retrieval mode matters**: embedding 0.47 vs keyword 0.12, though the intervals are
  wide at 40 questions.
- **Temporal questions fail on reasoning, not retrieval**: recall@5 is 1.00, but an 8B model compares
  two dates correctly only ~40% of the time.
- **Recency weighting hurts again**, as it did offline.

Limits: one small model, 20 templated histories, prompt tuned on this run (see NOTES.md). Treat these as
a first real measurement, not a leaderboard.

### v2 results: held-out hard test set (llama3.1 8B + nomic-embed-text, 20 histories, 180 questions)

`scripts/run_v2.sh llama3.1`: test split (seeds never used while building), hard difficulty (updates
worded as "pushed back a week", paraphrased questions). The prompt was not tuned on this set.

| mode | all | single | updated | multi-hop | temporal |
| --- | --- | --- | --- | --- | --- |
| none (no memory) | 0.03 [0.01, 0.06] | 0.00 | 0.00 | 0.00 | 0.15 |
| keyword | 0.53 [0.47, 0.59] | 1.00 | 0.28 | 0.12 | 0.47 |
| embedding | **0.63** [0.57, 0.68] | 1.00 | 0.33 | **0.40** | **0.60** |
| hybrid | **0.63** [0.57, 0.69] | 1.00 | 0.35 | 0.38 | **0.60** |
| hybrid-no-supersede | 0.62 [0.56, 0.68] | 1.00 | 0.47 | 0.30 | 0.53 |
| hybrid-extract (LLM facts, first version) | 0.59 [0.56, 0.63] | 0.88 | 0.65 | 0.23 | 0.47 |
| hybrid-extract + grounding (after the fix below) | **0.72** [0.64, 0.79] | 1.00 | **0.85** | **0.40** | 0.50 |

What it shows:

- **Harder data is harder**: overall accuracy drops from 0.72 to 0.63 for hybrid, almost all of it on
  updated questions (1.00 to 0.35). When an update says "pushed back a week" instead of "moved to Dec 9",
  the model has to do date math and the rule-based conflict check often misses that it is an update.
- **LLM fact extraction nearly doubles accuracy on updates** (0.65 vs 0.35 for hybrid), because the
  extractor turns "pushed back a week" into a concrete new deadline and stores it under the same fact key.
- **But it costs elsewhere**: single-fact questions drop from 1.00 to 0.88 and multi-hop from 0.38 to 0.23,
  and recall@5 falls from 0.79 to 0.44. Superseding on extracted fact keys hides memories it should not,
  most likely when the 8B extractor gives two unrelated notes the same generic key. That is the next thing
  to fix: keep extraction for updates, but supersede only on specific keys.
- **Fix since this run:** the extractor's output is now checked against the note (`grounding.py`). The
  failures showed llama3.1 inventing a full set of facts for notes like "Need to research Orbitpath before
  the next step", which then hid the real notes, and getting relative date math wrong ("moved up four
  days" gave Jun 5, not Jun 7). Now a fact is kept only if its company and value appear in the note, and
  relative changes are computed in code from the known date. This fix came from reading test-set
  failures, so a re-run of `hybrid-extract` on this set is no longer fully held out.
- **After the fix**: 0.72 overall, 0.85 on updates, 1.00 on single facts (no more hidden notes) and
  recall@5 back from 0.44 to 0.77. The lesson: let the model propose structure, and let code check it and
  do the arithmetic.
- **Confirmed on a fresh, never-seen test set** (`SEED=2 scripts/run_v2.sh llama3.1 hybrid hybrid-extract`,
  180 new questions, nothing changed after seeing them):

  | mode | all | single | updated | multi-hop | temporal |
  | --- | --- | --- | --- | --- | --- |
  | hybrid | 0.55 [0.50, 0.61] | 1.00 | 0.25 | 0.30 | 0.42 |
  | hybrid-extract + grounding | **0.65** [0.58, 0.73] | 1.00 | **0.75** [0.60, 0.88] | 0.25 | 0.42 |

  The gain holds where it should, on updates (+0.50), and costs nothing on single facts. Multi-hop and
  temporal questions are unchanged: those fail on the 8B model's reasoning, not on memory.
- **Rule-based superseding now hurts updates** (0.35 with it, 0.47 without): when it misfires it hides the
  new fact, while a model given both notes can often pick the newer one itself.
- Overall, embedding, hybrid and hybrid-no-supersede are tied within their intervals; keyword is clearly
  behind.

### Results with the fake embedder and fake model (seed 1, 899 questions)

These are plumbing results, **not** evidence about real models: the fake embedder is a hashed
bag of words and the fake model is a regex reader that never guesses, so "no memory" scores 0 by
construction. What they do show is the harness working and a few retrieval effects:

| mode | recall@1 | recall@5 | answer accuracy |
| --- | --- | --- | --- |
| none | n/a | n/a | 0.00 [0.00, 0.00] |
| keyword | 0.78 [0.78, 0.78] | 0.89 [0.89, 0.89] | 1.00 [0.99, 1.00] |
| embedding | 0.65 [0.63, 0.67] | 0.80 [0.78, 0.81] | 0.89 [0.87, 0.91] |
| hybrid | 0.66 [0.64, 0.68] | 0.88 [0.88, 0.89] | 0.98 [0.97, 0.99] |
| hybrid-recency (180 d) | 0.41 [0.38, 0.43] | 0.74 [0.71, 0.76] | 0.76 [0.74, 0.79] |
| hybrid-no-supersede | 0.53 [0.52, 0.53] | 0.83 [0.82, 0.84] | 0.65 [0.63, 0.67] |

Conflict handling is the biggest lever (answer accuracy on `updated` questions: 0.97 with it, 0.00
without). Recency weighting hurts here because every question is about a fact that is weeks old.
Numbers for real models come from running the commands above on your machine.

## Development

```bash
uv run pytest          # 140 tests, offline (CI runs them on Python 3.11 and 3.13)
uv run ruff check .
```

The tests include starting the real `jobhunt-mcp` process over stdio and listing/calling its
tools through an MCP client session.

## Layout

```
src/jobhunt_mcp/    server.py jobs.py memory.py retrieval.py embedders.py db.py
src/jobhunt_bench/  generator.py runner.py report.py fake_llm.py llm.py cli.py
tests/
```

MIT licensed. See [PLAN.md](PLAN.md) for the design and [NOTES.md](NOTES.md) for what broke.
