# Notes: what broke and what I learned

## The SDK is not the one I remembered

`uv add mcp` installed **mcp 2.3.0**. In 2.x `mcp.server.fastmcp` raises on import and `FastMCP` is
now `mcp.server.mcpserver.MCPServer`; the in-process test client is `mcp.Client(server)` and
the stdio client is `mcp.Client(StdioServerParameters(...))`. I read the installed source rather than guess. Things worth knowing:

- Tool functions that are not `async` run in a worker thread (`anyio.to_thread.run_sync`). A shared
  `sqlite3` connection would then fail with "objects created in a thread can only be used in that
  thread". I made every tool `async def` so they run on the event loop thread (one connection, no locks).
  Cost: an Ollama embedding call blocks the loop while it runs. Fine for one stdio client.
- **Any exception other than `ToolError` reaches the model as just "Error executing tool X"**, with the
  real message kept in the server log. My first smoke test showed exactly that for a bad date. Fix: a small
  `tool()` wrapper in `server.py` turns the stores' `ValueError`s into `ToolError`, so the model sees
  "deadline must be an ISO date like 2026-01-20" and can retry.
- A tool returning `list[Model]` produces structured output wrapped as `{"result": [...]}`.

## Packaging

- `uv add` pins the *latest* version as the lower bound (`numpy>=2.5.5`), which needs Python 3.12 and made
  `requires-python >=3.11` unresolvable. Loosened bounds to what the code needs; the tests pass on 3.11 and 3.13.
- `uv_build` packages one module unless told otherwise; two packages (`jobhunt_mcp`, `jobhunt_bench`)
  need `[tool.uv.build-backend] module-name = [...]`. Checked with `uv build`.
- `uv init` creates a git repo and a placeholder author; removed both.
- `claude mcp add jobhunt -e KEY=v -- cmd` works but `claude mcp add -e KEY=v jobhunt -- cmd` fails because
  `-e` is variadic and eats the name. README uses the working order.

## Memory design

- **Superseding is a heuristic.** First version used Jaccard similarity; the short update "Acme deadline moved
  to Jan 20" scored 0.67 against "Acme application deadline is Jan 15" and did not supersede it. Switched to the
  overlap coefficient (shared / smaller set) with a threshold of 0.8 and at least two shared content words, after
  dropping numbers, month names and change words ("moved", "update") as non-subject words. The opposite failure
  showed up in a test: "Acme hiring" is a subset of any longer Acme-hiring sentence, so the longer one
  supersedes it. That is why `remember` has an explicit `subject` and the tool description asks the model to
  pass one for facts that can change. The heuristic is a fallback, not something to trust.
- **FTS5 stemming**: the first schema used the default tokenizer, so "interviews" did not match "interview".
  A test caught it; the table now uses `porter unicode61`. The pure-Python fallback (used only if SQLite has no
  FTS5; this Python has it, so the fallback is covered by forcing `use_fts = False`) does not stem.
- FTS5 queries are built as quoted tokens joined with OR; raw user text can contain `"`, `-`, `AND` and
  crash an FTS5 `MATCH`.
- `recency_days` is the time constant of `exp(-age/recency_days)` as the plan specifies, not a true half-life
  (half-life would be `ln 2` times it). I named the parameter accordingly.
- An embedding server being down must not lose a memory: `remember` stores the text, logs a warning, and the
  vector is computed on the next embedding/hybrid recall.

## Benchmark findings

- **Multi-hop recall@k is capped at 0.5** when you search once with the question text: the second memory is
  only reachable after reading the first. Answer accuracy (the model searches twice) is the fair number; recall
  is reported per type so this is visible rather than hidden in an average.
- **Recency weighting hurt, monotonically** on this dataset. Hybrid answer accuracy by time constant:
  30 d 0.38, 180 d 0.76, 365 d 0.96, 1000 d 0.97 (hybrid with no recency: 0.98). The questions are all
  asked ~60 days after the facts, and multiplying RRF scores (which differ by about 0.001-0.016) by a factor
  like 0.2-0.7 lets *recency alone* outrank relevance. Recency belongs in a tie-break or a mild weight, or
  after superseding has already removed stale facts. The dataset has no question where "newest wins" is the
  only signal, so it can't show a benefit; that is a gap, not proof recency is useless.
- **The offline numbers are easy.** BM25 gets 1.00 accuracy because the generator's templates share words with
  the questions. Treat the fake-embedder table as a plumbing check. The interesting comparison needs a real
  embedder and model on ram's Mac.
- The fake model never guesses, so the no-memory baseline is exactly 0. A real model will guess temporal
  questions at about 50%, so expect a non-zero baseline there.

## Review pass (Opus)

- **`forget` broke update chains.** Forgetting the middle of A -> B -> C made A active again next to C,
  so two answers to one question came back. Now A takes B's place: it points at C. Test added.
- **Cluster bootstrap.** Intervals now resample whole histories instead of single questions, since the
  questions about one history are correlated. It exposed something the old intervals hid: keyword
  recall@1 has a zero-width interval, [0.78, 0.78], because every generated history gets the *same*
  score. The generator's templates are so uniform that 100 histories behave like one. Another reason
  the offline table is a plumbing check; the generator needs more varied wording before its numbers
  mean much.

## First real run (llama3.1 + nomic-embed-text on ram's Mac, 20 histories)

- **The grader, not the model, failed first.** Retrieval was near perfect (recall@5 of 1.00 on `updated`
  questions) but answer accuracy was 0.00 on every `updated` and `multihop` question. The answer check
  wanted the exact stored wording, "Nov 9", and a real model writes "November 9th" or "$130,000". The
  fake model copies the stored text, so offline tests could never catch this. The checker now puts dates
  and amounts into one canonical form, and `jobhunt-bench rescore` re-grades saved predictions without
  calling the model again.
- **Then the model ignored good results.** With searches recorded, llama3.1 asked sensible queries
  ("Quantloop role pay") and the right statement came back first ("The Quantloop role pays $100k."), yet it
  answered "I do not know". The system prompt told it to say that "if memory does not contain the answer",
  and the tool reply was a bare list. The prompt now says the results are the user's own statements and
  to say "I do not know" only when no result has the answer; the tool reply names the query. `ask`
  prints the full exchange for one question to check changes like this quickly.
- **After that fix keyword accuracy went 0.26 -> 0.56.** What was left: multi-hop questions, where the
  model found "My recruiter at Apexstack is Jonas Tanaka." and stopped instead of searching Apexstack;
  and temporal ones, where it answered the earlier *date* ("Nov 21") instead of the company. Both are
  prompt-following limits of an 8B model, not retrieval. The prompt now spells out the second search
  and what form each answer takes. A bigger model may not need this; comparing them is worth a row.
- **Final run with that prompt: 0.66 (keyword) to 0.75 (embedding)**, from 0.01 with no memory. Table and
  reading in the README. Surprise: superseding made no difference for the real model, which reads "moved
  to" itself. The prompt was tuned on the same dataset it was scored on; a fresh seed would be a fairer test.

## Not done / left as is


- Conflict detection scans all active memories in Python on every `remember`: fine for thousands, not 50k.
- Not tested against a real Ollama or sentence-transformers (no network/models here): Ollama is tested against a
  mocked `httpx.post`; sentence-transformers only for its missing-dependency error path.
- Claude Desktop was not available here; the JSON config shape is the one the SDK's `mcp install` writes, and
  the Claude Code command was run against the installed `claude` CLI to check the `.mcp.json` it generates.

## Handoff (2026-12-16, from the research thread)

Built: v1 per PLAN.md on mcp SDK 2.3.0 (FastMCP was renamed MCPServer in 2.x). 82 tests pass offline, ruff clean, stdio server lists 12 tools.
Left: Opus code review not done yet; never connected to Claude Desktop or a real embedder/model; supersede heuristic is fragile
(explicit `subject` is the reliable path); benchmark is too easy for keyword search (templates share words with questions)
and its CIs should use a cluster bootstrap over histories; plan item N3 (tool-use accuracy) not measured.
No git repo or commits yet. Commits must be authored by ram only, no Co-Authored-By trailer.

## v2

- **Test split uses string seeds** (`test/{seed}/{i}` against `{seed}/{i}` for dev), so the streams cannot
  collide whatever the seed, instead of a numeric offset that some dev seed would eventually hit.
  `tests/test_generator_v2.py` pins hashes of `generate(10, 1)` and `generate(3, 7)` taken before the
  change: the easy/dev/non-long path must not consume the RNG differently.
- **Relative updates need two gold utterances** (the original fact and the update), since the answer is
  computed from both. New dates are drawn so they never equal another date in the history, which keeps
  temporal answers unambiguous. Hard data draws dates from a wider window (Jan 1 offset 120-361).
- **Hard `updated` questions carry `subtype`** (`relative`/`absolute`); easy data leaves it `None`.
  Hard absolute updates avoid the v1 cue words ("Update:", "moved to", "rescheduled to").
- **`--long`** lifts the pools: extra chatter/mentions are only used when more than the v1 pools hold, so
  default datasets still draw from the v1 lists. Companies are capped at 30.
- **Fake model** reads the paraphrased questions and absolute updates from the same templates, and returns
  the old date for relative updates (it is a plumbing check, not a reasoner). It never reads gold answers.
- **Stats**: `paired_bootstrap` resamples histories and keeps each question's pair together; `mcnemar_exact`
  is two-sided, `min(1, 2 * P(X <= min(b, c)))`. `report --compare` fails with exit code 2 when a condition
  is missing, and when results hold several models without `--model` (reads `model` with `getattr`).

- Extraction prompt asks for JSON `{"facts": [...]}`, tells the model to reuse attribute wording from the known facts and to
  compute absolute values for relative updates. Attribute naming drift in real models is the main risk: if the model says
  "deadline" once and "application deadline" later, superseding silently misses (the memory is still kept).
- `known` = active facts whose entity string occurs in the text (substring, lowercase).
- fake extractor uses year 2026 for date arithmetic (the generator's year).

### v2 review pass (Opus)

- **The extraction condition first scored exactly the same as hybrid.** The fake extractor only knew the v1
  templates and its own invented relative phrasings, not the generator's hard ones, and the fake model never
  read the `[fact: ...]` suffix. Now both build their rules from the generator's template lists (one source of
  truth) and a test runs every hard template through the extractor. Offline, `hybrid-extract` beats `hybrid`
  by +0.27 overall (+0.55 on updated questions, McNemar p < 0.001), which is the plumbing showing it can work;
  whether a real model extracts as well is the Mac run's question.
- **Superseding on any shared fact key could lose data**: a note holding a deadline and an interview date was
  hidden by a later deadline-only change. Now a memory is superseded only when the new one restates all its facts.
- `known` facts matched entities by substring ("ai" inside "email"); now by whole words.
- The report splits tables per model and adds a cost table (latency, tokens, calls) when results hold
  more than one model.

## Timeouts on a shared Ollama (Dec 16)

- The first v2 run died with `httpx.ReadTimeout` after 120 s on the very first condition. Ollama was busy
  with another project's study on the same machine, so our requests queued past the timeout, and one
  timeout killed the whole run and lost all progress.
- Fix: retries with backoff on timeouts, transport errors and 5xx (not on 4xx), a 300 s default timeout
  (`LLM_TIMEOUT`), a preflight `check()` that lists models and sends a warm-up request, a save after every
  history, and `run --resume`. The extractor retries too and counts failures instead of crashing.
- Retries were not enough: the next run timed out 4 times in a row on one request while `ollama ps` showed
  nothing else running and the warm-up call worked. The likely cause is runaway output. Requests had no
  `max_tokens`, the new Ollama gives llama3.1 a 32K context, and at temperature 0 a small model that starts
  repeating itself keeps going until the context is full. That takes longer than any timeout, and a retry
  repeats the same output. Fix: `max_tokens` 512 on answers (`LLM_MAX_TOKENS`) and 1024 on extraction.
  A question that still fails is scored wrong as `[model error]` and the run continues.

## Grounding extracted facts (Dec 17)

- First real `hybrid-extract` run: 0.65 on updates (hybrid 0.35, p=0.004) but 0.88 on single facts
  (hybrid 1.00, p=0.016), recall@5 0.44. `rescore` showed why: for filler notes ("Need to research X before
  the next step") llama3.1 returned a full set of X facts, copied from `known` or invented. With all keys
  restated, the subset rule superseded the real notes, and the wrong values were shown to the answer model.
  Its relative date math was also off by a few days at times, or left unresolved ("two days earlier than May 29").
- Fix: `jobhunt_mcp/grounding.py`. The model proposes facts. A fact is kept only if its entity and value
  appear in the note. If the note holds a relative change, the new date is computed in code from the known
  fact, using the known attribute wording so the keys match. Tests use the exact failures seen.
- Caveat: found on the test split, so the next hybrid-extract number on that split is not fully held out.
