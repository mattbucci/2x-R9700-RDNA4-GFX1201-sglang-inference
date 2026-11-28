# Wide fan-out eval

One oh-my-pi `workflowz` session fans out one subagent per module over a corpus of 24 independent Python
modules, each with one seeded one-line logic bug. A module counts as resolved when its hidden behaviour check
passes on the file the agents left behind. The session has a 30-minute wall. The eval scores what a server
gives a single user who runs many agents at once: correctness, time to finish, and the request-level cost of
the fan-out (queueing, cache reuse, time to first token).

```bash
/usr/bin/python3 evals/fanout/run_fanout.py --tag inkling2-s32-r250-c --port 30000 \
  --label "Inkling-2-Mini, 32 slots, window ratio 0.25" --settings "inkling2 preset, 32 slots"
/home/letsrtfm/miniforge3/bin/python evals/fanout/chart_fanout.py   # table + benchmarks/fanout_wide_agents.png
```

- `run_fanout.py` runs the session in a bwrap sandbox: no network (the server is reached through a unix-socket
  bridge), an empty home, and only `./src` in the workspace, so agents cannot read the checks or the answers.
  A preflight proves every check fails on the seeded bug and passes on the fix. A probe asks the server whether
  its chat template accepts OpenAI effort names; when it does not, the profile declares the Qwen thinking format.
- `capture_proxy.py` logs every request (status, token usage, cached tokens, time to first token) for the wire
  summary in the receipt. Cached tokens are reported only by servers started with `--enable-cache-report`.
- `chart_fanout.py` groups receipts that share a label as repeat runs of one model and setting.
- Receipts: `benchmarks/quality/fanout-<tag>.json`. The pinned scaffold is `/data/tools/omp-18.12.2/omp` with
  `task.maxConcurrency` 32.

## Recommended settings

For agent teams and dynamic workflows in oh-my-pi on this rig. Measured on the shared token-accounting task and
the 24-module task above ([findings](../benchmarks/FINDINGS.md)).

**Server.** Inkling-2-Mini from `/data/tools/inkling2-prod/start.sh`: 32 slots (`MAX_RUNNING=32`, decode graphs
to 32), `--swa-full-tokens-ratio 0.25`, `--strip-thinking-cache`, and patch 140 in the tree. The 1-slot DSpark
presets queue every subagent behind one request. Patch 140 keeps oh-my-pi's compaction summary usable: without
it a long orchestrator can come back from compaction having lost its task (17 of 24 checks in one run).

**Prompt.** Pick by what you want to control:

| Prompt | What oh-my-pi does | Checks passed | Wall | Prompt tokens |
|---|---|:---:|:---:|:---:|
| `orchestrate` + the spec | splits the work itself, 1 to 4 subagents | 24/24, 2 runs | 14 to 25 min | 6M to 10M |
| `workflowz` + the spec + a written plan | runs your plan as written, 12 subagents | 24/24, 6 runs | 27 to 39 min | 14M to 26M |
| `workflowz` + the spec alone | for one coupled feature, works alone, no subagents | 24/24, 2 runs | 23 to 26 min | 17M to 20M |

`orchestrate` is the fastest and cheapest. A written plan takes about 1.5 times its wall and two to three times its
tokens, because every agent reports back to the orchestrator, but it is the way to fix the split. A plan that worked:
one named pool per phase (scout, build, review), every build worker owning a disjoint set of files, the shared
types and function signatures written into the prompt, and the orchestrator owning the one file every unit
touches. The plan text is `SHARED_PLAN` in [`run_fanout.py`](run_fanout.py).

**`task.maxConcurrency`.** At least the largest phase of the plan; the default 32 is fine. It caps the agents one
pool call starts, not the total: phases overlap, so 11 agents ran at once at a setting of 6. Below the largest
phase the orchestrator rewrites the plan into fewer, bigger agents (a setting of 3 turned 4 scouts and 5
builders into 3 and 3), and the orchestrator's context grows to 200K. Settings of 6 and 24 measured the same.

**Number of agents.** Use up to 12 agents when they work on one codebase, and up to 24 at once only when each
agent's task is small and independent. There is no lower limit: `orchestrate` with 1 to 4 subagents and the plan
cut to 3 per phase (9 or 10 subagents) passed 24/24 in the same or less time; fewer agents only means each one
does more and reports more back. The limit is the server's cache: the agents running at once share a
437K-token pool, and an agent whose cache is evicted re-reads its whole conversation on its next turn.

| Agents at once | Context per agent | Result | Peak pool use | Cache hit |
|:---:|:---:|:---|:---:|:---:|
| 11 (12 in the plan, one codebase) | about 35K | 24/24 checks in 6 of 6 runs, 27 to 39 min | 0.42 to 0.66 | 0.97 |
| 24 (one small bug per module) | 35K to 55K | 24/24 modules in 4 of 4 runs, 9 to 18 min | 0.45 to 0.91 | 0.93 to 0.94 |
| 12 (one repo copy each) | about 60K | 16 of 24 copies in 90 min | 0.98 | 0.70 |
| 24 (one repo copy each) | 60K to 75K | 0 of 24 copies in 60 min | 0.98 | 0.58 |

Rule of thumb: agents at once times the context each one reaches should stay under about 400K tokens. A fan-out
past that fills the pool, the hit rate falls (0.92 to 0.32 within an hour in the 24-copy run) and agents stall.
Plans with more than 12 agents on one codebase are not measured; the 12-agent plan used at most 0.66 of the
pool, so a few more fit, but each extra agent also adds its report to the orchestrator's context.

**Quality.** Agent count does not change correctness (24/24 at every count) or the size of the product code. More
agents write about twice the tests; how many planted bugs those tests catch overlaps across counts (0.74 to 0.97
per run; `mutation_score.py`).

Sampled sessions of one setting differ by up to a factor of two in wall time, so compare settings over at least
two runs each.

## Router tasks

Two tasks on simple-llm-router (Go, pinned to commit `aa285b9`, staged offline at `/data/tools/simple-llm-router`
with the Go SDK and module cache under `/data/tools`):

- `--task router`: 24 copies of the repo in one workspace, a prescriptive prompt with one subagent per copy, each
  adding the `llmrouter_tokens_total` counter. `router/check_router.py` checks each copy (build, vet, tests, a Go
  test of the series, `/metrics` against a stub backend); `router/reference.patch` passes it.
- `--task shared`: one copy and the prompt a user would type, `workflowz` plus a five-part token-accounting spec
  (counter, `GET /v1/usage`, two count-tokens endpoints, auth and OpenAPI, tests and docs). oh-my-pi chooses the
  split. `router/check_accounting.py` scores the final tree on 24 checks; `router/accounting.patch` passes all.
  `--keyword orchestrate` opens the prompt with oh-my-pi's orchestration keyword, which forces parallel
  subagents; `--plan explicit` appends a written fan-out plan (scout, build and review pools, file owners and the
  shared API contract). The receipt counts subagents from oh-my-pi's session store.

Model-written Go is built and run only inside the sandbox. A preflight proves the baseline fails each check suite
and the reference passes it. `--server-log` records the peak pool usage of the run.
`chart_fanout.py --shared` tabulates the shared receipts by width.

Run the same label at least twice before ranking two settings: sampled sessions of the same server differ by up
to a factor of two in wall time.
