# Requirement -> code -> test traceability (Synx)

Levels: **M** implemented mechanism, **U** unit/integration-tested (real Qwen3-0.6B on CPU; control tags in prompts may be
*seeded* by the test, so this does not show the model doing it unprompted), **N** naturally demonstrated model behaviour
(model chose it unseeded), **P** production-validated (target GPU, real traffic). Nothing here is P. N is claimed
nowhere yet: every lane-opening test seeds the opening words of L/B/R.

| Requirement (Dec 4 corrections) | Code | Test | Level |
|---|---|---|---|
| 1 Batched lanes, own state/lifecycle per hand | `engine.Hand`, `Engine.step/_drive` (one pass for all flows) | test_lifecycle (second request beside a running flow) | M, U |
| 1 Finished hands leave batch at once; new hands join without waiting | `runtime._run` (done hands skipped each round; `start()` joins via background prefill) | test_runtime, test_lifecycle | U |
| 1 L latency measured apart from throughput | `tools/latency.py`, test_lifecycle prints ttft/total idle vs beside work | CPU only: ttft 3.1 s vs 2.7 s idle | U (not GPU) |
| 1 No solo-equivalent claim before GPU measure | not claimed; total time doubles with 2x hands on CPU | - | stated |
| 2 L finishing does not end/delay B, R, C, tools, learning | `Mind.turn` reads `Flow`; `_run` continues; `on_finish` wakes learner | test_lifecycle, test_runtime, test_api | U |
| 2 Durable lifecycle, not just a coroutine | `Store.task_event`, `pending_calls`, `touch_task`, `recover`, `register_lane/finish_lane` | test_lifecycle kill/restart (cancel flow, new Store: task `interrupted`, lanes `failed`, issued call still owed) | U (simulated kill by task cancel, not SIGKILL) |
| 2 Interrupted work never shown as done | `Store.recover`, `open_tasks` | same | U |
| 3 Activation routes exactly as authorised; C receives none | `policy.can_inject`, `engine` | test_sharing | U |
| 3 B-R attention: manual text vs 2026-11-28 amendment | `policy.py` follows the amendment (global attention) | - | **OPEN: owner must confirm (see below)** |
| 4 Explicit B-R dialogue (questions, disagreement, objections) | none beyond shared attention + C objections | none | **NOT BUILT** |
| 5 Lanes keep dimension responsibility; C checks missing/neglected/duplicated | lane registry; C only emits OBJECT lines | none for coverage | **PARTIAL (no coverage metric)** |
| 6 LoRA updates per (persona, role), checkpoint, promotion gate | `learning.py`, `engine.set_adapter` | test_learning (params change, base bit-identical, reload) | U |
| 6 C trained on ground truth; V perception; latent communication; held-out longitudinal gains | - | - | **NOT BUILT** |
| 7 Time, history, commitments, corrections, task status after restart | `store.py`, `temporal.py` | test_memory_time, test_store, test_lifecycle | U |
| 8 Auth, shared memory, API compat | `api.py` (keys, chat, responses, tasks, boards) | test_api | U |
| 8 Vision/embedding, voice interruption, Companion/Hands/Cerebral integration | - | - | **NOT BUILT** |
| 9 Validation not by scripted tags alone | - | seeded tags still used in U tests | **GAP: no unseeded run recorded** |

## Open question for the owner
`policy.py` and both repos apply the 2026-11-28 amendment (B and R attend to each other unrestricted). The Adaptive
Concurrency manual still says B-R must not be replaced by unrestricted direct neural communication. Attention is
what the amendment frees; activation routes are unchanged. Not changed until the owner confirms which governs.
