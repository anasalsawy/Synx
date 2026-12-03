# Progress

## M1 (2026-12-02): policy and shared engine, CPU, real Qwen3-0.6B
Built from the manual only.
- `policy.py`: Chapter 6 routes (L>B, B>B, R>R, R>r same lane, r>r same lane, C>L,B,R,r,V). Printed table
  matches the manual. Attention global within a persona (B-R attention open: owner's amendment of
  2026-11-28).
- `engine.py`: shared attention + full slot activation, no blending. Layout per reader:
  [prompt up to last token][peers' written words][last prompt token][own written words].
Tests (all pass, `tests/`): one hand equals the stock model (logits within 1e-3, greedy tokens equal);
split-sequence mechanics equal stock to 5e-5 (ad hoc); a fact only a peer wrote is used by the reader
through attention; with attention off, the same fact reaches the reader through the activation channel
alone on an open route (C>L) and a perturbed sender changes the receiver; on a prohibited route (B>L,
L>R) a perturbed sender changes nothing (bit-identical).
Finding: the 0.6B model uses a peer's words only when they are labelled with who wrote them ("Note from
B: ..."); unlabelled words were ignored or confused it. The runtime therefore opens every hand's written
stream with its label.

## M2 (2026-12-02): runtime, C watching, API (CPU, real Qwen3-0.6B)
- `runtime.py`: one turn. L starts first (first word after 2.5 s on this CPU, the same as its own prompt
  costs alone); B and C join as soon as L has its first word. L is the only voice; its `<b_lane>` blocks
  never reach the person. L opens thinking lanes, a B lane's `<assign>` opens a big R, R's `<spawn>` starts
  small r workers, `<tool_call>` from R/r leaves as an event. C reads every hand through attention and
  its activation reaches L, B, R, r, V along the routes. Hands step in one loop, none waits for another.
- `roles.py`: role prompts from the manual; each hand's written words open with who wrote them.
- `api.py`, `server.py`: OpenAI-style `/v1/chat/completions` (stream and plain, tool calls), key per
  persona, 401 for unknown keys, `/v1/models`.
Tests that ran (all pass, real model, CPU, 9 tests): a real turn (L answered "14 March is in the month
of March.", B and C wrote beside it); API auth, plain and streamed answers; a flag written by C changes
what L writes from its first word ("4th month" with the flag, "12" without).

## Not built yet, or not verified
- R lanes, workers and tool calls are implemented in the runtime but not exercised with the real model
  (the 0.6B model did not write the tags in the turns tried) and tool results do not yet return into a
  running lane across requests.
- C's flag is shown to change L's words in a controlled test; there is no measurement that C catches real
  errors in free generation (0.6B is a weak verifier).
- V (images), memory boards, persistence, verification record, per-persona isolation tests with two
  keys at once, cancellation, voice, deployment (serverless/GPU) and every GPU measurement: none done.
- Latency: no solo-versus-shared comparison on a GPU. On CPU the first word is as fast as solo; later
  words wait for the other hands' steps because one device steps them in turn.

## M3 (2026-12-02): durable state, lanes, effects, tasks
Built from manual ch. 07, 08, 10, 11, 13: `store.py` (append-only boards with supersession and transactional
sequence, lane registry, effect ledger with unknown outcomes, verdicts with late delivery, durable tasks, every
call persona-scoped, refuses to start without SYNX_DB); runtime registers every lane with its parent, gives each
big R three small r by default (ch. 08), refuses duplicate effects, stops on cancel, hands C's late objections to the
next turn; API adds tasks, cancel, boards, lanes, /health, rejects n!=1.
Run: 6 store tests, 3 API tests (memory, restart recovery, isolation between keys, loud failure), lane chain
L->B->R->3 r on Qwen3-0.6B (opening words of L/B/R/r seeded through the engine; the rest generated).
Fixed: a turn ended while B was still writing its <assign>.
Still not built/verified: tool results returning into a running lane across requests; free generation of the
tags by a small model; V (images); Embedder; Responses adapter; late-correction wording by L verified only by
storage and delivery, not behaviour; GPU deployment and latency measurements (need approval).
Decisions the manual leaves open and I chose: tag syntax, the "Note from X:" label, 4 slots, SQLite.

## M4 (2026-12-02): Responses adapter, tool-result return, capacity record, latency
Added: /v1/responses (messages, function calls, function_call_output, streaming; unsupported options rejected),
tool results returning settle their effect and resume execution from the durable Blueprint/Sketchpad, capacity limits
recorded on the Sketchpad. Full suite: 20 passed (Qwen3-0.6B, CPU).
Measured (tools/latency.py, CPU float32, 2 threads, 0.6B): L alone TTFT 0.73 s, inter-token 133 ms; with B 2.41 s /
373 ms; with B and C 2.36 s / 619 ms. This MISSES the manual's solo-equivalent L target on this hardware: hands
are stepped one after another, so L's step waits for the others. Fix needed: batch the hands' steps in one forward
and measure on the target GPU (needs approval). Not claimed solved.
Still not built: V/images, Embedder, learning/adapters (ch. 12), GPU deployment, tags generated freely by a small
model (only seeded openings tested), B-R explicit dialogue beyond attention, lane scheduler for conflicting writes.

## M5 (2026-12-02): batched decode step
`Engine.forward_batch`: all hands step in one pass (projections and MLP once over all hands; each hand's attention
layout unchanged; peers read as they stood at the step's start). Test: each hand's logits equal `forward`'s.
Suite: 21 passed. Latency on CPU (0.6B, 2 threads), alone vs with B and C: inter-token 128 ms -> 408 ms (was 619 ms
before batching); TTFT 0.69 s -> 2.5 s (B and C prompts are read before L's second word). Still short of the solo
target on this hardware; CPU matmuls grow with batch size, so the GPU measurement (needs approval) decides.

## M6 (2026-12-02): Adaptive Concurrency manual
Spec changed: every assignment starts with ONE small r (not three); the big R adds workers itself, no fixed count;
C objects to missed or wasteful splitting; the score trains the responsible big R through LoRA, every turn, behind a gate.
Built: runtime starts one worker per big R; C_ROLE/R_ROLE carry the new rule; `scoring.py` (decision record: initial
workers, feasible alternatives, overlap, dependencies, capacity, completion; correctness is a gate; illustrative
coefficients are parameters); store keeps decisions and training examples, rescored when an independent outcome
arrives; `learning.py` Learner: after each turn, a few LoRA steps on a shadow that shares the base tensors, promoted
live only through the gate (own lesson moved the right way, held-out good-vs-bad gap not worse, ordinary text within
5%), versioned per persona, atomic swap, rollback to baseline exact; API hands each finished turn to it off the
serving path (`create_app(..., learner=...)`).
Run on Qwen3-0.6B CPU: a real turn's decision was promoted; a poisoned lesson was refused with live weights untouched;
a too-large step was refused until the step size was lowered (lr 5e-5); rollback restored baseline logits exactly.
Not done: the learner is not yet switched on by server.py (needs the shadow/training worker on the GPU host and your
budget approval); per-persona adapters applied to one shared model serving several personas at once (the adapter is
process-wide today); V/images, Embedder; GPU latency measurement.

## M7: learning for every lobe (Learning and Weight Updates spec, saved in docs/manual)
- Every lobe is scored for its own contribution (`scoring.role_score`; objections of C charged only to the lobes they
  name) and leaves a lesson each turn (L, B, small r; R keeps its splitting-decision record). When the outcome arrives,
  `Store.rescore_task` adds the global score to every lesson of that task.
- `Learner` trains one LoRA lineage per (persona, role): policy loss = -advantage x log p(decision), advantage = reward
  minus the role's recent average; gate per role; promotion installs that persona's role only (`Engine.set_adapter`).
- Checkpoints keep adapter weights, optimizer state, step and a sha256 checked on load; `Learner.restore` reinstalls
  them after a restart and training resumes from the saved step/optimizer.
- Run (real Qwen3-0.6B, CPU): full suite 28 passed. In the real-turn test L and r were rejected by the gate (held-out
  gap), B and R promoted; a poisoned R lesson was refused; base weights bit-identical; reload identical.
- Not built from the spec: communication loss/gradient ownership tests (sections 4, 5, 10), C trained against external
  ground truth (6), unseen-task proofs for concurrency/communication learning and the controlled-control tests (14),
  total-loss with separate coefficients (9), durable off-worker checkpoint storage (13), V and C lobes' own learning.

## M8: one continuous mind: independent lifecycles, durable memory and time, latency
- Lifecycle (`runtime.Mind`): a request starts a `Flow` (L, B, C, R, r lanes) that runs on its own; `turn()` only reads
  it. The response ends when L finishes speaking, with or without tools. Lane events are recorded durably as they
  happen (`task_event`); calls issued after the answer are kept (`Store.pending_calls`) and handed to the next request,
  also after a restart. L holds only if it writes `<needs_result/>` (it needs an execution result to answer) and only
  until a call is issued. A new request tells every running flow (B, the task owner, receives the words as forced
  tokens; all lanes see them through global attention) and gets its own L at once.
- One stepper for all flows (`Engine.step`): every hand of every flow is stepped in a single batched pass, so
  conversation never queues behind execution. Learning wakes when a flow ends (`Mind.on_finish`).
- Memory and time: SQLite memories with kinds, supersession history, commitments, FTS5 recall, `temporal.brief`.
- Latency (CPU, 2 threads, Qwen3-0.6B): 3-hand step 329 -> ~195 ms; inter-token with B+C 487 -> 196 ms.
- Run: every test file passed separately (api 4, parity 3, learning 3, lifecycle 2, memory_time 8, runtime 4,
  scoring 3, sharing 5, store 6). Measured with a long task running: second answer ttft 3.1 s vs 2.7 s idle; its total
  13.6 s vs 8.1 s idle (twice the hands on 2 CPU threads; GPU batching is untested here).
- Fixed on the way: tool-result resumption was never triggered (brief was appended before the check).
- Not done: same changes in `synax`; GPU measurement/CUDA graphs; restart does not auto-resume interrupted lanes
  (they are reported as interrupted in the brief and a tool result resumes R from the blueprint).
