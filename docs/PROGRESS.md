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
