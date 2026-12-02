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

## Not built yet
Runtime turn (L/B/C/V start together, B lanes, R lanes, workers), C watching and flagging, tools,
HTTP API, memory boards, persistence, V, verification record, GPU/serverless deployment, latency
measurement (solo vs shared) on a GPU.
