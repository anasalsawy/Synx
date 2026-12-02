# Synx

A distributed artificial mind built from the Synax manual (`docs/manual/`). One persona, many
concurrent hands (L, B, R, r, C, V) that think on one model and share while they think.

Sharing, in one paragraph: **attention** is global within a persona (every hand reads what every other
hand has written, at every layer); **activation** is all-or-nothing per route (Chapter 6 of the manual):
along an allowed route a sender's states are written, in full and at every layer, into reserved slot
positions of the receiver (the original Sync design); a prohibited route shares nothing. Nothing is
ever blended into a hand's own states, and there is no gate, cap or mixing weight.

Code: `src/synx/policy.py` (routes), `src/synx/engine.py` (the shared compute). Tests run the real
Qwen3 model on CPU: `SYNX_MODEL=/path/to/Qwen3-0.6B pytest tests`.
