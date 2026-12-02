# Synx: read first

1. The manuals `docs/manual/Synax_By_SAWII_Revised.pdf` and `docs/manual/Synax_By_SAWII_Adaptive_Concurrency.pdf` (text: `.txt`; the second supersedes the first on workers: one small r to start, no fixed count, scored, learned) are the specification. Chapter 06
   ("Binding connectivity specification") and Chapter 17 (Constitution) outrank any convenience.
2. This repository is built from the manual alone. Nothing is brought over from `synax` or
   `sawii-persona`.
3. Sharing: attention is global within a persona; activation sharing is all-or-nothing per route:
   an allowed route shares fully, every layer, nothing is blended into a receiver's own states, a
   prohibited route shares nothing. No gates, caps or mixing weights.
4. Never substitute mocks for production behaviour, remove a feature silently, expose credentials or
   bypass user approval. Do not start paid GPU work without approval; test on CPU first.
5. Update `docs/PROGRESS.md` after each milestone; report only what was actually run.
