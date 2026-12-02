"""Who may share what with whom: Chapter 06 of the manual, "Binding connectivity specification".

Two channels, configured and enforced independently.

* Attention (information access): global and bidirectional within one persona. Every hand reads the
  words every other hand of its persona has written, at every layer. (The manual's B-R attention
  exception is not applied: the owner's later amendment, 2026-11-28, has B and R share attention both
  ways.) A prohibited injection route does not prohibit attention.
* Activation (direct influence): only along the routes below. A route that exists shares fully, in every
  layer, and nothing is blended into the receiver's own states; a route that does not exist shares
  nothing. There is no partial sharing, gate, cap or mixing weight anywhere.

    L   sends only to B. Receives only from C.
    B   sends only to other B. Receives from L, C and fellow B.
    R   (big) sends to other big R and to its own small r. Receives from C and other big R.
    r   (small) exchanges with fellow workers of its own lane. Receives from its parent R and C.
        Does not inject into its parent, other lanes or other lobes.
    C   sends to L, every B, every big R, every small r and V. Receives nothing.
    V   sends nothing. Receives only from C.
    E   neither sends nor receives (proposed in the manual, unconfirmed).
"""
from __future__ import annotations

from dataclasses import dataclass

L, B, R, r, C, V, E = "L", "B", "R", "r", "C", "V", "E"
LOBES = (L, B, R, r, C, V, E)


@dataclass(frozen=True)
class Ident:
    """What the policy needs to know about a hand. ``lane`` names the execution lane of a big R and
    of its small r workers (same value for all of them); it is None for every other lobe."""
    persona: str
    lobe: str
    lane: str | None = None


def can_attend(reader: Ident, source: Ident) -> bool:
    """Attention is global within one persona; nothing crosses personas."""
    return reader.persona == source.persona


def can_inject(sender: Ident, receiver: Ident) -> bool:
    """May ``sender``'s activations be shared into ``receiver``? (Never into itself.)"""
    if sender.persona != receiver.persona:
        return False
    s, t = sender.lobe, receiver.lobe
    if s == C:
        return t in (L, B, R, r, V)
    if s == L:
        return t == B
    if s == B:
        return t == B
    if s == R:
        return t == R or (t == r and sender.lane is not None and sender.lane == receiver.lane)
    if s == r:
        return t == r and sender.lane is not None and sender.lane == receiver.lane
    return False  # V and E send nothing


def route_table() -> list[tuple[str, str]]:
    """Every lobe pair that has an activation route (lane rules apply on top)."""
    probe = {lobe: Ident("p", lobe, "x") for lobe in LOBES}
    other = {lobe: Ident("p", lobe, "x") for lobe in LOBES}
    return [(a, b) for a in LOBES for b in LOBES if can_inject(probe[a], other[b])]
