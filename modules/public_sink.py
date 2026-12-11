"""Public sink: the one place that decides what is published - the OBS voice, the on-air ledger, a public prompt.

Privacy is an invariant of the data, not a policy re-checked along the way:

* **Provenance.** Every entry point (a host chat line, the Studio mic, a Watch tick, a Screen Vision look, a Twitch
  message, a narrator beat) stamps a ``Provenance`` on its first line, before any hook, await or read: an immutable
  ``audience`` (private / public), the mode ``epoch`` it was admitted under, its ``lane`` and a unique ``turn``.
  Content derived from several inputs takes the most private of them (``merge``); content produced over a span of
  time (a frame being described) is ``settle``-d when it is finished.
* **One mode epoch.** Every Studio mode change goes through ``ModeEpochs.switch``: one step under one lock makes a
  new epoch and records which lanes it closed. A public stamp is *live* while no later epoch closed its lane, so a
  switch - or a bounce, Stream -> Personal -> Stream - between a stamp and its use makes it stale.
* **Sink gates** (``PublicSink``), the only place that says yes:
  (a) ``public_prompt``: a public prompt is rendered only for a live public turn, from public inputs only;
  (b) ``voice``: a voice event reaches OBS only for a live public turn, and passing this gate with audible audio
      is what "aired" means;
  (c) ``record``: the on-air ledger takes only public text whose audio aired (queued audio does not count).

Plain data, one lock and booleans: what a later Rust port needs.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, replace
import itertools
import threading
from typing import Any, Awaitable, Callable

PRIVATE = "private"
PUBLIC = "public"
# Which Studio modes keep a lane open. "cohost": the host's own turns on air; "twitch" / "commentary": the public
# lanes (viewer replies, the narrator; confirmed game results ride on "commentary").
LANE_OPEN_IN: dict[str, frozenset[str]] = {
    "cohost": frozenset({"stream"}),
    "twitch": frozenset({"auto", "stream"}),
    "commentary": frozenset({"auto", "stream"}),
}
AUDIBLE_EVENTS = ("pcm_start",)          # + a `speech` event that carries an audioUrl (a WAV that started playing)


@dataclass(frozen=True, slots=True)
class Provenance:
    audience: str                         # PRIVATE | PUBLIC
    epoch: int                            # the mode epoch it was admitted under
    lane: str                             # "cohost" | "twitch" | "commentary"
    turn: int = 0                         # unique per stamp: what "this turn aired" is keyed by

    @property
    def public(self) -> bool:
        return self.audience == PUBLIC


UNSTAMPED = Provenance(PRIVATE, 0, "cohost", 0)      # anything that was never stamped counts as private


def merge(first: Provenance, *others: Provenance | None) -> Provenance:
    """Derived content: the most private audience and the OLDEST epoch of its inputs (identity of `first`)."""
    out = first
    for p in others:
        if p is None:
            continue
        out = replace(out, audience=PRIVATE if PRIVATE in (out.audience, p.audience) else PUBLIC,
                      epoch=min(out.epoch, p.epoch))
    return out


class ModeEpochs:
    """The Studio mode and its epoch: every change, concurrent ones included, is one step under one lock."""

    def __init__(self, mode: str) -> None:
        self._lock = threading.Lock()
        self._mode = mode
        self._epoch = 0
        self._closed_at = {lane: 0 for lane in LANE_OPEN_IN}     # the last epoch that closed each lane
        self._turns = itertools.count(1)

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def epoch(self) -> int:
        return self._epoch

    def switch(self, mode: str) -> int | None:
        """Make `mode` current. Returns the new epoch (the switch handler acts on THAT), or None if unchanged."""
        with self._lock:
            if mode == self._mode:
                return None
            self._epoch += 1
            self._mode = mode
            for lane, open_in in LANE_OPEN_IN.items():
                if mode not in open_in:
                    self._closed_at[lane] = self._epoch
            return self._epoch

    def stamp(self, lane: str) -> Provenance:
        """The provenance of something entering on `lane` right now."""
        with self._lock:
            audience = PUBLIC if self._mode in LANE_OPEN_IN[lane] else PRIVATE
            return Provenance(audience, self._epoch, lane, next(self._turns))

    def live(self, prov: Provenance | None) -> bool:
        """Public, and its lane has not been closed since it was stamped."""
        if prov is None or not prov.public:
            return False
        with self._lock:
            return self._closed_at[prov.lane] <= prov.epoch and self._mode in LANE_OPEN_IN[prov.lane]

    def settle(self, prov: Provenance) -> Provenance:
        """Content finished now from something stamped earlier: private if its lane closed in between."""
        return prov if not prov.public or self.live(prov) else replace(prov, audience=PRIVATE)


Writer = Callable[..., Awaitable[Any]]


class PublicSink:
    """The three publish gates. `write(lane, text, channel=..., msg_id=..., login=...)` is the ledger writer; only
    this class calls it."""

    def __init__(self, modes: ModeEpochs, write: Writer, write_fact: Writer | None = None) -> None:
        self.modes = modes
        self._write = write
        self._write_fact = write_fact
        self._aired: collections.OrderedDict[int, None] = collections.OrderedDict()

    # (a) ---------------------------------------------------------------- public prompts
    def public_prompt(self, turn: Provenance | None, **inputs: tuple[Any, Provenance | None]) -> dict[str, Any] | None:
        """None: `turn` may not render a public prompt at all (private, or stale). Otherwise each named input's value
        when its provenance is public, else None (a private input never reaches the prompt)."""
        if not self.modes.live(turn):
            return None
        return {name: (value if prov is not None and prov.public else None) for name, (value, prov) in inputs.items()}

    # (b) ---------------------------------------------------------------- the OBS voice
    def voice(self, prov: Provenance | None, payload: dict[str, Any]) -> bool:
        """May this voice event reach OBS? Only for a live public turn. An audible event that passes marks the turn
        as aired."""
        if not self.modes.live(prov):
            return False
        kind = payload.get("type")
        if kind in AUDIBLE_EVENTS or (kind == "speech" and payload.get("audioUrl")):
            self._aired[prov.turn] = None
            while len(self._aired) > 256:
                self._aired.popitem(last=False)
        return True

    def aired(self, prov: Provenance | None) -> bool:
        return prov is not None and prov.public and prov.turn in self._aired

    # (c) ---------------------------------------------------------------- the on-air ledger
    async def record(self, prov: Provenance | None, text: str, *, channel: str, msg_id: str = "",
                     login: str = "") -> bool:
        """Her public line, once its audio aired, into `channel`'s ledger (the channel captured when the turn
        started, never the one current when the write runs)."""
        if not text or not self.aired(prov):
            return False
        return bool(await self._write(prov.lane, text, channel=channel, msg_id=msg_id, login=login))

    async def record_fact(self, prov: Provenance | None, sentence: str, *, channel: str) -> bool:
        """A confirmed game fact (not speech): recorded only while its lane is live."""
        if self._write_fact is None or not sentence or not self.modes.live(prov):
            return False
        return bool(await self._write_fact(sentence, channel=channel))
