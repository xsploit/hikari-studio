"""Public sink: the one place that decides what is published - the OBS voice, the on-air ledger, a public prompt.

Audience follows the KIND of source, not the mode something arrived in:
* public whatever the mode: Twitch chat, game events and results, her own on-air replies, and a Gameplay Vision
  description of the OBS game source (viewers already see that window) - no stamp needed;
* always private, in every mode: the host's input (Studio mic, transcripts, typed Studio chat, calls) and her
  replies to it, private notes / history / recall - private by kind, never stamped;
* a screen look made for a Twitch turn (a viewer asked her to look) carries that turn's ``Provenance``: public
  only while the turn is live. The background Watch view only ever feeds private turns.

* **One mode epoch.** Every Studio mode change goes through ``ModeEpochs.switch`` (one step, one lock), recording
  which lanes it closed. A stamp is *live* while no later epoch closed its lane: a switch - or a bounce - between
  a stamp and its use makes it stale. A public reply turn is stamped when it starts, so Personal stops its voice.
* **Sink gates** (``PublicSink``), the only place that says yes:
  (a) ``public_prompt``: the only maker of a public prompt - for a live turn, from public-kind content plus the
      private-source inputs whose provenance is public;
  (b) ``voice``: a voice event reaches OBS only for a live public turn; the turn has *aired* once the audience
      actually got it (audio bytes, a WAV that started, or the text itself when TTS is off);
  (c) ``record`` / ``when_aired``: the ledger and reply history take a line only once it aired - now or later
      (a fallback WAV that starts after the turn finished).

Plain data, one lock and booleans: what a later Rust port needs.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, replace
import itertools
import threading
import time
from typing import Any, Awaitable, Callable

PRIVATE = "private"
PUBLIC = "public"
# Which Studio modes keep a public lane (viewer replies, the narrator) open.
# Health: an attempt (a public prompt was made for a live turn) that has not aired after AIR_GRACE_SEC counts as
# unaired. UNAIRED_IN_A_ROW of those, the newest no older than RECENT_SEC, means her public voice is not working
# (no reply generated, or no audio). A quiet stream (no attempts) is healthy: it clears after RECENT_SEC.
AIR_GRACE_SEC = 90.0
UNAIRED_IN_A_ROW = 3
RECENT_SEC = 180.0
LANE_OPEN_IN: dict[str, frozenset[str]] = {
    "twitch": frozenset({"stream"}),
    "commentary": frozenset({"stream"}),
}


@dataclass(frozen=True, slots=True)
class Provenance:
    audience: str                         # PRIVATE | PUBLIC
    epoch: int                            # the mode epoch it was stamped under
    lane: str                             # "twitch" | "commentary"
    turn: int = 0                         # unique per stamp: what "this turn aired" is keyed by

    @property
    def public(self) -> bool:
        return self.audience == PUBLIC


UNSTAMPED = Provenance(PRIVATE, 0, "", 0)       # anything that was never stamped (host input) counts as private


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
        """The provenance of something captured (or a public turn started) on `lane` right now."""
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
        """Content finished now from something captured earlier: private if its lane closed in between."""
        return prov if not prov.public or self.live(prov) else replace(prov, audience=PRIVATE)


@dataclass(frozen=True, slots=True)
class PublicPrompt:
    """Everything a public prompt is built from; only PublicSink.public_prompt makes one."""
    pinned: str = ""                      # her on-air ledger block
    dynamic: str = ""                     # live game data + the lane's instructions
    history: tuple[dict[str, str], ...] = ()   # the public thread (her Twitch replies) + this line
    aux: str = ""                         # reviewed Twitch chat background
    image: str | None = None              # a screen frame - only if captured on air
    screen: str | None = None             # a screen description - only if captured on air

    def context(self) -> Any:
        """The renderer's PromptContext. Its history is always a list, so no private memory is added to it."""
        from modules.memory_store import PromptContext
        return PromptContext(pinned=self.pinned, dynamic=self.dynamic, aux_user_message=self.aux,
                             history_override=list(self.history))


Writer = Callable[..., Awaitable[Any]]
Action = Callable[[], Awaitable[Any]]


class PublicSink:
    """The publish gates. `write(lane, text, channel=..., msg_id=..., login=...)` and `write_fact(sentence,
    channel=...)` are the ledger writers; only this class calls them."""

    def __init__(self, modes: ModeEpochs, write: Writer, write_fact: Writer | None = None, *,
                 spawn: Callable[[Awaitable[Any]], Any] | None = None,
                 text_only: Callable[[], bool] = lambda: False,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.modes = modes
        self._clock = clock
        self._attempts: collections.OrderedDict[int, float] = collections.OrderedDict()   # turn -> first prompt
        self._write = write
        self._write_fact = write_fact
        self._spawn = spawn
        self._text_only = text_only               # TTS off: the text itself is what the audience gets
        self._aired: collections.OrderedDict[int, None] = collections.OrderedDict()
        self._waiting: collections.OrderedDict[int, list[Action]] = collections.OrderedDict()

    # (a) ---------------------------------------------------------------- public prompts
    def public_prompt(self, turn: Provenance | None, *, pinned: str = "", dynamic: str = "",
                      history: Any = (), aux: str = "", image: tuple[Any, Provenance | None] = (None, None),
                      screen: tuple[Any, Provenance | None] = (None, None)) -> PublicPrompt | None:
        """None: `turn` may not render a public prompt (private, or stale). Public-kind content is taken as given;
        a private-source input only when its provenance is public."""
        if not self.modes.live(turn):
            return None
        if turn.turn not in self._attempts:
            self._attempts[turn.turn] = self._clock()
            while len(self._attempts) > 32:
                self._attempts.popitem(last=False)

        def on_air(value: Any, prov: Provenance | None) -> Any:
            return value if prov is not None and prov.public else None
        return PublicPrompt(pinned, dynamic, tuple(history), aux, on_air(*image), on_air(*screen))

    # (b) ---------------------------------------------------------------- the OBS voice
    def voice(self, prov: Provenance | None, payload: dict[str, Any]) -> bool:
        """May this voice event reach OBS (audio only)? Only for a live public turn. The turn has aired once the
        audience got something: a PCM chunk with bytes, a WAV that started, or - TTS off - the text."""
        if not self.modes.live(prov):
            return False
        kind = payload.get("type")
        audio = (kind == "pcm_chunk" and bool(payload.get("data"))) or (kind == "speech" and bool(payload.get("audioUrl")))
        if audio or (kind == "speech" and payload.get("text") and self._text_only()):
            self._mark_aired(prov)
        return kind != "speech" or bool(payload.get("audioUrl"))

    def _mark_aired(self, prov: Provenance) -> None:
        if prov.turn in self._aired:
            return
        self._aired[prov.turn] = None
        while len(self._aired) > 256:
            self._aired.popitem(last=False)
        for action in self._waiting.pop(prov.turn, ()):
            if self._spawn is not None:
                self._spawn(action())

    def health(self) -> dict[str, Any]:
        """Is her public voice working? See AIR_GRACE_SEC. Only attempts while a public lane was open count."""
        now = self._clock()
        unaired, newest = 0, None
        for turn, started in reversed(self._attempts.items()):
            if turn in self._aired:
                break
            if now - started < AIR_GRACE_SEC:
                continue                                  # still in flight
            unaired += 1
            newest = started if newest is None else newest
        failing = unaired >= UNAIRED_IN_A_ROW and newest is not None and now - newest <= RECENT_SEC
        return {"voiceOk": not failing, "unairedInARow": unaired}

    def aired(self, prov: Provenance | None) -> bool:
        return prov is not None and prov.public and prov.turn in self._aired

    # (c) ---------------------------------------------------------------- the ledger and reply history
    async def when_aired(self, prov: Provenance | None, action: Action) -> None:
        """Run `action` once `prov`'s turn aired: now, or when it does (never, if it never airs)."""
        if prov is None or not prov.public:
            return
        if prov.turn in self._aired:
            await action()
            return
        self._waiting.setdefault(prov.turn, []).append(action)
        while len(self._waiting) > 64:
            self._waiting.popitem(last=False)

    async def record(self, prov: Provenance | None, text: str, *, channel: str, msg_id: str = "",
                     login: str = "") -> bool:
        """Her public line into `channel`'s ledger (the channel captured when the turn started), only once aired."""
        if not text or not self.aired(prov):
            return False
        return bool(await self._write(prov.lane, text, channel=channel, msg_id=msg_id, login=login))

    async def record_fact(self, sentence: str, *, channel: str, result_key: str = "") -> bool:
        """A confirmed game result: public whatever the mode."""
        if self._write_fact is None or not sentence:
            return False
        if result_key:
            return bool(await self._write_fact(sentence, channel=channel, result_key=result_key))
        return bool(await self._write_fact(sentence, channel=channel))
