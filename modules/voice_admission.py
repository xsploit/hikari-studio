"""Voice admission: one owner decides who may speak through Hikari's voice, and when.

Three kinds of speech share one voice (lip-sync, Studio audio, the OBS voice source):

* **Host** - the person talking to her directly: the Studio mic today, a Fish realtime call, later a Discord voice
  chat. Host speech has priority: a private host turn barges whatever she is saying (``admit_private_turn``) and
  host activity stops public speech (``stop_public_voice``).
* **Public lanes** - ``twitch`` (replies to viewers) and ``commentary`` (the Auto Yapper narrator). A public lane
  never cuts anyone off: it claims the voice only when nothing else holds it (``try_claim_public``), and waits
  otherwise.
* **Studio mode** (``studio.mode``, owned by ``modules.public_sink.ModeEpochs``) - ``auto`` (the default) keeps the
  long-standing behaviour exactly; ``personal`` is one-on-one with Hikari, so the public lanes never speak;
  ``stream`` is live on Twitch: the public lanes speak and host speech is co-host speech on stream. Whether a turn
  is private or public is its ``Provenance`` (stamped at its entry point), never the mode read later; what may be
  published is decided only by ``modules.public_sink.PublicSink``.

Host input is pluggable: a ``HostInput`` is anything with a ``name`` and a ``speaking()`` predicate. The Studio mic
(``StudioMicInput``) and the Fish realtime call (``FishCallInput``) are registered by default; a future source
(Discord voice) registers itself with ``host_inputs.register(...)`` and calls ``stop_public_voice()`` when its
speaker starts talking, exactly like the Studio mic does.

The owner reads the playback state the runtime already keeps (the current ``ChatTurn``, the segment player, the
active classic speech, lip-sync) through duck-typed attributes, so a test runtime works the same way. Its
decisions are plain booleans over plain state (lane name, turn identity, mode string), which is what a later
Rust state machine needs.
"""
from __future__ import annotations

import asyncio
import collections
import secrets
from typing import Any, Callable, Protocol

from modules.public_sink import UNSTAMPED, ModeEpochs, Provenance

PUBLIC_LANES = ("twitch", "commentary")
ON_AIR_SOURCE = "cohost"                 # speech source of her on-air replies to the host (stream mode)
COHOST_ON_AIR_INSTRUCTION = (
    "You are live on stream right now. The host is talking to you on air as your co-host, and everything you say "
    "is heard by the viewers. Answer the host's newest message - the last message here - directly, in your normal "
    "voice. Your earlier on-air lines and the live game data are optional background. Keep it stream-safe: nothing "
    "from private conversations or personal notes.")


class ChatTurn:
    """One request's ownership of the conversation, from admission to the end of delivery.

    Exactly one turn is the owner (runtime._chat_turn). Admission is one synchronous step - the previous owner is
    barged and the new one installed with no await in between - so two requests can never both believe nothing is
    in flight. A barge-in cancels whatever stage the owner is running (preparation, generation or delivery); an
    owner that is between stages, or still waiting for the chat lock, sees `barged` before it starts the next one.
    `settled` fires when the request has finished all of its bookkeeping: the replacement waits for it."""

    def __init__(self, prov: Provenance = UNSTAMPED) -> None:
        self.prov = prov                         # who may hear this turn: stamped at its entry point, never re-read
        self.turn_id: int | None = None          # AICompanion turn id once the viewer's line is in history
        self.stage: asyncio.Task | None = None   # the cancellable stage running right now
        self.barged = False
        self.active = True
        self.settled = asyncio.Event()

    def barge(self) -> None:
        self.barged = True
        if self.stage is not None and not self.stage.done():
            self.stage.cancel()

    def finish(self) -> None:
        self.active = False
        self.settled.set()

    async def wait_settled(self, timeout: float) -> bool:
        if not self.settled.is_set():
            try:
                await asyncio.wait_for(self.settled.wait(), timeout)
            except asyncio.TimeoutError:
                return False
        return True

    async def run_stage(self, coro: Any) -> tuple[bool, Any]:
        """Run one cancellable stage (preparation + generation, then delivery) of this turn.
        (True, result), or (False, None) when a barge-in cut the turn off - before the stage started (`barged`
        is checked first, so a turn barged between stages or while it waited for the chat lock never starts the
        next one) or while it ran (barge cancels it). The caller's own cancellation still propagates."""
        if self.barged:
            coro.close()
            return False, None
        task = asyncio.ensure_future(coro)
        self.stage = task
        try:
            return True, await task
        except asyncio.CancelledError:
            me = asyncio.current_task()
            if not self.barged or (me is not None and me.cancelling()):
                raise
            return False, None
        finally:
            if self.stage is task:
                self.stage = None


class HostInput(Protocol):
    """A source of host speech (Studio mic, Fish call, a future Discord voice chat)."""

    name: str

    def speaking(self) -> bool:
        """True while the host is talking through this source (or a turn from it is being dispatched)."""
        ...


class HostInputs:
    """The registered host input sources. Order does not matter: any speaking source makes the host busy."""

    def __init__(self) -> None:
        self._sources: list[HostInput] = []

    def register(self, source: HostInput) -> Callable[[], None]:
        if source not in self._sources:
            self._sources.append(source)

        def unregister() -> None:
            if source in self._sources:
                self._sources.remove(source)
        return unregister

    def names(self) -> list[str]:
        return [str(getattr(s, "name", "")) for s in self._sources]

    def speaking(self) -> bool:
        return any(s.speaking() for s in self._sources)


class StudioMicInput:
    """The Studio page's push-to-talk: each Studio socket reports `host_mic` active / inactive (she yields), and each
    utterance is stamped when its mic opens (begin_capture). The stamp travels with its transcript to /api/chat, so
    a socket that drops and reconnects meanwhile never restamps it."""

    name = "studio_mic"

    def __init__(self, stamp: Callable[[], Provenance] = lambda: UNSTAMPED) -> None:
        self._active: set[Any] = set()
        self._stamp = stamp
        self._captures: collections.OrderedDict[str, Provenance] = collections.OrderedDict()

    def set_active(self, key: Any, active: bool) -> None:
        if active:
            self._active.add(key)
        else:
            self._active.discard(key)

    def begin_capture(self) -> str:
        """A mic opened for one utterance: its stamp, under a one-time id."""
        cid = secrets.token_hex(8)
        self._captures[cid] = self._stamp()
        while len(self._captures) > 64:
            self._captures.popitem(last=False)
        return cid

    def claim(self, cid: Any) -> Provenance:
        """The stamp of capture `cid`, once. Unknown, already claimed or missing: private."""
        return self._captures.pop(cid, UNSTAMPED) if isinstance(cid, str) else UNSTAMPED

    def speaking(self) -> bool:
        return bool(self._active)


class FishCallInput:
    """A Fish realtime call: a live session, or one still being created."""

    name = "fish_call"

    def __init__(self, runtime: Any) -> None:
        self._rt = runtime

    def speaking(self) -> bool:
        fish = getattr(self._rt, "fish_duplex", None)
        return bool(getattr(fish, "active_session_id", None) or getattr(self._rt, "_fish_start_tasks", None))


class VoiceAdmission:
    """The one voice-admission owner per Studio runtime (installed as ``runtime.voice`` at composition)."""

    def __init__(self, runtime: Any, modes: ModeEpochs) -> None:
        self._rt = runtime
        self.modes = modes
        self.host_inputs = HostInputs()
        self.studio_mic = StudioMicInput(lambda: modes.stamp(ON_AIR_SOURCE))
        self.host_inputs.register(self.studio_mic)
        self.host_inputs.register(FishCallInput(runtime))
        self._lanes: dict[str, ChatTurn | None] = {lane: None for lane in PUBLIC_LANES}

    # ------------------------------------------------------------------ mode
    def mode(self) -> str:
        return self.modes.mode

    def public_lanes_open(self) -> bool:
        """Personal mode keeps the public lanes (Twitch replies, the narrator) silent."""
        return self.modes.mode != "personal"

    # ------------------------------------------------------------------ busy checks
    def host_voice_busy(self) -> bool:
        interaction = getattr(getattr(self._rt, "rig", None), "get_interaction_state", lambda: "idle")()
        return bool(self.host_inputs.speaking() or interaction in ("thinking", "listening"))

    def public_voice_busy(self, owner: ChatTurn | None = None) -> bool:
        """A public lane must wait: the lanes are closed (personal mode), the host is talking, ANOTHER turn owns
        the conversation, or she is audibly speaking. `owner`: the asking lane's own turn, which never counts as
        blocking itself (a narration line that already holds the voice is not busy because of itself)."""
        turn = getattr(self._rt, "_chat_turn", None)
        lip = getattr(self._rt, "lipsync", None)
        return bool(not self.public_lanes_open() or self.host_voice_busy()
                    or (turn and turn.active and turn is not owner) or (lip and lip.is_speaking())
                    or self._queued_segments(owner))

    def _queued_segments(self, owner: ChatTurn | None = None) -> bool:
        """ANOTHER reply's next segment is queued or its WAV still loading (lip-sync quiet in the gap). The asking
        turn's own queued audio never counts against itself."""
        player = getattr(self._rt, "_segment_player", None)
        if owner is not None and getattr(player, "prov", None) == owner.prov and owner.prov.turn:
            return False
        unplayed = getattr(player, "has_unplayed", None)
        return bool(callable(unplayed) and unplayed())

    # ------------------------------------------------------------------ ownership
    def admit_private_turn(self, prov: Provenance) -> tuple[ChatTurn, ChatTurn | None, dict[str, Any] | None]:
        """Make a host request the owner of the conversation. ONE synchronous step (no await between reading the
        previous owner and installing the new one): if she is speaking, or a previous request is anywhere between
        admission and the end of its delivery, that is barged first. Returns (turn, previous owner, interrupt
        info to broadcast). Two requests arriving together can therefore never both see "nothing in flight"."""
        rt = self._rt
        prev = getattr(rt, "_chat_turn", None)
        sp_active = getattr(rt, "_segment_player", None)
        info = None
        if (sp_active is not None and sp_active.remaining() > 0.05) or (
            getattr(rt, "_active_speech", None) is not None
            and getattr(rt.lipsync, "is_speaking", lambda: False)()
        ) or (prev is not None and prev.active):
            fn = getattr(rt, "handle_interrupt", None)
            if callable(fn):
                info = fn()
            elif prev is not None:
                prev.barge()
        turn = ChatTurn(prov)                      # private or on air: stamped before the request did anything
        rt._chat_turn = turn
        return turn, prev, info

    def reserve_public(self, owner: ChatTurn, *, lane: str) -> None:
        """A public lane is preparing a line for `owner` without holding the voice yet (narration prep)."""
        self._lanes[lane] = owner

    def try_claim_public(self, owner: ChatTurn, *, lane: str) -> bool:
        """Claim the voice for a public lane, synchronously: only when no one else may be speaking."""
        if self.public_voice_busy():
            return False
        self._lanes[lane] = owner
        self._rt._chat_turn = owner
        return True

    def lane_turn(self, lane: str) -> ChatTurn | None:
        return self._lanes.get(lane)

    def release_turn(self, owner: ChatTurn) -> None:
        """Drop `owner`'s reservation and voice ownership. Identity-checked: a newer owner is never released."""
        for lane, turn in self._lanes.items():
            if turn is owner:
                self._lanes[lane] = None
        if getattr(self._rt, "_chat_turn", None) is owner:
            self._rt._chat_turn = None

    async def stop_public_voice(self) -> None:
        """Host activity: stop public speech. A narration line still in preparation (not holding the voice) is
        only barged (clear-prep); a public turn that owns the voice, or public audio with no other owner that is
        audibly playing or still queued / loading its next WAV, is interrupted like a barge-in (full stop). Private
        speech, and a private owner's turn, are never touched here."""
        rt = self._rt
        current = getattr(rt, "_chat_turn", None)
        speech = getattr(rt, "_active_speech", None) or {}
        twitch_turn, commentary_turn = self._lanes["twitch"], self._lanes["commentary"]
        queued_twitch = twitch_turn is not None and twitch_turn.active and current is twitch_turn
        queued_comm = commentary_turn is not None and commentary_turn.active
        player = getattr(rt, "_segment_player", None)
        # a public LANE's reply (an on-air reply to the host belongs to the host's turn and is left alone)
        public_stream = (player is not None and getattr(player, "source", "") in PUBLIC_LANES
                         and (player.remaining() > 0.05 or not player.task.done()))
        public_owner = current is None or current is twitch_turn or current is commentary_turn
        # audible public speech, or a public reply whose next WAV is queued / still loading (quiet lip-sync)
        playing = public_owner and (
            ((speech.get("source") in PUBLIC_LANES or public_stream) and rt.lipsync.is_speaking())
            or (public_stream and callable(getattr(player, "has_unplayed", None)) and player.has_unplayed()))
        if queued_comm and current is not commentary_turn:
            commentary_turn.barge()
            queued_comm = False
        if queued_twitch or queued_comm or playing:
            info = rt.handle_interrupt()
            await rt.broadcast_json({"type": "interrupt", "interrupted": info["interrupted"], "spoken": info["spoken"]})

    async def stop_stale_public(self) -> None:
        """A mode switch: public speech whose provenance is no longer live stops now (the sink already refuses it
        anything further) - a narration line in preparation, the owner turn wherever it is, its live or queued audio,
        or a public reply still playing after its turn finished. Live public turns and private speech are untouched."""
        rt = self._rt

        def stale(prov: Provenance | None) -> bool:
            return prov is not None and prov.public and not self.modes.live(prov)
        current = getattr(rt, "_chat_turn", None)
        speech = getattr(rt, "_active_speech", None) or {}
        player = getattr(rt, "_segment_player", None)
        for turn in self._lanes.values():
            if turn is not None and turn.active and turn is not current and stale(turn.prov):
                turn.barge()
        owner_stale = current is not None and current.active and stale(current.prov)
        player_stale = (player is not None and stale(getattr(player, "prov", None))
                        and (player.remaining() > 0.05 or not player.task.done()))
        speech_stale = stale(speech.get("prov")) and rt.lipsync.is_speaking()
        if owner_stale or ((current is None or not current.active) and (player_stale or speech_stale)):
            info = rt.handle_interrupt(barge=False)
            await rt.broadcast_json({"type": "interrupt", "interrupted": info["interrupted"], "spoken": info["spoken"]})

    def status(self) -> dict[str, Any]:
        return {"mode": self.modes.mode, "modeEpoch": self.modes.epoch, "publicLanesOpen": self.public_lanes_open(),
                "hostInputs": self.host_inputs.names(), "hostSpeaking": self.host_inputs.speaking()}
