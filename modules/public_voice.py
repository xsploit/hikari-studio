"""Public output policy: what Hikari may say on stream, and whether public speech can take the streamed path.

Every public line (a Twitch reply, an Auto Yapper beat) goes through this policy before Fish hears it:

* ``stream_ready()``: public speech can stream LLM -> per-phrase screen -> Fish PCM (Fish is the TTS, voice is on,
  Fish is configured, segmented playback is on). Otherwise public replies keep the whole-reply guard and classic
  synthesis.
* ``approve(text, timeout)``: the outbound check of one public line. ``ai.twitchOutputReview`` off (the default)
  = only the instant deterministic prompt-override check, no model call; on = the injected model review as well,
  bounded by ``timeout`` (a timeout or an error propagates to the caller, whose rules differ).
* ``phrase_gate(timeout, precheck=None)``: the per-utterance screen for streamed public speech (the
  ``phrase_gate`` of ``FishTtsStreamer.speak_stream``). Each call reviews EVERYTHING said so far in this utterance
  plus the new phrases, exactly as Fish will receive them, so the last call reviews the whole reply. ``precheck``
  (async, ``(said_so_far, phrases) -> bool``) runs first, without a model call (freshness / dedupe). Any False,
  timeout or error blocks the batch and the rest of the reply; a block by the reviewer (never by the precheck)
  calls ``on_blocked`` once.

All I/O is injected (the AI companion, the ``ai`` config section, the reviewer, the blocked counter), so the
policy is plain data in, bool out, and portable to another runtime.
"""
from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable

from modules.twitch_replies import obvious_prompt_override

PhraseGate = Callable[[list[str]], Awaitable[bool]]
Precheck = Callable[[list[str], list[str]], Awaitable[bool]]
Recheck = Callable[[], bool]


class PublicVoicePolicy:
    """The one outbound policy for public speech. Construct one per Studio event loop at composition."""

    def __init__(self, *, ai: Callable[[], Any], ai_cfg: Callable[[], dict[str, Any]],
                 review: Callable[[str], Awaitable[Any]], on_blocked: Callable[[], None] = lambda: None,
                 guard: Callable[[str], bool] = obvious_prompt_override) -> None:
        self._ai = ai                  # -> the AI companion (read live: the brain can be swapped at runtime)
        self._ai_cfg = ai_cfg          # -> the live `ai` config section
        self._review = review          # model review of one public line (used only when output review is on)
        self._on_blocked = on_blocked  # the existing outboundBlocked counter
        self._guard = guard            # deterministic prompt-override check (True = the line is an override)

    def stream_ready(self) -> bool:
        ai = self._ai()
        fish = getattr(ai, "fish_tts", None)
        return bool(getattr(ai, "public_voice_inline", False) and callable(getattr(ai, "generate_reply_with_voice", None))
                    and fish is not None and getattr(fish, "configured", False)
                    and ai.cfg.get("ttsEnabled", True) and self._ai_cfg().get("segmentedPlayback", True))

    async def approve(self, text: str, timeout: float) -> bool:
        if self._ai_cfg().get("twitchOutputReview", False) is not True:
            return bool(text and text.strip()) and not self._guard(text)
        return bool(await asyncio.wait_for(self._review(text), timeout))

    def phrase_gate(self, timeout: float, precheck: Precheck | None = None,
                    recheck: Recheck | None = None) -> PhraseGate:
        """`precheck` runs before the review (no model call); `recheck` runs again AFTER the review returns, because
        the world can change during that model call (an event expires, a viewer mention lands). Either False blocks
        the batch and the rest of the reply; only a review rejection counts as an outbound block."""
        said: list[str] = []           # one accumulated prefix per utterance (one gate per reply)

        async def gate(phrases: list[str]) -> bool:
            if precheck is not None and not await precheck(list(said), phrases):
                return False
            text = " ".join(p.strip() for p in (*said, *phrases) if p and p.strip())
            try:
                ok = await self.approve(text, timeout)
            except Exception:
                ok = False
            if not ok:
                self._on_blocked()
                return False
            if recheck is not None and not recheck():
                return False
            said.extend(phrases)
            return True
        return gate
