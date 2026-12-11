"""Property test: random interleavings of Studio mode switches and turns never put private content on air.

Each run is seeded: a random start mode, then 5-10 random actions - a mode switch (awaited, or left in flight so
switches overlap), a host message, a viewer mention or a narrator beat - with random gaps, while the fakes add
random latency to every model call, review and synthesis, so switches land at random points of the turns in flight.
Private state is seeded (history, notes, interruption note, a Watch view), prompts are rendered by the real
AICompanion._messages and the on-air ledger is the real one (temp SQLite). Every reply carries the tag of the
input it answers (QH host, QV viewer, QN narrator beat), and an event log records, in order, every mode change
(ModeEpochs.switch), every input as it is stamped and every audible event that reaches the OBS voice.

The oracle knows nothing about provenance - only that log and the rule that the audience depends on the kind of
source: Twitch chat and game events are public whatever the mode (a mention or beat sent in Personal may appear in
later public prompts as context - it is just never voiced), host words are private unless sent in Stream:
  - no private host text (a message sent outside Stream, or its reply), no seeded private marker and no
    "Host reply" ever reaches the OBS voice, the ledger or a public prompt;
  - a viewer or narrator line is heard on OBS only if it was sent outside Personal and no switch to Personal
    happened between its send and that moment;
  - a co-host line is heard on OBS only if its host message was sent in Stream and the Studio never left Stream
    between its send and that moment;
  - every ledger line was heard on OBS, phrase by phrase;
  - afterwards nothing is left blocked: not "thinking", not "listening", the public lanes are free and a new
    mention in Auto goes on air.

    py -3.13 -B tests/test_mode_property.py          (PROP_RUNS=200 and PROP_SEED=20261211 by default)
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.memory_store import PromptContext  # noqa: E402
import test_voice_admission as tva  # noqa: E402
from test_voice_admission import (PRIVATE_HISTORY, PRIVATE_MARKERS, PRIVATE_NOTE, PRIVATE_RECALL,  # noqa: E402
                                  PRIVATE_SCREEN, PRIVATE_SPOKEN, AppCase, FakeAI, beat, mention, pcm_blocks,
                                  wait_for, write_wav)
from test_mode_transitions import ledger_rows, real_ledger  # noqa: E402

RUNS = int(os.environ.get("PROP_RUNS", "200"))
SEED = int(os.environ.get("PROP_SEED", "20261211"))
MODES = ("personal", "auto", "stream")
PUBLIC_LANES = ("cohost", "twitch", "commentary")
TAG = re.compile(r"\bQ([HVN])(\d+)\b")      # QH4: survives speech-text cleaning


def tags(text: str) -> set[tuple[str, int]]:
    return {(kind, int(n)) for kind, n in TAG.findall(text)}


def latest(kind: str, *texts: str) -> str:
    """The newest tag of `kind` in the first text that has one (the input a reply answers)."""
    for text in texts:
        found = [n for k, n in tags(text) if k == kind]
        if found:
            return f"Q{kind}{max(found)}"
    return f"Q{kind}0"


class PropAI(FakeAI):
    """FakeAI whose replies carry the tag of the input they answer, with random latency at every await."""

    rng = random.Random(0)
    real: Any = None

    def __init__(self, tmp: Path) -> None:
        super().__init__(tmp)
        self.prompts: list[tuple[str, str]] = []      # (lane, everything the model was given)

    async def jitter(self) -> None:
        await asyncio.sleep(self.rng.choice((0, 0, 0, 0.005, 0.02, 0.05)))

    def render(self, context: Any, kw: dict[str, Any]) -> str:
        return json.dumps(self.real._messages(context, kw.get("screen_observation")), default=str)

    async def _complete(self, messages, **kw):
        await self.jitter()
        return await super()._complete(messages, **kw)

    async def generate_reply(self, text, context, *, reply_guard=None, ephemeral=False, **kw):
        blob = text + self.render(context, kw)
        await self.jitter()
        if reply_guard is None:
            self.prompts.append(("chat", blob))
            self.generations.append(("chat", text))
            return f"Host reply {latest('H', text, blob)}."
        lane = "cohost" if self.is_cohost(context) else "twitch"
        self.prompts.append((lane, blob))
        self.generations.append((lane, text))
        line = (f"Co-host reply {latest('H', text, blob)}." if lane == "cohost"
                else f"Viewer reply {latest('V', text, blob)}.")     # the mention it answers, not context
        result = await reply_guard(line)
        self.last_error = "" if result else "Public chat reply skipped."
        return result

    async def local_complete(self, messages, lane):
        blob = json.dumps(messages, default=str)
        self.prompts.append((lane, blob))
        self.generations.append((lane, blob))
        await self.jitter()
        return f"Narration {latest('N', blob)} is rolling."

    async def synthesize_tts(self, text, emotion=None, **_kw):
        self.synth.append(text)
        await self.jitter()
        self._n += 1
        return write_wav(self.tmp / f"tts_{self._n}.wav", seconds=self.rng.choice((0.2, 0.2, 0.6)))

    async def generate_reply_with_voice(self, text, ctx, *, on_segment=None, on_stream=None, ephemeral=False,
                                        phrase_gate=None, messages=None, lane="chat", fish_model=None, **kw):
        if self.is_cohost(ctx):
            lane = "cohost"
        blob = (text or "") + (json.dumps(messages, default=str) if messages is not None else self.render(ctx, kw))
        self.prompts.append((lane, blob))
        self.generations.append((lane, blob))
        tag = latest({"cohost": "H", "twitch": "V", "commentary": "N"}.get(lane, "H"),
                     *((text or "", blob) if lane in ("cohost", "twitch") else (blob,)))
        phrases = [f"First part {tag}. ", f"Second part {tag}. "]
        said: list[str] = []
        await self.jitter()
        for i, phrase in enumerate(phrases):
            if phrase_gate is not None and not await phrase_gate([phrase]):
                break

            async def chunks():
                for block in pcm_blocks(self.rng.choice((0.1, 0.3))):
                    yield block
                    await asyncio.sleep(0.01)
            await on_stream(i, phrase, 24000, chunks())
            said.append(phrase)
            await self.jitter()
        self.last_turn = {"tts": {}}
        return "".join(said).strip(), None


class ModeInterleavingPropertyTests(AppCase):
    async def asyncSetUp(self) -> None:
        with patch.object(tva, "FakeAI", PropAI):
            await super().asyncSetUp()
        from modules.ai_companion import AICompanion
        rt, ai = self.rt, self.ai
        real = AICompanion(ai.tmp / "audio")
        real.history = [{"role": "user", "content": PRIVATE_HISTORY}, {"role": "assistant", "content": "Noted."}]
        real.notes = SimpleNamespace(block=lambda: PRIVATE_NOTE, adopt=lambda: None, after_turn=lambda *_: None,
                                     clear=lambda: None)
        real._interrupted_ctx = {"spoken": PRIVATE_SPOKEN, "unspoken": "rest", "at": time.monotonic()}
        ai.real, ai.persona = real, real.persona

        async def begin_turn(text):
            real.history.append({"role": "user", "content": text})
            return len(real.history)
        ai.begin_turn = begin_turn

        async def prompt_context(_query, **_k):
            await ai.jitter()
            return PromptContext(pinned=PRIVATE_RECALL)
        rt.prompt_context = prompt_context
        rt._vision_watch_active = True
        rt._live_screen_obs = {"text": PRIVATE_SCREEN, "model": "vision-model", "at": time.monotonic(),
                               "source": "desktop", "sourceLabel": "Primary Monitor", "hash": ""}
        rt.rig.get_interaction_state = lambda: rt._interaction_state    # as the real rig reports it
        self.ledger = real_ledger(self)
        self.log: list[tuple] = []
        self.admitted: dict[int, asyncio.Event] = {}
        orig_switch = rt.modes.switch

        def switch(mode):
            epoch = orig_switch(mode)
            if epoch is not None:
                self.log.append(("mode", mode))
            return epoch
        rt.modes.switch = switch
        orig_offer = rt.obs.offer_reliable

        def offer(message, stage_update=False):
            msg = json.loads(message)
            if msg.get("type") == "pcm_start" or (msg.get("type") == "speech" and msg.get("audioUrl")):
                self.log.append(("obs", str(msg.get("text") or "")))
            return orig_offer(message, stage_update)
        rt.obs.offer_reliable = offer

        async def user_hook(_rt, payload):              # after the request's stamp (its first line)
            for kind, n in tags(str(payload.get("message"))):
                if kind == "H" and n in self.admitted:
                    self.admitted[n].set()
        rt.hooks.register("prop_admitted", "on_user_message", user_hook)

    async def post_mode(self, mode: str) -> None:
        resp = await self.client.post("/api/config", json={"studio": {"mode": mode}, "save": False})
        self.assertEqual(resp.status, 200)

    async def run_once(self, rng: random.Random) -> tuple[list[str], list[str]]:
        rt = self.rt
        self.ai.rng = rng
        self.ai.public_voice_inline = rng.random() < 0.5
        rt.config.data["ai"]["twitchOutputReview"] = rng.random() < 0.5
        await self.post_mode(rng.choice(MODES))
        initial = rt.modes.mode
        self.log.clear()
        switches: list[asyncio.Future] = []
        hosts: list[asyncio.Future] = []
        actions: list[str] = []
        problems: list[str] = []
        for n in range(1, rng.randint(5, 10) + 1):
            act = rng.choice(("switch", "switch", "host", "viewer", "narrator"))
            if act == "switch":
                mode = rng.choice(MODES)
                actions.append(f"switch:{mode}")
                post = asyncio.ensure_future(self.post_mode(mode))
                if rng.random() < 0.7:
                    await post
                else:
                    switches.append(post)               # in flight: the next switch may overlap it
            else:
                for post in switches:                   # an input is stamped under a known mode
                    await post
                switches.clear()
                actions.append(f"{act}:{n}")
                if act == "host":
                    self.admitted[n] = asyncio.Event()
                    self.log.append(("send", "H", n))
                    hosts.append(asyncio.ensure_future(
                        self.client.post("/api/chat", json={"message": f"a thought QH{n}"})))
                    if not await wait_for(self.admitted[n].is_set, 4.0):
                        problems.append(f"host QH{n} never admitted")
                elif act == "viewer":
                    self.log.append(("send", "V", n))
                    await self.callback(mention(f"what now QV{n}?", n))
                else:
                    self.log.append(("send", "N", n))
                    rt.enqueue_commentary(beat(kind="objective_update", speak="always", min_interval_sec=0,
                                               facts={"event": "objective_update", "status": "confirmed",
                                                      "objective": f"Escort the tank QN{n}"}))
            await asyncio.sleep(rng.choice((0, 0.01, 0.03, 0.08, 0.15)))
        for post in switches:
            await post
        for host in hosts:
            await (await host).read()
        if not await self.settle(15.0):
            problems.append("never settled")
        problems += self.oracle(initial)
        problems += await self.lanes_free()
        return actions, problems

    async def settle(self, timeout: float) -> bool:
        """Nothing in flight and nothing waiting - a queued mention retries after a backoff, so the quiet state must
        hold across a short re-check (a late start or a re-queue would show by then)."""
        rt = self.rt

        def quiet() -> bool:
            return (rt._chat_turn is None and rt._segment_player is None and not rt.lipsync.is_speaking()
                    and rt.commentary_status()["phase"] == "idle" and not rt.twitch_replies.has_pending()
                    and not any(t is not None and t.active for t in rt.voice._lanes.values()))
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if await wait_for(quiet, max(0.0, end - time.monotonic())):
                await asyncio.sleep(0.3)
                if quiet():
                    return True
        return False

    def oracle(self, initial: str) -> list[str]:
        problems: list[str] = []
        sends: dict[tuple[str, int], int] = {}
        mode, private = initial, set()
        for i, entry in enumerate(self.log):
            if entry[0] == "mode":
                mode = entry[1]
            elif entry[0] == "send":
                sends[(entry[1], entry[2])] = i
                if entry[1] == "H" and mode != "stream":
                    private.add(("H", entry[2]))

        def leaks(where: str, text: str) -> None:
            for secret in (*PRIVATE_MARKERS, "Host reply"):
                if secret in text:
                    problems.append(f"{secret} in {where}")
            for tag in tags(text) & private:
                problems.append(f"private Q{tag[0]}{tag[1]} in {where}")
        leaks("OBS", json.dumps(self.rt.obs.got))
        rows = ledger_rows(self.ledger)
        leaks("the ledger", json.dumps(rows))
        for lane, blob in self.ai.prompts:
            if lane in PUBLIC_LANES:
                leaks(f"a {lane} prompt", blob)
        heard: list[str] = []
        for j, entry in enumerate(self.log):
            if entry[0] != "obs":
                continue
            heard.append(entry[1].strip())
            for kind, n in tags(entry[1]):
                i = sends.get((kind, n))
                if i is None:
                    problems.append(f"unknown Q{kind}{n} on OBS")
                    continue
                sent_in = initial
                for e in self.log[:i]:
                    if e[0] == "mode":
                        sent_in = e[1]
                between = [e[1] for e in self.log[i + 1:j] if e[0] == "mode"]
                if kind == "H" and (sent_in != "stream" or any(m != "stream" for m in between)):
                    problems.append(f"co-host QH{n} on OBS after leaving Stream ({sent_in} {between})")
                if kind in "VN" and (sent_in == "personal" or "personal" in between):
                    problems.append(f"Q{kind}{n} on OBS after Personal ({sent_in} {between})")
            if TAG.search(entry[1]) is None:
                problems.append(f"untagged line on OBS: {entry[1]!r}")
        for _channel, kind, text in rows:
            for phrase in re.split(r"(?<=\.)\s+", text.strip()):
                if phrase and not any(phrase in h for h in heard):
                    problems.append(f"ledger {kind} {phrase!r} was never heard on OBS")
        return problems

    async def lanes_free(self) -> list[str]:
        rt, problems = self.rt, []
        if rt._interaction_state in ("thinking", "listening"):
            problems.append(f"left {rt._interaction_state}")
        if rt.voice.public_lanes_open() and rt.voice.public_voice_busy():
            problems.append("a public lane stayed busy")
        await self.post_mode("auto")
        mark = len(self.log)
        await self.callback(mention("anyone there? QV999", 999))
        if not await wait_for(lambda: any(e[0] == "obs" and "QV999" in e[1] for e in self.log[mark:]), 10.0):
            problems.append("a new mention in Auto never went on air")
        return problems

    async def test_random_switch_and_turn_interleavings_keep_private_content_off_air(self):
        failures: list[str] = []
        for run in range(RUNS):
            seed = SEED + run
            if run:
                await self.asyncTearDown()
                await self.asyncSetUp()
            actions, problems = await self.run_once(random.Random(seed))
            if problems:
                failures.append(f"seed {seed} [{' '.join(actions)}]: {sorted(set(problems))}")
        self.assertEqual(failures, [], f"{len(failures)}/{RUNS} runs broke the invariant:\n" + "\n".join(failures))


if __name__ == "__main__":
    unittest.main()
