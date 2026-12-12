"""Narrator reactor: the gate (speak lanes, kind cooldown, no status narration), urgency, the joke-angle deck,
running bits, trigger facts, the banned-phrase / repeat check with one regeneration, and the `narrator` settings.

Part 1 tests modules/narrator_reactor.py directly (fake clock, seeded RNG, fake LLM attempts).
Part 2 drives the REAL server.build_app commentary queue (enqueue_commentary -> drain_commentary ->
_deliver_commentary -> _build_commentary_messages) on a minimal fake runtime: the language model is a scripted
`ai.local_complete`, speech is a fake `speak_text`. No network, no API keys, no audio.

    py -3.13 -B tests/test_narrator_reactor.py
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

from core.config import ConfigStore, default_config, sanitize_narrator_patch  # noqa: E402
from core.game_events import make_event, speech_event  # noqa: E402
from modules import narrator_reactor as nr  # noqa: E402
from modules.narrator_reactor import (  # noqa: E402
    ANGLES, Attempt, DEFAULT_NARRATOR_CFG, LineVerdict, NarratorReactor, mood_bucket, producer_cadence, queue_rank,
    should_replace, similarity, skips_cooldown,
)
import server  # noqa: E402

ANGRY = {"valence": -0.6, "arousal": 0.7, "label": "a bit down and energetic"}
SMUG = {"valence": 0.6, "arousal": 0.1, "label": "upbeat and relaxed"}
SAD = {"valence": -0.6, "arousal": -0.5, "label": "a bit down and low-energy, sleepy"}
CALM = {"valence": 0.0, "arousal": 0.0, "label": "calm, at baseline"}


class Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def reactor(**cfg: Any) -> tuple[NarratorReactor, Clock]:
    clock = Clock()
    return NarratorReactor(cfg, clock=clock, rng=random.Random(7)), clock


def ev(kind: str = "died", **kw: Any) -> dict[str, Any]:
    facts = kw.pop("facts", {"cause": "a falling crate"})
    return make_event(kind, source="test", facts=facts, **kw)


# ============================================================================================ part 1: pure reactor

class GateTests(unittest.TestCase):
    def test_silent_never_prompts_but_is_recorded_for_bits(self):
        r, _ = reactor()
        bits = {"killed_by": {"[BOT]Morgan": 2}}
        gate = r.gate(ev("class_swap_like", speak="silent", facts={"killer": "[BOT]Morgan", "bits": bits}))
        self.assertEqual((gate.prompt, gate.reason), (False, "silent"))
        self.assertEqual(r.stats["silent"], 1)
        # the silent event's tallies are still known to the next cue
        self.assertIn("[BOT]Morgan has beaten you 2 times", r.bits_for(ev(facts={"killer": "[BOT]Morgan"})))

    def test_silent_wins_even_with_the_reactor_off_and_any_urgency(self):
        r, _ = reactor(reactorEnabled=False)
        self.assertFalse(r.gate(ev(speak="silent", urgency="critical")).prompt)

    def test_maybe_prompts_and_always_ignores_kind_cooldown_and_status_rule(self):
        r, clock = reactor(kindCooldownSec=60)
        self.assertTrue(r.gate(ev("died")).prompt)
        r.note_prompted(ev("died"))
        clock.t += 10
        self.assertEqual(r.gate(ev("died")).reason, "kind_cooldown")
        self.assertTrue(r.gate(ev("died", speak="always")).prompt)
        self.assertTrue(r.gate(ev("spawn", speak="always", facts={"health": 100})).prompt)

    def test_kind_cooldown_expires_and_is_per_kind(self):
        r, clock = reactor(kindCooldownSec=60)
        r.note_prompted(ev("died"))
        clock.t += 30
        self.assertFalse(r.gate(ev("died")).prompt)
        self.assertTrue(r.gate(ev("objective")).prompt)          # another kind is not cooled down
        clock.t += 31
        self.assertTrue(r.gate(ev("died")).prompt)

    def test_kind_cooldown_bypassed_by_high_urgency_or_a_trigger(self):
        r, clock = reactor(kindCooldownSec=60)
        r.note_prompted(ev("died"))
        clock.t += 5
        self.assertFalse(r.gate(ev("died", urgency="medium")).prompt)
        self.assertTrue(r.gate(ev("died", urgency="high")).prompt)
        self.assertTrue(r.gate(ev("died", urgency="critical")).prompt)
        self.assertTrue(r.gate(ev("died", facts={"cause": "x", "trigger": "repeat_cause"})).prompt)

    def test_kind_cooldown_never_exceeds_the_producers_own_cadence(self):
        r, clock = reactor(kindCooldownSec=600)
        beat = ev("idle_beat", facts={"event": "idle_beat"}, cadence_sec=90)
        r.note_prompted(beat)
        clock.t += 89
        self.assertEqual(r.gate(beat).reason, "kind_cooldown")
        clock.t += 1                                                     # 90 s later: the producer's own pacing
        self.assertTrue(r.gate(beat).prompt)
        self.assertFalse(r.gate(ev("idle_beat", facts={"event": "idle_beat"})).prompt)   # no key: 600 s applies
        r.note_prompted(beat)
        self.assertTrue(r.gate(dict(beat, cadence_sec=0)).prompt)        # 0 opts out of the kind cooldown
        self.assertEqual([producer_cadence({"cadence_sec": v}) for v in (90, 0, -1, True, "90", float("nan"))],
                         [90.0, 0.0, None, None, None, None])

    def test_default_kind_cooldown_does_not_throttle_a_90s_cadence(self):
        r, clock = reactor()
        beat = ev("idle_beat", facts={"event": "idle_beat"})
        for _ in range(4):
            self.assertTrue(r.gate(beat).prompt)
            r.note_prompted(beat)
            clock.t += 90

    def test_kind_cooldown_zero_disables_it(self):
        r, _ = reactor(kindCooldownSec=0)
        r.note_prompted(ev("died"))
        self.assertTrue(r.gate(ev("died")).prompt)

    def test_status_only_events_without_a_trigger_never_prompt(self):
        r, _ = reactor()
        for facts in ({"health": 100, "alive": True}, {"event": "respawned", "status": "confirmed",
                                                      "state": {"health": 100, "class": "Medic"}},
                      {"loadout": "rifle", "ammo": 30}):
            gate = r.gate(ev("respawned", facts=facts))
            self.assertEqual((gate.prompt, gate.reason), (False, "status_only"), facts)
        self.assertTrue(r.gate(ev("respawned", facts={"health": 3, "trigger": "clutch_survival"})).prompt)
        # content beyond status, or no facts at all (a quiet beat), still prompts
        self.assertTrue(r.gate(ev("goal", facts={"objective": "Escort the tank", "state": {"health": 9}})).prompt)
        self.assertTrue(r.gate(ev("quiet", facts={"event": "quiet"})).prompt)

    def test_speech_lane_comes_from_reply_mode(self):
        r, _ = reactor()
        self.assertFalse(r.gate(speech_event(source="g", speaker="Announcer", text="The gold!", reply="never")).prompt)
        self.assertTrue(r.gate(speech_event(source="g", speaker="Announcer", text="The gold!", reply="maybe")).prompt)

    def test_reactor_never_names_a_game_or_its_event_kinds(self):
        src = Path(nr.__file__).read_text(encoding="utf-8").lower()
        for word in ("etlegacy", "class_changed", "enemy territory", "wolfenstein", "omni", "axis", "allies",
                     "panzer", "artillery", "quiet_beat", "death_correction"):
            self.assertNotIn(word, src, word)


class UrgencyTests(unittest.TestCase):
    def test_cooldown_skip_levels_and_critical_is_high_plus_rank(self):
        self.assertEqual([skips_cooldown(ev(urgency=u)) for u in ("low", "medium", "high", "critical")],
                         [False, True, True, True])
        self.assertFalse(skips_cooldown({"kind": "legacy"}))             # absent urgency = low = today's cooldown
        self.assertFalse(hasattr(nr, "preempts"))                       # live interruption is not supported yet
        self.assertGreater(queue_rank(ev(urgency="critical")), queue_rank(ev(urgency="high", priority=9)))

    def test_queue_replacement_is_urgency_first_then_priority(self):
        low6 = ev(priority=6)
        self.assertTrue(should_replace(low6, ev(priority=1, urgency="high")))
        self.assertFalse(should_replace(low6, ev(priority=1)))
        self.assertTrue(should_replace(low6, ev(priority=6)))            # tie: the newer event
        self.assertFalse(should_replace(ev(priority=1, urgency="critical"), ev(priority=9, urgency="high")))
        self.assertTrue(should_replace(None, ev()))
        # legacy events (no urgency) keep exactly the old priority rule
        self.assertEqual(should_replace({"priority": 3}, {"priority": 2}), False)
        self.assertEqual(should_replace({"priority": 3}, {"priority": 3}), True)
        self.assertEqual(queue_rank({"priority": "junk"}), (0, 1))


class DeckTests(unittest.TestCase):
    def test_deck_has_20_to_30_short_angles_not_lines(self):
        self.assertTrue(20 <= len(ANGLES) <= 30)
        self.assertEqual(len({a.id for a in ANGLES}), len(ANGLES))
        for a in ANGLES:
            self.assertLessEqual(len(a.text.split()), 12, a.text)
            self.assertTrue(a.moods <= {"angry", "smug", "sad", "neutral"}, a.id)

    def test_no_repeat_until_exhausted_and_never_twice_in_a_row_across_reshuffles(self):
        r, _ = reactor()
        n = len(ANGLES)
        draws = [r.draw_angle(CALM) for _ in range(n * 6)]
        for cycle in range(6):
            chunk = draws[cycle * n:(cycle + 1) * n]
            self.assertEqual(len({a.id for a in chunk}), n, f"cycle {cycle} repeated an angle")
        for a, b in zip(draws, draws[1:]):
            self.assertIsNot(a, b)

    def test_reshuffle_never_repeats_the_last_angle_even_when_rng_favours_it(self):
        class Last(random.Random):
            def random(self) -> float:
                return 0.999999                      # always the last remaining candidate
        r = NarratorReactor(rng=Last(), clock=Clock())
        n = len(ANGLES)
        draws = [r.draw_angle(CALM) for _ in range(n * 3)]
        for a, b in zip(draws, draws[1:]):
            self.assertIsNot(a, b)

    def test_reshuffle_excludes_the_angle_that_ended_the_previous_deck(self):
        class Scripted(random.Random):
            def __init__(self, values):
                super().__init__(0)
                self.values = list(values)

            def random(self) -> float:
                return self.values.pop(0)
        a, b = ANGLES[0], ANGLES[1]
        # draw a, then b (deck empty); the fresh deck would pick b again (0.99) if b were not excluded
        r = NarratorReactor(rng=Scripted([0.0, 0.0, 0.99]), clock=Clock(), angles=(a, b))
        self.assertEqual([r.draw_angle(CALM) for _ in range(3)], [a, b, a])

    def test_mood_weighting_favours_matching_angles(self):
        def share(mood: dict[str, Any], bucket: str) -> float:
            hits = total = 0
            for seed in range(300):
                r = NarratorReactor(rng=random.Random(seed), clock=Clock())
                first = r.draw_angle(mood)
                hits += bucket in first.moods
                total += 1
            return hits / total
        base = {b: sum(b in a.moods for a in ANGLES) / len(ANGLES) for b in ("angry", "smug", "sad")}
        for mood, bucket in ((ANGRY, "angry"), (SMUG, "smug"), (SAD, "sad")):
            self.assertGreater(share(mood, bucket), base[bucket] + 0.15, bucket)
        angry_first = {NarratorReactor(rng=random.Random(s), clock=Clock()).draw_angle(ANGRY).id for s in range(200)}
        self.assertTrue({"petty_grudge", "vow_revenge", "blame_map"} & angry_first)

    def test_mood_bucket_from_valence_arousal_and_label(self):
        self.assertEqual([mood_bucket(m) for m in (ANGRY, SMUG, SAD, CALM, None)],
                         ["angry", "smug", "sad", "neutral", "neutral"])
        self.assertEqual(mood_bucket({"label": "tilted"}), "angry")


class CueTests(unittest.TestCase):
    def test_cue_has_angle_no_status_rule_and_banned_list(self):
        r, _ = reactor()
        cue = r.cue(ev(), mood=ANGRY)
        self.assertIsNotNone(cue.angle)
        self.assertIn(f"Angle idea, take it or leave it: {cue.angle.text}.", cue.text)
        self.assertIn("Don't report raw status", cue.text)
        self.assertIn('"bold move"', cue.text)
        self.assertIn('"okay, okay"', cue.text)
        self.assertIn("not a script", cue.text)

    def test_trigger_facts_are_stated_plainly(self):
        r, _ = reactor()
        facts = {"killer": "[BOT]Morgan", "victim": "Hikari", "cause": "a flamethrower", "trigger": "nemesis",
                 "bits": {"killed_by": {"[BOT]Morgan": 3}}}
        text = r.cue(ev(facts=facts)).text
        self.assertIn("What happened: you were taken out by [BOT]Morgan with a flamethrower; 3rd time - notable "
                      "because: nemesis (The same opponent has beaten her repeatedly)", text)
        self.assertEqual(r.trigger_summary({"killer": "Hikari", "victim": "[BOT]Ann"}), "you took out [BOT]Ann")
        self.assertEqual(r.trigger_summary({"trigger": ["kill_streak", "custom_thing"]}),
                         "notable because: kill streak (Several eliminations without dying), custom thing")
        self.assertEqual(r.trigger_summary({"objective": "x"}), "")

    def test_bits_in_cue_relevant_first_capped_and_reset(self):
        r, clock = reactor()
        bits = {"killed_by": {"[BOT]Morgan": 3, "[BOT]Ann": 2}, "deaths_by_cause": {"artillery": 2},
                "death_streak": 4, "nemesis": "[BOT]Morgan"}
        r.gate(ev(facts={"killer": "[BOT]Ann", "bits": bits}))
        got = r.bits_for(ev(facts={"cause": "artillery"}))
        self.assertEqual(got[0], "2nd death by artillery")
        self.assertLessEqual(len(got), 3)
        cue = r.cue(ev(facts={"killer": "[BOT]Morgan", "cause": "a rifle"})).text
        self.assertIn("Running bits you could call back to", cue)
        self.assertIn("[BOT]Morgan has beaten you 3 times", cue)
        # a SUGGESTED angle is never recorded as something she said: delivered lines add no callback bits
        before = r.bits_for(ev(facts={"killer": "[BOT]Morgan"}))
        for _ in range(len(ANGLES)):
            r.cue(ev(facts={"killer": "[BOT]Morgan", "victim": "Hikari"}), mood=ANGRY)
            r.record_spoken(ev(facts={"killer": "[BOT]Morgan", "victim": "Hikari"}), "Morgan, you absolute menace.")
        clock.t += 125
        self.assertEqual(r.bits_for(ev(facts={"killer": "[BOT]Morgan"})), before)
        # a new map / round: reset_bits forgets all of it
        r.gate(ev("map_start", speak="silent", facts={"reset_bits": True}))
        self.assertEqual(r.bits_for(ev(facts={"killer": "[BOT]Morgan"})), [])
        self.assertNotIn("Running bits", r.cue(ev(facts={"killer": "[BOT]Morgan"})).text)

    def test_earlier_triggers_become_callbacks_but_not_the_current_one(self):
        r, clock = reactor()
        r.gate(ev(facts={"killer": "[BOT]Ann", "trigger": "teamkilled"}))
        clock.t += 61
        now_event = ev(facts={"killer": "[BOT]Zed", "trigger": "nemesis"})
        r.gate(now_event)
        got = r.bits_for(now_event)
        self.assertIn("earlier: teamkilled ([BOT]Ann) a minute ago", got)
        self.assertFalse(any("nemesis" in b for b in got))

    def test_speech_cue_says_react_never_quote(self):
        r, _ = reactor()
        e = speech_event(source="g", speaker="Announcer", text="The Axis have stolen the gold!")
        cue = r.cue(e).text
        self.assertIn('Announcer said: "The Axis have stolen the gold!". React to it in your own words; never '
                      "repeat or quote it.", cue)
        self.assertFalse(r.check_line("The Axis have stolen the gold!", r.speech_refs(e)).ok)
        self.assertFalse(r.check_line("Wow, the Axis have stolen the gold, chat!", r.speech_refs(e)).ok)
        self.assertTrue(r.check_line("Somebody tell those thieves I want a cut.", r.speech_refs(e)).ok)

    def test_reactor_off_adds_nothing_and_draws_nothing(self):
        r, _ = reactor(reactorEnabled=False)
        self.assertEqual(r.cue(ev(facts={"killer": "X", "trigger": "nemesis"})).text, "")
        self.assertEqual(r.status()["lastAngle"], None)


class LineCheckTests(unittest.TestCase):
    def test_banned_phrases_match_words_not_punctuation(self):
        r, _ = reactor()
        for line in ("Okay okay, that was rough.", "Well. BOLD move, chat!", "Don’t panic, chat, I've got this",
                     "[laughs] I'm alive!"):
            v = r.check_line(line)
            self.assertEqual((v.ok, v.reason), (False, "banned"), line)
        self.assertTrue(r.check_line("That move was bolder than my credit score.").ok)
        self.assertTrue(r.check_line("I'm aliveish.").ok)                 # word boundaries, not substrings

    def test_similarity_rejects_near_repeats_of_recent_lines(self):
        r, _ = reactor()
        r.record_spoken(ev(), "Morgan just deleted me with a flamethrower again, rude.")
        v = r.check_line("Morgan just deleted me with a flamethrower again, so rude!")
        self.assertEqual((v.ok, v.reason), (False, "repeat"))
        self.assertIn("flamethrower", v.match)
        self.assertTrue(r.check_line("New plan: I live in the spawn now. Rent free.").ok)
        self.assertGreater(similarity("a b c d e", "a b c d e"), 0.99)
        self.assertEqual(similarity("", "x"), 0.0)

    def test_threshold_is_configurable_and_window_is_twenty_lines(self):
        r, _ = reactor(repeatSimilarity=0.95)
        r.record_spoken(ev(), "Morgan just deleted me with a flamethrower again, rude.")
        self.assertTrue(r.check_line("Morgan just deleted me with a flamethrower again, so rude!").ok)
        r2, _ = reactor()
        r2.record_spoken(ev(), "the very first line about cheese wheels rolling downhill")
        for i in range(20):
            r2.record_spoken(ev(), f"filler line number {i} with words {i * 7} and more {i * 13}")
        self.assertTrue(r2.check_line("the very first line about cheese wheels rolling downhill").ok)

    def test_one_regeneration_with_nudge_then_drop(self):
        r, _ = reactor()
        calls: list[list[dict[str, str]]] = []

        def scripted(*results: Attempt):
            queue = list(results)

            async def attempt(msgs):
                calls.append(msgs)
                return queue.pop(0)
            return attempt

        base = [{"role": "system", "content": "cue"}]
        banned = LineVerdict(False, "banned", "bold move")
        got = asyncio.run(r.speak_checked(scripted(Attempt(rejected=banned), Attempt("A fresh line.")), base))
        self.assertEqual(got, "A fresh line.")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], base)
        self.assertIn('"bold move"', calls[1][-1]["content"])
        self.assertIn("say something different", calls[1][-1]["content"])
        calls.clear()
        repeat = LineVerdict(False, "repeat", "morgan got me again")
        got = asyncio.run(r.speak_checked(scripted(Attempt(rejected=repeat), Attempt(rejected=repeat),
                                                   Attempt("never asked")), base))
        self.assertEqual(got, "")
        self.assertEqual(len(calls), 2)                                     # exactly ONE regeneration
        self.assertIn('You just said something like "morgan got me again"', calls[1][-1]["content"])
        self.assertEqual((r.stats["regenerated"], r.stats["dropped"]), (2, 1))
        calls.clear()
        self.assertEqual(asyncio.run(r.speak_checked(scripted(Attempt("fine")), base)), "fine")
        self.assertEqual(len(calls), 1)

    def test_reactor_off_never_rejects_or_regenerates(self):
        r, _ = reactor(reactorEnabled=False)
        self.assertTrue(r.check_line("Okay okay, bold move").ok)
        calls: list[Any] = []

        async def attempt(msgs):
            calls.append(msgs)
            return Attempt("x", LineVerdict(False, "banned", "x"))
        self.assertEqual(asyncio.run(r.speak_checked(attempt, [])), "x")
        self.assertEqual(len(calls), 1)


class SettingsTests(unittest.TestCase):
    def test_default_section_and_seeded_banned_list(self):
        cfg = default_config()["narrator"]
        self.assertEqual(cfg, DEFAULT_NARRATOR_CFG)
        self.assertIsNot(cfg["bannedPhrases"], DEFAULT_NARRATOR_CFG["bannedPhrases"])
        for phrase in ("okay, okay", "bold move", "don't panic, chat", "chat, don't panic", "i'm alive"):
            self.assertIn(phrase, cfg["bannedPhrases"])
        self.assertIs(cfg["reactorEnabled"], True)

    def test_sanitizer_bounds_types_and_lists(self):
        self.assertEqual(sanitize_narrator_patch(None), {})
        self.assertEqual(sanitize_narrator_patch({"reactorEnabled": "yes", "repeatSimilarity": True,
                                                  "kindCooldownSec": "abc", "bannedPhrases": "bold move"}), {})
        out = sanitize_narrator_patch({"reactorEnabled": False, "repeatSimilarity": 7, "kindCooldownSec": -4,
                                       "bannedPhrases": ["  Bold   move ", "bold move", "BOLD, move!", "?!", "...",
                                                         5, "", "x" * 200]})
        self.assertEqual(out, {"reactorEnabled": False, "repeatSimilarity": 0.95, "kindCooldownSec": 0,
                               "bannedPhrases": ["Bold move", "x" * 80]})
        self.assertEqual(sanitize_narrator_patch({"repeatSimilarity": float("nan"), "kindCooldownSec": 1e9}),
                         {"kindCooldownSec": 600})
        many = sanitize_narrator_patch({"bannedPhrases": [f"phrase {i}" for i in range(100)]})
        self.assertEqual(len(many["bannedPhrases"]), 40)
        self.assertEqual(sanitize_narrator_patch({"bannedPhrases": []}), {"bannedPhrases": []})

    def test_saved_bad_narrator_settings_are_sanitized_on_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text(json.dumps({"narrator": {"reactorEnabled": "no", "kindCooldownSec": 99999,
                                                     "bannedPhrases": ["ok", 3], "evil": 1}}), encoding="utf-8")
            data = ConfigStore(path).data["narrator"]
            self.assertIs(data["reactorEnabled"], True)
            self.assertEqual(data["kindCooldownSec"], 600)
            self.assertEqual(data["bannedPhrases"], ["ok"])
            self.assertNotIn("evil", data)


# ============================================================================================ part 2: server lane

def legacy_event(kind: str, marker: str, **kw: Any) -> dict[str, Any]:
    """An event in the shape the narrator gets today (no speak / urgency unless given)."""
    facts = kw.pop("facts", {"event": kind, "status": "confirmed", "detail": marker})
    return {"kind": kind, "status": "confirmed", "priority": kw.pop("priority", 2), "facts": facts,
            "public_context": "", "expires_at": time.monotonic() + 60.0, "min_interval_sec": 30,
            "audience_check": lambda: True, "state_check": lambda: True, "time_sensitive": False, **kw}


async def wait_for(cond: Any, timeout: float = 4.0) -> bool:
    end = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < end:
        if cond():
            return True
        await asyncio.sleep(0.02)
    return bool(cond())


class ServerLaneTests(unittest.IsolatedAsyncioTestCase):
    """The real commentary queue with a scripted model: (marker in the cue) -> successive replies."""

    narrator_cfg: dict[str, Any] = {}

    async def asyncSetUp(self) -> None:
        self.replies: dict[str, list[str]] = {}
        self.prompts: list[list[dict[str, str]]] = []
        self.spoken: list[str] = []
        self.slow = asyncio.Event()
        self.playing = asyncio.Event()
        self.interrupts = 0
        self.speaking = False
        self.host_state = "idle"

        async def local_complete(messages: list[dict[str, str]], lane: str) -> str:
            self.prompts.append(messages)
            cue = messages[-1]["content"] if messages[-1]["content"].startswith("Auto Yapper") else \
                next(m["content"] for m in reversed(messages) if m["content"].startswith("Auto Yapper"))
            for marker, queue in self.replies.items():
                if marker in cue:
                    if marker.startswith("SLOW"):
                        await self.slow.wait()
                    return queue.pop(0) if len(queue) > 1 else queue[0]
            return "Unscripted line about nothing in particular."

        async def speak_text(text: str, **_kw: Any) -> dict[str, Any]:
            self.spoken.append(text)
            if "LONG" in text:                        # like the real one: playback starts, the call returns
                self.runtime._active_speech = {"text": text, "source": "commentary"}
                self.speaking = True
                self.playing.set()
            return {"audioUrl": None}

        def handle_interrupt(barge: bool = True) -> dict[str, Any]:
            self.interrupts += 1
            self.speaking = False
            self.runtime._active_speech = None
            turn = self.runtime._chat_turn
            if turn is not None and turn.active:
                turn.barge()
            return {"interrupted": True, "spoken": ""}

        data = {"ai": {"twitchChatEnabled": False, "twitchOutputReview": False, "segmentedPlayback": False},
                "narrator": {**default_config()["narrator"], **self.narrator_cfg},
                "studio": {"mode": "stream"}}                    # live: the narrator speaks
        self.runtime = SimpleNamespace(
            config=SimpleNamespace(data=data), hooks=server.HookRegistry(), plugins=SimpleNamespace(plugins={}),
            start_loop=lambda _: None, stop_loop=lambda: None, _shutdown_task=None, _fish_ended_on_shutdown=True,
            _chat_turn=None, _interaction_state="idle", _active_speech=None, _segment_player=None,
            ai=SimpleNamespace(gateway=SimpleNamespace(configured=True), notes=None, local_complete=local_complete,
                               _messages=lambda _q: [{"role": "system", "content": "PERSONA"}],
                               vocal_cues_active=False, cfg={"ttsEnabled": False}, public_voice_inline=False),
            onair=None, receipts=server.Receipts(),
            decisions=SimpleNamespace(resolve_decider=lambda: "heuristic", get_mood_state=lambda: dict(ANGRY),
                                      status=lambda: {}),
            apply_ai_config=lambda _vals: None,
            speak_text=speak_text, handle_interrupt=handle_interrupt, broadcast_json=AsyncMock(),
            memory=SimpleNamespace(close=AsyncMock(), last_recall=[]), attach_viewer=lambda *a, **k: None,
            detach_viewer=lambda _: None, ws_clients=set(), onair_block=lambda *a, **k: "",
            onair_record=AsyncMock(return_value=True),
            lipsync=SimpleNamespace(is_speaking=lambda: self.speaking, playback_generation=lambda: 0),
            rig=SimpleNamespace(get_interaction_state=lambda: self.host_state,
                                trigger_temp_action=lambda *a, **k: None),
        )
        cfg = self.runtime.config
        cfg.patch = lambda sec, vals: cfg.data.setdefault(sec, {}).update(vals)
        cfg.save_async = AsyncMock()

        class Intake:
            def __init__(self, on_message: Any, **_k: Any) -> None:
                self.set_channel = AsyncMock()
                self.close = AsyncMock()

            def status(self) -> dict[str, Any]:
                return {"state": "idle"}
        self._tmp = tempfile.TemporaryDirectory()               # uploads/ is git-ignored
        uploads = Path(self._tmp.name) / "uploads"
        uploads.mkdir()
        with patch.object(server, "TwitchChat", side_effect=Intake), patch.object(server, "UPLOADS_DIR", uploads):
            self.app = server.build_app(self.runtime)
        self.client = TestClient(TestServer(self.app, host="127.0.0.1"))
        await self.client.start_server()
        self.enqueue = self.runtime.enqueue_commentary
        self.narrator: NarratorReactor = self.runtime.narrator

    async def asyncTearDown(self) -> None:
        self.slow.set()
        clear = getattr(self.runtime, "clear_commentary", None)
        if clear:
            clear()
        await self.client.close()
        self._tmp.cleanup()

    def cue_of(self, i: int = -1) -> str:
        return next(m["content"] for m in reversed(self.prompts[i]) if m["content"].startswith("Auto Yapper"))

    async def speak_one(self, kind: str, marker: str, line: str, **kw: Any) -> None:
        self.replies[marker] = [line]
        n = len(self.spoken)
        self.assertTrue(self.enqueue(legacy_event(kind, marker, **kw)))
        self.assertTrue(await wait_for(lambda: len(self.spoken) > n), f"{marker} never spoken: {self.spoken}")


class ServerLaneReactorOnTests(ServerLaneTests):
    async def test_silent_event_records_but_never_prompts(self):
        self.assertFalse(self.enqueue(legacy_event("swap", "S1", speak="silent")))
        await asyncio.sleep(0.3)
        self.assertEqual(self.prompts, [])
        status = await (await self.client.get("/api/narrator/status")).json()
        self.assertEqual(status["narrator"]["stats"]["silent"], 1)
        self.assertEqual(status["narrator"]["recentEvents"][-1]["gate"], "silent")

    async def test_cue_carries_angle_trigger_bits_and_no_status_rule(self):
        facts = {"killer": "[BOT]Morgan", "victim": "Hikari", "cause": "a flamethrower", "trigger": "nemesis",
                 "bits": {"killed_by": {"[BOT]Morgan": 3}}, "detail": "T1"}
        await self.speak_one("died", "T1", "Morgan owes me rent now.", facts=facts)
        cue = self.cue_of()
        self.assertIn("What happened: you were taken out by [BOT]Morgan with a flamethrower; 3rd time", cue)
        self.assertIn("Running bits you could call back to", cue)
        self.assertIn("Angle idea, take it or leave it:", cue)
        self.assertIn("Don't report raw status", cue)
        self.assertTrue(self.prompts[-1][-1]["content"].startswith("Auto Yapper"))   # the cue is still last

    async def test_status_only_event_does_not_prompt(self):
        ok = self.enqueue(legacy_event("respawned", "R1", facts={"event": "respawned", "state": {"health": 100}}))
        self.assertFalse(ok)
        await asyncio.sleep(0.3)
        self.assertEqual(self.prompts, [])

    async def test_banned_line_is_regenerated_once_then_spoken(self):
        self.replies["B1"] = ["Okay, okay, bold move by me.", "I meant to land in the lava. Art."]
        self.assertTrue(self.enqueue(legacy_event("died", "B1")))
        self.assertTrue(await wait_for(lambda: self.spoken))
        self.assertEqual(self.spoken, ["I meant to land in the lava. Art."])
        self.assertEqual(len(self.prompts), 2)
        self.assertIn("worn out", self.prompts[1][-1]["content"])

    async def test_two_bad_lines_are_dropped_silently(self):
        self.replies["B2"] = ["Bold move, chat.", "Okay okay, I'm alive."]
        self.assertTrue(self.enqueue(legacy_event("died", "B2")))
        self.assertTrue(await wait_for(lambda: len(self.prompts) >= 2))
        await asyncio.sleep(0.3)
        self.assertEqual((self.spoken, len(self.prompts)), ([], 2))

    async def test_repeat_of_a_recent_line_is_regenerated(self):
        await self.speak_one("died", "P1", "That crate had a personal vendetta against me specifically.")
        self.replies["P2"] = ["That crate had a personal vendetta against me specifically, chat.",
                              "Filing a complaint with the crate union."]
        self.assertTrue(self.enqueue(legacy_event("objective", "P2", urgency="medium")))
        self.assertTrue(await wait_for(lambda: len(self.spoken) == 2))
        self.assertEqual(self.spoken[-1], "Filing a complaint with the crate union.")
        self.assertIn("You just said something like", self.prompts[-1][-1]["content"])

    async def test_speech_event_is_never_echoed(self):
        text = "Axis team have stolen the gold"
        e = speech_event(source="g", speaker="Announcer", text=text)
        e.update(expires_at=time.monotonic() + 60, audience_check=lambda: True)
        self.replies["Announcer"] = ["Axis team have stolen the gold!", "Thieves. I respect the hustle."]
        self.assertTrue(self.enqueue(e))
        self.assertTrue(await wait_for(lambda: self.spoken))
        self.assertEqual(self.spoken, ["Thieves. I respect the hustle."])
        self.assertIn("never repeat or quote it", self.cue_of(0))

    async def test_kind_cooldown_through_the_lane(self):
        await self.speak_one("died", "K1", "First fall of the evening.")
        self.assertFalse(self.enqueue(legacy_event("died", "K2", urgency="medium")))    # same kind, cooled down
        await self.speak_one("died", "K3", "Gravity is undefeated.", urgency="high")    # high bypasses
        await self.speak_one("died", "K4", "Every crate is a trap now.", urgency="medium",
                             facts={"detail": "K4", "trigger": "repeat_cause", "cause": "crate"})  # trigger bypasses

    async def test_low_waits_for_cooldown_medium_skips_it(self):
        await self.speak_one("goal", "C1", "The bridge is mine now.")
        self.replies["C2"] = ["Late low line."]
        self.assertTrue(self.enqueue(legacy_event("other", "C2")))
        await asyncio.sleep(0.6)
        self.assertNotIn("Late low line.", self.spoken)                      # still inside the 30 s cooldown
        await self.speak_one("third", "C3", "Medium cuts the line.", urgency="medium")
        self.assertNotIn("Late low line.", self.spoken)                      # medium took the slot (rank first)

    async def test_queue_slot_urgency_first_then_priority(self):
        viewer = server.ChatTurn()
        self.runtime._chat_turn = viewer                                     # a viewer reply holds the voice
        self.replies.update({"Q1": ["priority six"], "Q2": ["low one"], "Q3": ["high one"], "Q4": ["low after"]})
        self.assertTrue(self.enqueue(legacy_event("a", "Q1", priority=6)))
        self.assertFalse(self.enqueue(legacy_event("b", "Q2", priority=1)))  # lower legacy priority: refused
        self.assertTrue(self.enqueue(legacy_event("c", "Q3", priority=1, urgency="high")))
        self.assertFalse(self.enqueue(legacy_event("d", "Q4", priority=9)))  # low never displaces high
        await asyncio.sleep(0.3)
        self.assertEqual(self.prompts, [])
        viewer.finish()
        self.runtime._chat_turn = None
        self.assertTrue(await wait_for(lambda: self.spoken))
        self.assertEqual(self.spoken, ["high one"])

    async def test_critical_never_cancels_her_own_preparation_and_goes_next(self):
        self.replies["SLOW1"] = ["the slow line"]
        self.assertTrue(self.enqueue(legacy_event("a", "SLOW1")))
        self.assertTrue(await wait_for(lambda: len(self.prompts) == 1))
        self.replies["CRIT1"] = ["Critical news next."]
        self.assertTrue(self.enqueue(legacy_event("b", "CRIT1", urgency="critical")))
        await asyncio.sleep(0.3)
        self.assertEqual((self.spoken, self.interrupts), ([], 0))
        self.slow.set()                                                  # the line in preparation finishes ...
        self.assertTrue(await wait_for(lambda: self.spoken == ["the slow line", "Critical news next."]))
        self.assertEqual(self.interrupts, 0)                             # ... then critical goes, cooldown skipped

    async def test_critical_never_interrupts_her_playing_narration(self):
        self.replies["L1"] = ["A LONG rambling line about bridges."]
        self.assertTrue(self.enqueue(legacy_event("a", "L1")))
        self.assertTrue(await asyncio.wait_for(self.playing.wait(), 4.0))
        self.replies["CRIT2"] = ["After you finish."]
        self.assertTrue(self.enqueue(legacy_event("b", "CRIT2", urgency="critical")))
        await asyncio.sleep(0.4)
        self.assertEqual((self.interrupts, self.spoken), (0, ["A LONG rambling line about bridges."]))
        self.speaking = False                                            # her line ends on its own
        self.runtime._active_speech = None
        self.assertTrue(await wait_for(lambda: self.spoken[-1:] == ["After you finish."]))
        self.assertEqual(self.interrupts, 0)

    async def test_critical_never_interrupts_the_host(self):
        self.host_state = "listening"                                    # host mic / duplex in use
        self.replies["CRIT5"] = ["Host first."]
        self.assertTrue(self.enqueue(legacy_event("b", "CRIT5", urgency="critical")))
        await asyncio.sleep(0.4)
        self.assertEqual((self.interrupts, self.spoken, self.prompts), (0, [], []))
        self.host_state = "idle"
        self.assertTrue(await wait_for(lambda: self.spoken == ["Host first."]))

    async def test_critical_failing_its_state_check_never_displaces_the_queued_event(self):
        viewer = server.ChatTurn()
        self.runtime._chat_turn = viewer
        self.replies.update({"G1": ["the good one"], "BAD1": ["never said"]})
        self.assertTrue(self.enqueue(legacy_event("a", "G1", priority=3)))
        for bad in (legacy_event("b", "BAD1", urgency="critical", state_check=lambda: False),
                    legacy_event("c", "BAD1", urgency="critical", audience_check=lambda: False),
                    legacy_event("d", "BAD1", urgency="critical", expires_at=time.monotonic() - 1)):
            self.assertFalse(self.enqueue(bad))
        viewer.finish()
        self.runtime._chat_turn = None
        self.assertTrue(await wait_for(lambda: self.spoken == ["the good one"]))

    async def test_bits_changes_do_not_make_a_covered_event_new(self):
        facts = {"event": "died", "cause": "a crate", "detail": "SIG1", "bits": {"deaths": 1}}
        await self.speak_one("died", "SIG1", "Crate one, me zero.", facts=facts)
        again = dict(facts, bits={"deaths": 2}, reset_bits=True)
        self.assertFalse(self.enqueue(legacy_event("died", "SIG1", urgency="high", facts=again)))
        await asyncio.sleep(0.3)
        self.assertEqual(len(self.prompts), 1)

    async def test_critical_never_cuts_a_viewer_reply(self):
        viewer = server.ChatTurn()
        self.runtime._chat_turn = viewer
        self.replies["CRIT3"] = ["Waited my turn."]
        self.assertTrue(self.enqueue(legacy_event("b", "CRIT3", urgency="critical")))
        await asyncio.sleep(0.4)
        self.assertFalse(viewer.barged)
        self.assertEqual((self.interrupts, self.spoken), (0, []))
        viewer.finish()
        self.runtime._chat_turn = None
        # the viewer reply's turn released the voice while her voice is still audible and the last registered
        # speech is an old commentary WAV (the reviewer's repro): still never cut off
        self.runtime._active_speech = {"text": "old narration", "source": "commentary"}
        self.speaking = True
        self.replies["CRIT4"] = ["Still waiting."]
        self.assertTrue(self.enqueue(legacy_event("c", "CRIT4", urgency="critical")))
        await asyncio.sleep(0.4)
        self.assertEqual((self.interrupts, self.spoken), (0, []))
        self.speaking = False
        self.runtime._active_speech = None
        self.assertTrue(await wait_for(lambda: self.spoken == ["Still waiting."]))

    async def test_death_correction_sets_urgency_and_skips_cooldown(self):
        src = Path(server.__file__).read_text(encoding="utf-8")
        emits = re.findall(r'enqueue_commentary\(\{[^}]*"death_correction"[^}]*\}', src)
        self.assertEqual(len(emits), 2)
        for block in emits:
            self.assertIn('"urgency": "high"', block)
        self.assertNotIn('kind") == "death_correction"\n                       else max(30.0', src)
        await self.speak_one("goal", "D1", "Some line.")
        n = len(self.spoken)
        self.assertTrue(self.enqueue({"kind": "death_correction", "priority": 8, "urgency": "high",
                                      "expires_at": time.monotonic() + 14.0}))
        self.assertTrue(await wait_for(lambda: len(self.spoken) > n, 2.0))
        self.assertEqual(self.spoken[-1], server._DEATH_CORRECTION)

    async def test_config_route_sanitizes_and_updates_the_live_reactor(self):
        resp = await self.client.post("/api/config", json={"narrator": {"kindCooldownSec": 5000,
                                                                        "bannedPhrases": [" spicy  take "],
                                                                        "junk": 1}, "save": False})
        self.assertEqual(resp.status, 200)
        self.assertEqual(self.runtime.config.data["narrator"]["kindCooldownSec"], 600)
        self.assertNotIn("junk", self.runtime.config.data["narrator"])
        self.assertEqual(self.narrator.cfg["bannedPhrases"], ["spicy take"])
        self.assertFalse(self.narrator.check_line("What a spicy take.").ok)
        await self.client.post("/api/config", json={"narrator": {"reactorEnabled": False}, "save": False})
        self.assertFalse(self.narrator.enabled)


class ServerLaneReactorOffTests(ServerLaneTests):
    narrator_cfg = {"reactorEnabled": False}

    async def test_parity_cue_is_todays_and_no_reactor_rules_apply(self):
        self.replies["O1"] = ["Okay, okay, bold move."]
        self.assertTrue(self.enqueue(legacy_event("respawned", "O1", facts={"event": "respawned", "detail": "O1",
                                                                             "state": {"health": 100}})))
        self.assertTrue(await wait_for(lambda: self.spoken))
        self.assertEqual(self.spoken, ["Okay, okay, bold move."])              # no ban, no regeneration
        self.assertEqual(len(self.prompts), 1)
        cue = self.prompts[0][-1]["content"]
        self.assertTrue(cue.startswith("Auto Yapper, game event"))
        self.assertTrue(cue.endswith("Never invent events, completions, kills, or private details."), cue[-120:])
        self.assertNotIn("Narrator notes", json.dumps(self.prompts[0]))
        # no per-kind cooldown either: the same kind may come again (once the ordinary cooldown allows)
        self.assertTrue(self.enqueue(legacy_event("respawned", "O2")))

    async def test_parity_legacy_queue_and_timing(self):
        viewer = server.ChatTurn()
        self.runtime._chat_turn = viewer
        self.assertTrue(self.enqueue(legacy_event("a", "Q1", priority=3)))
        self.assertFalse(self.enqueue(legacy_event("b", "Q2", priority=2)))
        self.assertTrue(self.enqueue(legacy_event("c", "Q3", priority=3)))
        viewer.finish()
        self.runtime._chat_turn = None
        self.replies["Q3"] = ["third"]
        self.assertTrue(await wait_for(lambda: self.spoken == ["third"]))
        self.replies["Q4"] = ["too soon"]
        self.assertTrue(self.enqueue(legacy_event("d", "Q4")))
        await asyncio.sleep(0.5)
        self.assertEqual(self.spoken, ["third"])                              # today's 30 s minimum still holds


if __name__ == "__main__":
    unittest.main(verbosity=2)
