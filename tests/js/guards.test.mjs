/** Round-2 regression tests for web/js/guards.js - the pure state machines behind app.js's voice / vision guards.
 *
 *    node tests/js/guards.test.mjs          (also run by tests/test_tier1_fixes.py, one check per line below)
 *
 *  No DOM, no network, no timers. guards.js is loaded from a temp copy with an .mjs name, so it is imported as an
 *  ES module by every Node version (the repo has no package.json "type": "module").
 *  Check names start with the Round-2 finding they cover:
 *    R2-04  push-to-talk turns are registered early and stay cancellable until their transcript is dispatched
 *    R2-05  the server's `fallback` ack disarms the page's own upload; the MediaRecorder path has a 2 min / byte cap
 *    R2-08  no audio_sync while the AudioContext is suspended; stale scheduled audio is flushed, playback re-anchored
 *    R2-11  an Eye Watch observation of another watch session (generation) is never flushed
 *    R2-12  ONE plan for every vision-settings change; queued Fish context rechecked at flush time
 *    R2-21  an /api/state snapshot is applied only on the socket that asked and only if nothing newer arrived
 */
import { copyFileSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const tmp = mkdtempSync(join(tmpdir(), 'hikari-guards-'));
const copy = join(tmp, 'guards.mjs');
copyFileSync(join(here, '..', '..', 'web', 'js', 'guards.js'), copy);
const g = await import(pathToFileURL(copy).href);
rmSync(tmp, { recursive: true, force: true });

const {
  PTT_MAX_MS, PTT_MAX_PCM_BYTES, PTT_MAX_RECORDER_BYTES, PcmClock, PttLedger, RecorderBudget, SnapshotGate,
  VoiceInterruption, mayFlushVision, planVisionChange,
} = g;

let passed = 0;
let total = 0;
function check(name, cond, detail = '') {
  total += 1;
  if (cond) passed += 1;
  console.log(`[${cond ? 'PASS' : 'FAIL'}] ${name}${cond || detail === '' ? '' : `  (${JSON.stringify(detail)})`}`);
}
const near = (a, b, eps = 1e-9) => Math.abs(a - b) <= eps;

{
  const gate = new VoiceInterruption();
  const frame = (level) => new Int16Array(320).fill(level);
  const repeat = (level, count) => Array.from({ length: count }, () => gate.feed(frame(level)));
  repeat(300, 100);
  const tap = [...repeat(2000, 3), ...repeat(0, 7)];
  check('voice interruptions ignore silence, background hiss and a short mic spike', tap.every((result) => result === null) && !gate.started);
  const speech = repeat(2000, 8);
  check('voice interruptions start after sustained mic activity and start only once',
    speech.slice(0, -1).every((result) => result === null) && speech.at(-1) === 'start' && gate.feed(frame(2000)) === null);
  const pause = repeat(0, 30);
  gate.feed(frame(1000));
  const end = repeat(0, 38);
  check('voice interruptions allow a short pause and commit after sustained silence',
    pause.every((result) => result === null) && end.slice(0, -1).every((result) => result === null) && end.at(-1) === 'stop');
  const longSpeech = repeat(2000, 1250);
  check('voice corrections also have a 25-second recording cap', longSpeech.at(-1) === 'stop');
}

/* ───────── R2-04: PttLedger ───────── */
{
  const ptt = new PttLedger();
  const released = [];
  const starting = ptt.open((t) => released.push(['starting', t.state]));
  check('R2-04. a capture is in the ledger (and cancellable) from the moment it holds the mic: state "starting"',
    ptt.live(starting) && starting.state === 'starting' && ptt.turns.size === 1, starting.state);
  const recording = ptt.open(() => released.push(['recording']));
  recording.state = 'recording';
  const transcribing = ptt.open(() => released.push(['transcribing']));
  transcribing.state = 'transcribing';                    // mic already released, waiting for its transcript
  const epoch = ptt.epoch;
  const dropped = ptt.cancelAll();                        // a Fish Live Call takes the microphone
  check('R2-04. cancelAll releases EVERY turn: still starting, recording, and waiting for its transcript',
    dropped.length === 3 && released.length === 3 && ptt.turns.size === 0
    && released[0][0] === 'starting' && released[0][1] === 'cancelled', released);
  check('R2-04. ... and starts a new epoch (a start that was awaiting the mic prompt sees it was superseded)',
    ptt.epoch === epoch + 1);
  check('R2-04. a transcript that arrives for a cancelled turn is never dispatched (settle is false)',
    !ptt.live(transcribing) && ptt.settle(transcribing) === false && ptt.settle(starting) === false);
  const next = ptt.open(() => {});
  check('R2-04. a turn opened after the cancel belongs to the new epoch and is live',
    ptt.live(next) && next.epoch === ptt.epoch);
  check('R2-04. a transcript is dispatched exactly once (realtime `final` and a batch answer cannot both win)',
    ptt.settle(next) === true && ptt.settle(next) === false && next.state === 'done' && ptt.turns.size === 0);
  const failed = ptt.open(() => {});
  ptt.drop(failed);
  check('R2-04. a turn that ended with an error leaves the ledger (no later transcript is accepted for it)',
    !ptt.live(failed) && ptt.settle(failed) === false && ptt.turns.size === 0);
  const throwing = ptt.open(() => { throw new Error('track already stopped'); });
  const ok = ptt.open(() => released.push(['after-throw']));
  ptt.cancelAll();
  check('R2-04. a release callback that throws does not keep the other turns from being released',
    released.at(-1)[0] === 'after-throw' && !ptt.live(throwing) && !ptt.live(ok));
  check('R2-04. nothing is live for null / unknown turns', !ptt.live(null) && !ptt.live({ epoch: ptt.epoch }));
}

/* ───────── R2-05: server fallback ack + recorder budget ───────── */
{
  const ptt = new PttLedger();
  const turn = ptt.open(() => {});
  check('R2-05. before any ack the page may upload the audio itself (socket refused / dropped)', ptt.mayUpload(turn));
  ptt.serverFallback(turn);                               // {"type": "fallback"} from /ws/asr
  check('R2-05. after the server acked its own batch fallback the page never uploads the same audio',
    turn.serverOwns === true && ptt.mayUpload(turn) === false && ptt.live(turn));
  check('R2-05. ... while the server\'s `final` is still accepted for that turn', ptt.settle(turn) === true);
  const other = ptt.open(() => {});
  ptt.cancelAll();
  check('R2-05. a cancelled turn may not upload either', ptt.mayUpload(other) === false);
  ptt.serverFallback(null);
  check('R2-05. serverFallback tolerates a missing turn', true);

  check('R2-05. limits: 2 minutes, 16 kHz s16le mono = 3 840 000 bytes, 12 MiB of recorder data',
    PTT_MAX_MS === 120000 && PTT_MAX_PCM_BYTES === 3840000 && PTT_MAX_RECORDER_BYTES === 12 * 1024 * 1024,
    [PTT_MAX_MS, PTT_MAX_PCM_BYTES, PTT_MAX_RECORDER_BYTES]);
  const b = new RecorderBudget();
  check('R2-05. a recorder that has not started has its whole deadline left and is not exceeded',
    b.remainingMs(5000) === PTT_MAX_MS && b.exceeded(5000) === false);
  b.start(1000);
  check('R2-05. MediaRecorder path: the stop timer is armed for exactly the two-minute deadline',
    b.remainingMs(1000) === 120000 && b.remainingMs(61000) === 60000 && b.remainingMs(999999) === 0);
  check('R2-05. ... a chunk inside the budget does not stop the recording', b.add(64000, 2000) === false);
  check('R2-05. ... the recording must stop at the two-minute deadline', b.add(1, 121000) === true && b.exceeded(121000));
  const small = new RecorderBudget(1000, 60000);
  small.start(0);
  check('R2-05. ... and at the byte cap, whatever the clock says',
    small.add(400, 10) === false && small.add(600, 20) === true && small.bytes === 1000);
  small.start(100);
  check('R2-05. start() resets the byte count for the next recording', small.bytes === 0 && !small.exceeded(100));
  check('R2-05. a bogus chunk size counts as zero', small.add(NaN, 110) === false && small.add(-5, 110) === false
    && small.bytes === 0);
}

/* ───────── R2-08: PcmClock ───────── */
{
  const c = new PcmClock();
  c.begin(10.0, 5000, 0.06);
  check('R2-08. nothing is reported in audio_sync before a block is scheduled', c.syncTime(true, 10.01) === null);
  const a = c.schedule(true, 10.0, 5000, 0.5, 0);
  const b = c.schedule(true, 10.1, 5100, 0.5, 0);
  check('R2-08. running: blocks are scheduled back to back after the lead',
    !a.drop && near(a.at, 10.06) && !b.drop && near(b.at, 10.56), [a, b]);
  const gap = c.schedule(true, 10.2, 5200, 0.25, 0.04);
  check('R2-08. running: the phrase gap goes in front of the next phrase', near(gap.at, 11.10), gap);
  const late = c.schedule(true, 20.0, 15000, 0.25, 0);
  check('R2-08. running: an underrun plays "now" (like the server lip-sync track)', near(late.at, 20.0), late);
  check('R2-08. running: audio_sync reports track time minus the output latency',
    near(c.syncTime(true, 20.1, 0.02), 10.08), c.syncTime(true, 20.1, 0.02));
  check('R2-08. a position before the track start is not reported', c.syncTime(true, 9.0) === null);

  // The context is suspended: its clock stands still at 20.25 while wall time moves on.
  check('R2-08. SUSPENDED: no audio_sync at all (the frozen clock is never sent to the server)',
    c.syncTime(false, 20.25) === null);
  const d1 = c.schedule(false, 20.25, 16000, 0.25, 0);
  const d2 = c.schedule(false, 20.25, 16250, 0.25, 0);
  check('R2-08. SUSPENDED: the block is dropped and everything already scheduled is flushed - once',
    d1.drop === true && d1.flush === true && d2.drop === true && d2.flush === false, [d1, d2]);
  check('R2-08. SUSPENDED: still silent while blocks are being dropped', c.syncTime(false, 20.25) === null);
  check('R2-08. resumed but nothing scheduled yet: still nothing to report (no stale anchor)',
    c.syncTime(true, 20.25) === null);
  // Resumed 4 s of wall time later; the context clock only advanced to 20.30.
  const r = c.schedule(true, 20.30, 19000, 0.25, 0);
  check('R2-08. first block after the stall plays immediately (nothing bursts out from a backlog)',
    r.drop === false && near(r.at, 20.30), r);
  check('R2-08. ... and the track is re-anchored to WALL time: audio_sync continues at 14 s, not at the frozen spot',
    near(c.syncTime(true, 20.30), 14.0) && near(c.trackStart, 6.30), [c.syncTime(true, 20.30), c.trackStart]);
  const r2 = c.schedule(true, 20.35, 19050, 0.25, 0);
  check('R2-08. ... after which blocks queue back to back again', near(r2.at, 20.55), r2);
  c.begin(30.0, 40000, 0);
  check('R2-08. a new reply starts a clean timeline (not stalled, nothing anchored)',
    c.stalled === false && c.anchored === false && c.syncTime(true, 30.5) === null);
}

/* ───────── R2-21: SnapshotGate ───────── */
{
  const gate = new SnapshotGate();
  const wsA = { name: 'A' };
  const wsB = { name: 'B' };
  const t1 = gate.begin(wsA);
  check('R2-21. a snapshot is applied on the socket that asked for it when nothing newer arrived',
    gate.accepts(t1, wsA) === true);
  check('R2-21. ... not on another socket (the page reconnected again meanwhile)', gate.accepts(t1, wsB) === false);
  gate.bump();                                            // config_sync / model_changed / state arrived
  check('R2-21. ... and not after newer state arrived over the socket (a slow answer never rolls state back)',
    gate.accepts(t1, wsA) === false);
  const t2 = gate.begin(wsA);
  check('R2-21. a request sent after that state is accepted again', gate.accepts(t2, wsA) === true && t2.rev === 1);
  gate.bump();
  gate.bump();
  check('R2-21. every newer piece of state moves the revision', gate.rev === 3 && !gate.accepts(t2, wsA));
  check('R2-21. no ticket, no apply', gate.accepts(null, wsA) === false && gate.accepts(undefined, wsA) === false);
}

/* ───────── R2-12 / R2-11: Eye Watch settings plan + flush recheck ───────── */
{
  const desk = { enabled: true, source: 'desktop', intervalSec: 10 };
  const off = planVisionChange(desk, { ...desk, enabled: false }, true);
  check('R2-12. Screen Vision switched off while watching: stop, release the display capture, drop the queue',
    off.stop && off.closeBrowser && off.clearQueued && !off.restart && !off.openBrowser, off);
  const offIdle = planVisionChange(desk, { ...desk, enabled: false }, false);
  check('R2-12. ... switched off while not watching: nothing to stop, capture + queue still cleared',
    !offIdle.stop && offIdle.closeBrowser && offIdle.clearQueued, offIdle);
  const away = planVisionChange({ ...desk, source: 'browser' }, { ...desk, source: 'monitor:2' }, true);
  check('R2-12. leaving the browser picker (from Settings too): its display tracks are closed, the watch restarts',
    away.closeBrowser && away.restart && away.clearQueued && !away.openBrowser && !away.stop, away);
  const into = planVisionChange(desk, { ...desk, source: 'browser' }, true);
  check('R2-12. switching TO the browser picker while watching opens the picker and restarts the watch',
    into.openBrowser && into.restart && into.clearQueued && !into.closeBrowser, into);
  const moveIdle = planVisionChange(desk, { ...desk, source: 'window:42' }, false);
  check('R2-12. a source change while not watching restarts nothing but still drops a queued observation',
    !moveIdle.restart && !moveIdle.openBrowser && moveIdle.clearQueued, moveIdle);
  const iv = planVisionChange(desk, { ...desk, intervalSec: 30 }, true);
  check('R2-12. only a changed interval re-arms the timer', iv.reschedule && !iv.restart && !iv.clearQueued, iv);
  const same = planVisionChange(desk, { ...desk }, true);
  check('R2-12. an unrelated config_sync changes nothing (the next tick is not pushed out)',
    Object.values(same).every((v) => v === false), same);
  check('R2-12. a missing source means "desktop" on both sides (no phantom source change)',
    Object.values(planVisionChange({}, { source: 'desktop' }, true)).every((v) => v === false));

  const pending = { text: 'A private document', gen: 7, source: 'desktop' };
  const live = { watching: true, enabled: true, gen: 7, source: 'desktop' };
  check('R2-12. a queued observation is flushed into the call while the same watch is still running',
    mayFlushVision(pending, live) === true);
  check('R2-12. ... not after Stop', mayFlushVision(pending, { ...live, watching: false }) === false);
  check('R2-12. ... not after Screen Vision was switched off', mayFlushVision(pending, { ...live, enabled: false }) === false);
  check('R2-12. ... not after the source changed', mayFlushVision(pending, { ...live, source: 'browser' }) === false);
  check('R2-11. ... and not for another watch session (generation / epoch moved on)',
    mayFlushVision(pending, { ...live, gen: 8 }) === false);
  check('R2-12. nothing queued / empty text: nothing to flush',
    mayFlushVision(null, live) === false && mayFlushVision({ ...pending, text: '' }, live) === false);
}

/* ───────── R3-02: CaptureGate (a display picker that resolves after Stop) ───────── */
{
  const fakeStream = () => {
    const tracks = [{ stopped: 0, stop() { this.stopped += 1; } }, { stopped: 0, stop() { this.stopped += 1; } }];
    return { tracks, getTracks: () => tracks };
  };
  const gate = new g.CaptureGate();
  const kept = fakeStream();
  const t1 = gate.begin();                                // taken before getDisplayMedia() opens the picker
  check('R3-02. a picker that resolves while it is still wanted: the stream is adopted, no track is stopped',
    gate.adopt(t1, kept) === true && kept.tracks.every((t) => t.stopped === 0) && gate.current(t1));
  const t2 = gate.begin();
  gate.invalidate();                                      // Stop / source change / vision off while the picker is open
  const late = fakeStream();
  check('R3-02. a picker that resolves AFTER Stop is superseded: not adopted, and EVERY track is stopped at once',
    gate.adopt(t2, late) === false && late.tracks.every((t) => t.stopped === 1) && !gate.current(t2), late.tracks);
  const t3 = gate.begin();
  const t4 = (gate.invalidate(), gate.begin());           // a second picker was opened (it released the capture first)
  const older = fakeStream();
  const newer = fakeStream();
  check('R3-02. two pickers: only the newest one may keep its stream',
    gate.adopt(t3, older) === false && older.tracks.every((t) => t.stopped === 1)
    && gate.adopt(t4, newer) === true && newer.tracks.every((t) => t.stopped === 0));
  check('R3-02. a superseded picker that delivered nothing (or a broken stream) is harmless',
    gate.adopt(t3, null) === false && gate.adopt(t3, { getTracks() { throw new Error('gone'); } }) === false);
}

console.log(`\n${passed}/${total} checks passed`);
process.exit(passed === total ? 0 : 1);
