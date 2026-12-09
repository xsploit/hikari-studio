/** Hikari Studio — the pure state machines behind app.js's voice / vision guards.
 *
 *  No DOM, no timers, no network: app.js owns those and asks these objects what is allowed. That keeps the rules
 *  in one place and lets them run under Node (tests/js/guards.test.mjs, driven by tests/test_tier1_fixes.py).
 *
 *    PttLedger        who owns the microphone / a pending transcript (push-to-talk vs. Fish Live Call)
 *    VoiceInterruption   sustained mic activity to start and finish a correction
 *    RecorderBudget   2-minute + byte budget of the MediaRecorder (batch) push-to-talk path
 *    PcmClock         the streamed-voice timeline: what to do with a block, what to report in audio_sync
 *    SnapshotGate     may a (slow) HTTP state snapshot still be applied?
 *    CaptureGate      may the stream of a (slow) display picker still be adopted?
 *    planVisionChange / mayFlushVision     Eye Watch reactions to a settings change
 */

export const PTT_MAX_MS = 120000;                    // two minutes of push-to-talk
export const PTT_MAX_PCM_BYTES = 16000 * 2 * 120;    // ... as 16 kHz s16le mono (fish_asr_stream.MAX_SESSION_BYTES)
export const PTT_MAX_RECORDER_BYTES = 12 * 1024 * 1024;   // MediaRecorder path (webm/opus); /api/stt accepts 25 MiB

/** Push-to-talk turns, from the moment their mic tracks exist until their transcript was dispatched.
 *  A turn stays in the ledger - and stays cancellable - through loading, recording AND transcription. */
export class PttLedger {
  constructor() {
    this.epoch = 0;
    this.turns = new Set();
  }

  /** Register a capture as soon as it holds the microphone. `release(turn)` must stop its tracks / sockets /
   *  uploads; cancelAll() calls it. */
  open(release) {
    const turn = { epoch: this.epoch, state: 'starting', release, serverOwns: false, settled: false };
    this.turns.add(turn);
    return turn;
  }

  /** Still the current owner's turn: not cancelled, not yet dispatched. */
  live(turn) {
    return Boolean(turn) && this.turns.has(turn) && turn.epoch === this.epoch && !turn.settled;
  }

  /** Something else takes the microphone (a Fish Live Call): every turn is dropped - one that is still starting,
   *  one that is recording, and one that was already released and is only waiting for its transcript. */
  cancelAll() {
    this.epoch += 1;
    const dropped = [...this.turns];
    this.turns.clear();
    for (const turn of dropped) {
      turn.settled = true;
      turn.state = 'cancelled';
      try { turn.release?.(turn); } catch { /* best effort */ }
    }
    return dropped;
  }

  /** The turn ended without a transcript to dispatch (error shown, nothing heard). */
  drop(turn) {
    if (!turn) return;
    turn.settled = true;
    this.turns.delete(turn);
  }

  /** The turn's transcript arrived: true exactly once, and only if nothing cancelled the turn meanwhile.
   *  Both the realtime `final` and a batch /api/stt answer go through this before the text is sent anywhere. */
  settle(turn) {
    if (!this.live(turn)) return false;
    turn.settled = true;
    turn.state = 'done';
    this.turns.delete(turn);
    return true;
  }

  /** The server said it is running the batch fallback itself: from here on the page must never upload the same
   *  audio (no blind retry timer, no upload when the socket closes). */
  serverFallback(turn) {
    if (turn) turn.serverOwns = true;
  }

  /** May the page upload this turn's audio to /api/stt itself? */
  mayUpload(turn) {
    return this.live(turn) && !turn.serverOwns;
  }
}

/** Deadline + byte budget of one MediaRecorder recording. */
export class RecorderBudget {
  constructor(maxBytes = PTT_MAX_RECORDER_BYTES, maxMs = PTT_MAX_MS) {
    this.maxBytes = maxBytes;
    this.maxMs = maxMs;
    this.bytes = 0;
    this.startedAt = null;
  }

  start(now) {
    this.startedAt = now;
    this.bytes = 0;
  }

  /** Account one recorded chunk; true = the recording must stop now. */
  add(bytes, now) {
    this.bytes += Math.max(0, Number(bytes) || 0);
    return this.exceeded(now);
  }

  exceeded(now) {
    return this.bytes >= this.maxBytes || (this.startedAt !== null && now - this.startedAt >= this.maxMs);
  }

  /** Milliseconds until the deadline (for the page's stop timer). */
  remainingMs(now) {
    return this.startedAt === null ? this.maxMs : Math.max(0, this.maxMs - (now - this.startedAt));
  }
}

/** Gate an echo-cancelled 16 kHz mic stream with separate start and hold thresholds. */
export class VoiceInterruption {
  constructor() {
    this.voicedMs = 0;
    this.recordedMs = 0;
    this.quietMs = 0;
    this.started = false;
  }

  feed(pcm) {
    if (!pcm.length) return null;
    const ms = pcm.length / 16;
    let energy = 0;
    for (const sample of pcm) energy += sample * sample;
    const rms = Math.sqrt(energy / pcm.length) / 32768;
    if (!this.started) {
      this.voicedMs = rms >= 0.028 ? this.voicedMs + ms : Math.max(0, this.voicedMs - 2 * ms);
      if (this.voicedMs < 150) return null;
      this.started = true;
      return 'start';
    }
    this.recordedMs += ms;
    this.quietMs = rms >= 0.016 ? 0 : this.quietMs + ms;
    return this.quietMs >= 750 || this.recordedMs >= 25000 ? 'stop' : null;
  }
}

/** Timeline of one streamed reply on the WebAudio clock. Track time 0 = begin(); the server's lip-sync track runs
 *  on the same timeline in real time. */
export class PcmClock {
  constructor() {
    this.trackStart = 0;
    this.wallStart = 0;
    this.nextTime = 0;
    this.stalled = false;      // blocks are being dropped because the context is not running
    this.anchored = false;     // at least one block is scheduled on a clock that is valid right now
  }

  begin(ctxNow, wallNowMs, lead = 0) {
    this.trackStart = ctxNow;
    this.wallStart = wallNowMs;
    this.nextTime = ctxNow + lead;
    this.stalled = false;
    this.anchored = false;
  }

  /** A block arrived.
   *  Context not running: { drop: true, flush } - the block is dropped, and with `flush` (first block of the stall)
   *  everything still scheduled must be stopped too: the context clock stands still, so it would all burst out
   *  together later, far behind the lip-sync.
   *  Otherwise { drop: false, at }: start the block at `at`. The first block after a stall re-anchors the track to
   *  WALL time - the server's track kept running while the context clock did not - and plays immediately. */
  schedule(running, ctxNow, wallNowMs, duration, gap = 0) {
    if (!running) {
      const flush = !this.stalled;
      this.stalled = true;
      this.anchored = false;
      return { drop: true, flush };
    }
    if (this.stalled) {
      this.trackStart = ctxNow - (wallNowMs - this.wallStart) / 1000;
      this.nextTime = ctxNow;
      this.stalled = false;
    }
    let at = this.nextTime + gap;
    if (at < ctxNow) at = ctxNow;                // underrun: play now (the server's track does the same)
    this.nextTime = at + duration;
    this.anchored = true;
    return { drop: false, at };
  }

  /** Track time (seconds) to report in audio_sync, or null when there is no valid position to report: the
   *  context is suspended (its clock is frozen - reporting it would pin the server's lip-sync to one spot), blocks
   *  are being dropped, or nothing has been scheduled since the last stall. */
  syncTime(running, ctxNow, latency = 0) {
    if (!running || this.stalled || !this.anchored) return null;
    const heard = ctxNow - latency;
    return heard >= this.trackStart ? heard - this.trackStart : null;
  }
}

/** Guards an HTTP snapshot against everything that arrived while it was in flight. */
export class SnapshotGate {
  constructor() {
    this.rev = 0;
  }

  /** A newer piece of state was applied (config_sync, model_changed, a full `state` message, another snapshot). */
  bump() {
    this.rev += 1;
  }

  /** Call when the request is sent; keep the ticket. */
  begin(socket) {
    return { rev: this.rev, socket };
  }

  /** May the answer still be applied? Only on the socket that asked, and only if nothing newer arrived. */
  accepts(ticket, currentSocket) {
    return Boolean(ticket) && ticket.socket === currentSocket && ticket.rev === this.rev;
  }
}

/** Guards the browser display picker (getDisplayMedia). The picker is asynchronous and can stay open for a long
 *  time; Stop, a source change or switching Screen Vision off may happen while it is open. Whoever opens it takes a
 *  ticket first; everything that lets go of the display capture calls invalidate(). A stream that arrives for a
 *  superseded ticket is never adopted - every one of its tracks is stopped at once, so no capture keeps running
 *  with nothing in the page holding (or showing) it. */
export class CaptureGate {
  constructor() {
    this.gen = 0;
  }

  /** The display capture was released (Stop / source change / vision off / a newer picker): pending pickers lose. */
  invalidate() {
    this.gen += 1;
  }

  /** Call right before getDisplayMedia(); keep the ticket. */
  begin() {
    return this.gen;
  }

  current(ticket) {
    return ticket === this.gen;
  }

  /** The picker resolved. true: this is still the capture that was asked for - keep the stream.
   *  false: superseded - all of the stream's tracks have been stopped here, drop it. */
  adopt(ticket, stream) {
    if (this.current(ticket)) return true;
    try { for (const track of stream?.getTracks?.() || []) track.stop(); } catch { /* best effort */ }
    return false;
  }
}

const visionSource = (cfg) => (cfg && cfg.source) || 'desktop';
const visionOn = (cfg) => !(cfg && cfg.enabled === false);
const visionInterval = (cfg) => Number((cfg && cfg.intervalSec) || 10);     // (a missing interval is the default)

/** What Eye Watch must do when the vision settings changed (from the eye popover OR the Settings panel).
 *  -> { stop, closeBrowser, openBrowser, restart, clearQueued, reschedule } */
export function planVisionChange(prev, next, watching) {
  const from = visionSource(prev);
  const to = visionSource(next);
  const moved = from !== to;
  const off = !visionOn(next);
  const plan = { stop: false, closeBrowser: false, openBrowser: false, restart: false, clearQueued: false, reschedule: false };
  if (off) {
    // Switched off: stop watching, let go of the display capture, and never deliver what was still queued.
    plan.stop = watching;
    plan.closeBrowser = true;
    plan.clearQueued = true;
    return plan;
  }
  if (moved) {
    plan.clearQueued = true;                      // an observation of the old source is not the new source's view
    plan.closeBrowser = from === 'browser';       // (to !== 'browser' here: display tracks must not keep running)
    plan.openBrowser = watching && to === 'browser';
    plan.restart = watching;                      // new watch session (new epoch) on the new source
    return plan;
  }
  // Same source, still on: only a changed interval re-arms the timer (an unrelated config_sync must not keep
  // pushing the next tick out).
  plan.reschedule = watching && visionInterval(prev) !== visionInterval(next);
  return plan;
}

/** May a queued screen observation still be sent into the Fish call? Rechecked at flush time. */
export function mayFlushVision(pending, state) {
  return Boolean(pending && pending.text) && Boolean(state.watching) && state.enabled !== false
    && pending.gen === state.gen && pending.source === state.source;
}
