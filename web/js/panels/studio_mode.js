// Studio mode (config `studio.mode`): who hears her. The server applies it (POST /api/config); the indicator and
// the badge show the mode the server confirmed in its reply, not just the button that was pressed.
import { el, group, row, segmented } from '../ui.js';
import { jsonFetch } from './voice_design.js';

const MODES = [['personal', 'Personal'], ['stream', 'Stream'], ['auto', 'Auto']];
const LABELS = Object.fromEntries(MODES);

export function studioModeOf(config) {
  const mode = config?.studio?.mode;
  return typeof mode === 'string' && Object.hasOwn(LABELS, mode) ? mode : 'auto';
}

/** What the mode means, one sentence per effect (the server's VoiceAdmission rules for each mode). */
export function describeStudioMode(mode) {
  return [
    `${LABELS[mode]} mode is on.`,
    mode === 'stream'
      ? 'Her replies to you go out on stream, without private memories. Calls stay private.'
      : 'Her replies to you stay private.',
    mode !== 'personal' ? 'Twitch replies and the narrator follow their own settings.'
      : 'Twitch replies and the narrator stay silent.',
  ].join(' ');
}

export function renderStudioMode(store) {
  let mode = studioModeOf(store.config);
  let busy = false;
  const control = el('div', { class: 'studio-mode-picker' });
  const badge = el('span', { class: 'vis-badge' });
  const indicator = el('div', { class: 's-desc studio-mode-now', role: 'status', 'aria-live': 'polite' });

  function draw(text) {
    control.replaceChildren(segmented(MODES, { active: mode, onPick: pick, label: 'Studio mode' }));
    badge.textContent = LABELS[mode];
    badge.className = `vis-badge${mode === 'stream' ? ' on' : ''}`;
    indicator.textContent = text;
  }

  async function pick(next) {
    if (busy || next === mode || !Object.hasOwn(LABELS, next)) return;
    busy = true;
    indicator.textContent = `Switching to ${LABELS[next]}...`;
    try {
      const result = await jsonFetch('/api/config', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ studio: { mode: next } }),
      });
      mode = studioModeOf(result.config);
      store.config.studio = { ...(store.config.studio || {}), ...(result.config?.studio || {}), mode };
      draw(describeStudioMode(mode));
    } catch (err) {
      const why = String(err?.message || 'unknown error').replace(/[.\s]+$/, '');
      draw(`Could not switch to ${LABELS[next]}: ${why}. ${describeStudioMode(mode)}`);
    } finally {
      busy = false;
    }
  }

  draw(describeStudioMode(mode));
  return group('Studio mode', [
    row({ title: 'Mode', desc: 'Personal: just you and her. Stream: live on Twitch (typed and mic chat; calls stay private). Auto: as before.', control }),
    el('div', { class: 's-row note' }, [indicator]),
  ], { desc: 'Who hears her: you alone, or the stream', right: badge });
}
