import { btn, el, group, row, selectRow, switchEl, textIn, toggle } from '../ui.js';

const LANES = [['chat', 'Chat'], ['twitch', 'Twitch'], ['commentary', 'Game commentary']];
const ROUTES = { local: 'Basalt', hosted: 'Hosted gateway', hosted_fallback: 'Hosted fallback', blocked: 'Blocked' };
const HEALTH = {
  ready: 'Ready', loading: 'Loading', unloaded: 'Model unloaded', asleep: 'Asleep',
  reachable: 'Reachable · readiness unavailable', unreachable: 'Unreachable', invalid_endpoint: 'Invalid loopback URL',
};
const STATUS_URL = '/api/state?view=spoken-brain';

const fmt = (value, digits = 1) => Number.isFinite(value) ? value.toLocaleString(undefined, { maximumFractionDigits: digits }) : '';
const stat = (value, unit, digits) => Number.isFinite(value) ? `${fmt(value, digits)} ${unit}` : '';
const joined = (...parts) => parts.filter(Boolean).join(' · ');

function engineStatus(data) {
  if (!data) return [];
  const last = data.lastRequest || {};
  let slots = '';
  if (Number.isFinite(data.slotCount)) {
    slots = Number.isFinite(data.activeSlots)
      ? `${fmt(data.activeSlots)}/${fmt(data.slotCount)} slots active` : stat(data.slotCount, 'slots');
  }
  const cache = Number.isFinite(last.cachedTokens) && last.promptTokens > 0
    ? `${fmt(last.cachedTokens)} of ${fmt(last.promptTokens)} prompt tokens reused (${fmt(last.cachedTokens / last.promptTokens * 100)}%)` : '';
  return [
    joined(data.loadedModel && `Loaded model ${data.loadedModel}`,
      !data.loadedModel && data.model && `Model ${data.model}`,
      stat(data.contextTokens, 'context tokens', 0), data.engineVersion),
    joined(slots, stat(data.queued, 'queued'), stat(data.requests, 'requests'),
      stat(data.parkedConversations, 'parked conversations')),
    joined(stat(data.liveDecodeTps, 'tok/s decoding'), stat(data.livePrefillTps, 'tok/s prefill'),
      stat(last.decodeTps, 'tok/s last decode'), stat(Number.isFinite(last.ttftSec) ? last.ttftSec * 1000 : null,
        'ms last first token', 0), cache),
  ].filter(Boolean);
}

function attemptSummary(attempt, currentModel, currentSession) {
  if (!attempt) return 'No Basalt attempt yet';
  const state = attempt.ok ? 'Replied' : attempt.stage === 'cancelled' ? 'Interrupted' : attempt.reason || 'Failed';
  const tokens = joined(stat(attempt.promptTokens, 'prompt tokens'), stat(attempt.cachedTokens, 'cached tokens'),
    stat(attempt.completionTokens, 'output tokens'));
  return joined(state, attempt.model !== currentModel && attempt.model, attempt.session !== currentSession && attempt.session,
    stat(attempt.slotWaitMs, 'ms slot wait'), stat(attempt.firstTextMs, 'ms first text'),
    stat(attempt.ms, 'ms total'), tokens, stat(attempt.serverTimings?.predicted_per_second, 'tok/s decode'));
}

export function renderSpokenBrain(store) {
  const ai = store.config.ai;
  const local = ai.spokenTextRoute === 'local';
  const patch = (values) => store.patch('ai', values);
  const choice = selectRow({
    label: 'Brain', desc: 'Spoken replies for chat, Twitch, and game commentary.',
    items: [['hosted', 'Hosted gateway'], ['local', 'Basalt (local Qwen4)']],
    value: local ? 'local' : 'hosted',
    onChange: (value) => { patch({ spokenTextRoute: value }); store.rerenderPanel(); },
  });
  if (!local) {
    return group('Spoken reply model', [choice, ...LANES.map(([, title]) => row({ title, desc: ROUTES.hosted }))]);
  }

  const health = el('div', { class: 's-title', 'aria-live': 'polite', text: 'Checking Basalt…' });
  const details = el('div', { class: 's-desc' });
  const models = el('datalist', { id: 'basalt-models' });
  const laneRows = el('div');
  let snapshot = null;
  let revision = 0;
  let timer;

  function paintLanes() {
    const config = store.config.ai;
    const selected = config.localTextLanes ?? LANES.map(([lane]) => lane);
    laneRows.replaceChildren(...LANES.map(([lane, title]) => {
      const enabled = selected.includes(lane);
      const status = snapshot?.laneStatus?.[lane];
      const route = enabled ? ROUTES[status?.route] || ROUTES.local : ROUTES.hosted;
      const session = status?.session || `${config.localSessionPrefix || 'hikari'}-${lane}`;
      const reason = status?.reason && !['not_selected', 'lane_off'].includes(status.reason) ? status.reason : '';
      const attempt = snapshot?.last?.[lane];
      return row({
        title, desc: joined(route, `Basalt session ${session}`, reason,
          attemptSummary(attempt, config.localTextModel, session)),
        control: switchEl({
          label: `Use Basalt for ${title}`, checked: enabled,
          onChange: (on) => {
            const lanes = new Set(store.config.ai.localTextLanes ?? LANES.map(([id]) => id));
            if (on) lanes.add(lane);
            else lanes.delete(lane);
            update({ localTextLanes: [...lanes] });
          },
        }),
      });
    }));
  }

  async function refresh() {
    clearTimeout(timer);
    if (!health.isConnected) return;
    const started = ++revision;
    health.textContent = 'Checking Basalt…';
    try {
      const response = await fetch(STATUS_URL, { cache: 'no-store' });
      if (!response.ok) throw new Error('Spoken brain status unavailable');
      const status = (await response.json()).brain?.textRoute;
      if (revision !== started) return;
      if (!status) throw new Error('Spoken brain status unavailable');
      const baseUrl = store.config.ai.localTextBaseUrl?.replace(/\/+$/, '');
      snapshot = status.selected === 'local' && (!baseUrl || status.baseUrl === baseUrl) ? status : null;
      const data = snapshot?.basalt;
      health.textContent = data ? joined(HEALTH[data.state] || 'Status unavailable',
        Number.isFinite(data.loadPercent) && `${fmt(data.loadPercent, 0)}% loaded`, data.authRequired && 'Basalt requires an API key') :
        'Settings are syncing. Refresh to check this endpoint.';
      details.replaceChildren(...engineStatus(data).map((text) => el('div', { text })));
      models.replaceChildren(...(data?.models || []).map(({ id, loaded }) =>
        el('option', { value: id, label: loaded ? 'Loaded' : undefined })));
    } catch {
      if (revision !== started) return;
      snapshot = null;
      health.textContent = 'Basalt status unavailable';
      details.replaceChildren();
      models.replaceChildren();
    }
    paintLanes();
  }

  function update(values) {
    patch(values);
    revision += 1;
    snapshot = null;
    paintLanes();
    clearTimeout(timer);
    // The patch travels over the settings socket before the separate status request.
    timer = setTimeout(refresh, 400);
  }

  paintLanes();
  // Use the same one-shot scheduling after the Brain selector sends a settings patch.
  timer = setTimeout(refresh, 400);
  return group('Spoken reply model', [
    choice,
    row({ title: 'Basalt engine', stack: true, control: [health, details] }),
    row({ title: 'Local endpoint', desc: 'Loopback OpenAI-compatible base URL', stack: true,
      control: textIn({ value: ai.localTextBaseUrl, 'aria-label': 'Local text endpoint',
        onchange: (e) => {
          details.replaceChildren();
          models.replaceChildren();
          health.textContent = 'Checking new endpoint…';
          update({ localTextBaseUrl: e.target.value.trim() });
        } }),
    }),
    row({ title: 'Local model', desc: 'Choose a discovered model or enter its ID.', stack: true,
      control: [textIn({ value: ai.localTextModel, 'aria-label': 'Local text model', list: models.id,
        onchange: (e) => update({ localTextModel: e.target.value.trim() }) }), models],
    }),
    selectRow({ label: 'Thinking off value', desc: 'Use the value supported by this Basalt build.',
      items: [['off', 'off'], ['none', 'none']], value: ai.localThinkingOff || 'off',
      onChange: (value) => update({ localThinkingOff: value }),
    }),
    toggle({ label: 'Hosted fallback', desc: 'Use the hosted gateway if Basalt fails before any reply.',
      checked: ai.localTextFallback ?? true, onChange: (value) => update({ localTextFallback: value }),
    }),
    laneRows,
  ], { right: btn('Refresh Basalt status', refresh) });
}
