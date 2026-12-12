/** Hikari Studio — client bootstrap: stage renderers, Codex-style Settings modal, quick emotes,
 *  head-pat/poke interaction, built-in Fish Drama 3 / Live 3 call, push-to-talk & 60 FPS WebSocket bridge. */
import { AvatarGLRenderer, ProceduralRoomRenderer } from './stage.js';
import { FishCallManager } from './fish_call.js';
import { renderStagePanel, renderPresetsSection } from './panels/stage_panel.js';
import { renderShaderPanel } from './panels/shader_panel.js';
import { renderLipSyncPanel } from './panels/lipsync_panel.js';
import { renderRigPanel, renderParamInspector } from './panels/rig_panel.js';
import { renderCustomizerPanel } from './panels/customizer_panel.js';
import { renderMotionPanel } from './panels/motion_panel.js';
import { renderAiPanel } from './panels/ai_panel.js';
import { softRerender } from './panels/voice_design.js';
import { renderPluginsPanel } from './panels/plugins_panel.js';
import { renderMemoryPanel } from './panels/memory_panel.js';
import { EMOTES, emoteGrid, firePill, loadEmotes } from './panels/emotes.js';
import { extractSearchEntries, findSearchTarget, searchSettings } from './ui.js';
import {
  CaptureGate, PTT_MAX_PCM_BYTES, PcmClock, PttLedger, RecorderBudget, SnapshotGate, VoiceInterruption,
  mayFlushVision, planVisionChange,
} from './guards.js';

const TABS = {
  general:  { title: 'General & Stage',    sub: 'Room, OBS output, atmosphere, framing and presets.',
              render: (s) => [...renderStagePanel(s), renderPresetsSection(s)] },
  look:     { title: 'Look & Props',       sub: 'Puppet library, eyes, hair, outfit, shoes, glow and proportions.',
              render: (s) => renderCustomizerPanel(s) },
  motion:   { title: 'Motion & Emotions',  sub: 'Emotes, expressions, physics, head-pats, arms, gaze and Motion Lab.',
              render: (s) => [...renderRigPanel(s), ...renderMotionPanel(s)] },
  voice:    { title: 'Voice & Brain',      sub: 'Brain & voice mode, gateway pinning, live call, speech and personality.',
              render: (s) => renderAiPanel(s) },
  memory:   { title: 'Memory & Context',   sub: 'Conversation continuity across restarts, saved memories, notes and chat history.',
              render: (s) => renderMemoryPanel(s) },
  lipsync:  { title: 'Lip-Sync',           sub: 'Microphone, mouth physics and the Viseme Studio.',
              render: (s) => renderLipSyncPanel(s) },
  advanced: { title: 'Advanced',           sub: 'Shader & lighting, plugins and the raw parameter inspector.',
              render: (s) => [...renderShaderPanel(s), ...renderPluginsPanel(s), renderParamInspector(s)] },
};

const ROOM_TITLES = {
  twilight_atelier: 'Twilight Atelier',
  midnight_loft: 'Midnight Loft',
  sakura_pavilion: 'Sakura Pavilion',
  obsidian_studio: 'Obsidian Studio',
  chroma_green: 'OBS Chroma Green',
  transparent: 'OBS Transparent',
  custom: 'Custom Room',
};

const TAB_KEY = 'hikari.settings.tab';
const loadTab = () => { try { const t = localStorage.getItem(TAB_KEY); return TABS[t] ? t : 'general'; } catch { return 'general'; } };
const saveTab = (t) => { try { localStorage.setItem(TAB_KEY, t); } catch { /* storage blocked */ } };
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

const settingsRoot = document.getElementById('settings');

const store = {
  config: null,
  shaderPresets: {},
  expressionPresets: [],
  roomAmbient: {},
  paramsMeta: [],
  plugins: [],
  hooks: {},
  motions: [],
  motionStatus: {},
  idleClip: {},
  idleGraph: {},
  backchannel: {},
  profiles: [],
  activeProfileId: '',
  fishStatus: {},
  fishCall: null,
  telemetry: { viseme: 'X', bands: [] },
  activeTab: loadTab(),
  ws: null,

  sendWs(obj) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(obj));
  },

  patch(section, values) {
    if (!this.config[section]) this.config[section] = {};
    Object.assign(this.config[section], values);
    this.sendWs({ type: 'patch', section, values });
    // Sections the WS bridge may not know yet (e.g. "memory") also go through POST /api/config, debounced.
    if (section === 'memory') {
      this._restPending = { ...(this._restPending || {}), ...values };
      clearTimeout(this._restTimer);
      this._restTimer = setTimeout(() => {
        const vals = this._restPending;
        this._restPending = null;
        fetch('/api/config', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ memory: vals, save: false }),
        }).catch(() => {});
      }, 350);
    }
    if (section === 'stage' && values.room) this.setRoomTitle(values.room);
    // Every vision change - eye popover, Settings panel, any future control - goes through ONE handler that
    // stops / restarts Eye Watch and its display capture (set in boot(): onVisionSettingsChanged).
    if (section === 'vision') this.onPatchVision?.();
    if (section === 'ai' && 'voiceInterruptions' in values) this.onVoiceInterruptionsChange?.();
  },

  setRoomTitle(room) {
    document.getElementById('hud-room-name').textContent = ROOM_TITLES[room] || room || 'Studio';
  },

  /** Subtle top-bar badge naming the puppet on stage — hidden while Hikari herself is active. */
  setPuppetBadge(id, name) {
    const badge = document.getElementById('hud-puppet');
    if (!badge) return;
    const other = Boolean(id) && id !== 'hikari';
    badge.hidden = !other;
    badge.textContent = other ? (name || id) : '';
    badge.title = other ? `Puppet on stage: ${name || id}` : '';
  },

  async refreshState() {
    const st = await (await fetch('/api/state')).json();
    this.applyState(st);
  },

  applyState(st) {
    this.config = st.config;
    this.shaderPresets = st.shaderPresets || {};
    this.expressionPresets = st.expressionPresets || [];
    this.eyeStylePresets = st.eyeStylePresets || {};
    this.roomAmbient = st.roomAmbient || {};
    this.paramsMeta = st.paramsMeta || [];
    this.plugins = st.plugins || [];
    this.hooks = st.hooks || {};
    this.motions = st.motions || [];
    this.motionStatus = st.motionStatus || {};
    this.idleClip = st.idleClip || {};
    this.idleGraph = st.idleGraph || {};
    this.backchannel = st.backchannel || {};
    this.profiles = Array.isArray(st.profiles) ? st.profiles : [];
    this.fishStatus = st.fishStatus || {};
    this.setRoomTitle(this.config.stage.room);
    this.setPuppetBadge(this.config.stage.activeModel || 'hikari', this.config.stage.activeModelName);
    // A full state (profile activation, the snapshot after a reconnect) may carry other vision settings: Eye Watch
    // reacts through the same single handler as every other vision change (a no-op when nothing changed).
    this.onPatchVision?.();
    this.onVoiceInterruptionsChange?.();
  },

  async playSample() {
    await fetch('/api/audio/sample', { method: 'POST' });
  },

  async toggleFishCall() {
    if (!this.fishCall) return;
    if (this.fishCall.connected || this.fishCall.connecting) {
      await this.fishCall.disconnect();
    } else {
      // The call owns the microphone: a push-to-talk turn that is recording (or still starting) is dropped first -
      // mic tracks stopped, /ws/asr closed - so two captures never run side by side.
      this.releasePtt?.();
      const mode = this.config?.ai?.fishAgentMode || 'drama-3';
      await this.fishCall.connect(mode, true);
    }
  },

  /** Re-render the active settings page, keeping scroll position. Skipped while the modal is closed. */
  rerenderPanel(animate = false) {
    if (settingsRoot.hidden) return;
    const p = TABS[this.activeTab] || TABS.general;
    document.getElementById('inspector-title').textContent = p.title;
    document.getElementById('inspector-sub').textContent = p.sub;
    document.querySelectorAll('.nav-item[data-tab]').forEach((b) => {
      const on = b.dataset.tab === this.activeTab;
      b.classList.toggle('active', on);
      b.setAttribute('aria-current', on ? 'page' : 'false');
    });
    const body = document.getElementById('inspector-body');
    const scroll = animate ? 0 : body.scrollTop;
    body.classList.remove('page-enter');
    body.replaceChildren(...p.render(this).filter(Boolean));
    body.scrollTop = scroll;
    if (animate) {
      void body.offsetWidth;
      body.classList.add('page-enter');
    }
  },
};

async function boot() {
  await store.refreshState();

  const roomCanvas = document.getElementById('room-canvas');
  const customImg = document.getElementById('custom-room-img');
  const avatarCanvas = document.getElementById('avatar-canvas');
  const roomRenderer = new ProceduralRoomRenderer(roomCanvas, customImg);
  const avatarRenderer = new AvatarGLRenderer(avatarCanvas);

  const app = document.getElementById('app');
  const audioEl = document.getElementById('voice-audio');
  const subBar = document.getElementById('subtitle-bar');
  const subTag = document.getElementById('subtitle-tag');
  const subTxt = document.getElementById('subtitle-text');
  const btnInterrupt = document.getElementById('btn-interrupt');
  const btnFishCall = document.getElementById('btn-fish-call');
  const btnMic = document.getElementById('btn-mic');
  const btnEmotes = document.getElementById('btn-emotes');
  const btnSettings = document.getElementById('btn-settings');
  const emotePop = document.getElementById('emote-popover');
  const connPill = document.getElementById('hud-conn');
  const connLabel = document.getElementById('hud-conn-label');
  const fxLayer = document.getElementById('stage-fx');

  let ptrX = 0, ptrY = 0;
  let draggingAvatar = false, dragLastX = 0, dragLastY = 0;
  let subTimeout = null;
  let wsOnline = false;
  let lastFishSession = '';
  let fishUserPost = Promise.resolve(); // last viewer-transcript POST (agent turns wait on it)

  function showSubtitle(tag, text, durationSec = 5.5) {
    if (!text) return;
    subTag.textContent = tag || 'hikari';
    subTxt.textContent = text;
    subBar.hidden = false;
    clearTimeout(subTimeout);
    subTimeout = setTimeout(() => { subBar.hidden = true; }, Math.max(3800, durationSec * 1000));
  }

  /* ───────── Status pill (top-right) ───────── */
  function updateStatus() {
    const fc = store.fishCall;
    let state = 'offline', label = 'Reconnecting…';
    if (fc?.connecting) { state = 'connecting'; label = 'Connecting call…'; }
    else if (fc?.connected) { state = 'call'; label = `${fc.mode === 'drama-3' ? 'Drama 3' : 'Live 3'} · ${fc.agentMode}`; }
    else if (wsOnline) { state = 'online'; label = 'Live'; }
    connPill.dataset.state = state;
    connLabel.textContent = label;
  }

  /* ───────── Built-in full-duplex Fish Drama 3 / Live 3 ───────── */
  let prevCallStructural = '';
  store.fishCall = new FishCallManager({
    onState: (st) => {
      btnFishCall.classList.toggle('connecting', Boolean(st.connecting));
      btnFishCall.classList.toggle('live', Boolean(st.connected && !st.connecting));
      if (st.connecting) {
        btnFishCall.title = 'Connecting… (click to cancel)';
      } else if (st.connected) {
        const lbl = st.mode === 'drama-3' ? 'Drama 3' : 'Live 3';
        btnFishCall.title = `End ${lbl} call (${st.agentMode})`;
        btnInterrupt.hidden = false;
        btnMic.classList.toggle('active', !st.micMuted);
      } else {
        const mode = store.config?.ai?.fishAgentMode || 'drama-3';
        btnFishCall.title = mode === 'drama-3' ? 'Connect Drama 3 voice call' : 'Connect Live 3 voice call';
        btnInterrupt.hidden = audioEl.paused;
        btnMic.classList.remove('active');
      }
      updateStatus();
      if (st.connected && st.agentMode !== 'speaking') flushPendingFishVision();
      try { syncUserAudioMeter(st); } catch { stopUserAudioMeter(); }
      const sessionId = st.connected ? store.fishCall.sessionId : '';
      if (sessionId && sessionId !== lastFishSession) {
        fetch('/api/fish/status', { cache: 'no-store' }).then(async (resp) => {
          if (!resp.ok) return;
          const status = await resp.json();
          if (lastFishSession !== sessionId) return;
          store.fishStatus = status;
          softRerender(store);
        }).catch(() => {});
      }
      lastFishSession = sessionId;
      const structural = `${Boolean(st.connected)}|${Boolean(st.connecting)}|${Boolean(st.micMuted)}|${st.mode || ''}`;
      if (structural !== prevCallStructural) {
        prevCallStructural = structural;
        softRerender(store);
      }
    },
    onMessage: async ({ role, text }) => {
      if (!text) return;
      if (role !== 'agent' && text.startsWith('[Silent screen context')) {
        suppressSilentFishUntil = Date.now() + 3500;
        return;
      }
      if (role === 'agent') {
        if (Date.now() < suppressSilentFishUntil && store.fishCall?.agentMode !== 'speaking') {
          return;
        }
        // Let the viewer's line land first so the backend pairs both sides into one saved turn (bounded wait).
        await Promise.race([fishUserPost, new Promise((r) => setTimeout(r, 1500))]);
        const r = await fetch('/api/fish/emote', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ role: 'agent', text }),
        }).then((x) => x.json()).catch(() => ({ tag: 'drama-3', clean: text }));
        showSubtitle(r.tag || 'drama-3', r.clean || text, 7.0);
      } else {
        showSubtitle('you', text, 3.5);
        // Fire-and-forget: viewer emotion/wave decisions + pending viewer turn for conversation memory.
        fishUserPost = fetch('/api/fish/emote', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ role: 'user', text }),
        }).then(() => {}, () => {});
      }
    },
    onError: (err) => showSubtitle('fish error', err, 6.0),
  });

  /* ───────── Settings modal ───────── */
  let lastFocus = null;
  let closeTimer = null;
  function openSettings(tab) {
    closeEmotes();
    if (tab && TABS[tab]) { store.activeTab = tab; saveTab(tab); }
    searchIndex = null;
    clearTimeout(closeTimer);
    lastFocus = document.activeElement;
    settingsRoot.hidden = false;
    store.rerenderPanel(true);
    requestAnimationFrame(() => {
      settingsRoot.classList.add('open');
      app.classList.add('settings-open'); // slides the stage so Hikari stays centred in the open area
    });
    btnSettings.classList.add('active');
    settingsRoot.querySelector('.modal')?.focus({ preventScroll: true });
  }
  function closeSettings() {
    if (settingsRoot.hidden) return;
    settingsRoot.classList.remove('open');
    app.classList.remove('settings-open');
    closeSearchList();
    btnSettings.classList.remove('active');
    closeTimer = setTimeout(() => { settingsRoot.hidden = true; }, 360);
    lastFocus?.focus?.({ preventScroll: true });
  }
  btnSettings.addEventListener('click', () => (settingsRoot.hidden ? openSettings() : closeSettings()));
  settingsRoot.querySelectorAll('[data-close]').forEach((n) => n.addEventListener('click', closeSettings));
  settingsRoot.querySelectorAll('.nav-item[data-tab]').forEach((b) => b.addEventListener('click', () => {
    if (store.activeTab === b.dataset.tab) return;
    store.activeTab = b.dataset.tab;
    saveTab(store.activeTab);
    store.rerenderPanel(true);
  }));
  document.getElementById('btn-save-settings').addEventListener('click', (e) => {
    store.sendWs({ type: 'save' });
    const b = e.currentTarget;
    b.textContent = 'Saved ✓';
    b.classList.add('saved');
    setTimeout(() => { b.textContent = 'Save settings'; b.classList.remove('saved'); }, 1400);
  });

  /* ───────── Settings search (all tabs, incl. collapsed sections) ───────── */
  const searchIn = document.getElementById('settings-search');
  const searchClear = document.getElementById('settings-search-clear');
  const searchList = document.getElementById('settings-search-results');
  const searchBox = searchIn.closest('.side-search');
  let searchIndex = null;
  let searchIndexAt = 0;
  let searchResults = [];
  let searchActive = -1;

  // Render every tab off-screen and index its headings, rows, hints and control labels.
  // Built lazily on first keystroke; rebuilt at most every 3 s so it tracks live settings.
  function buildSearchIndex() {
    if (searchIndex && Date.now() - searchIndexAt < 3000) return searchIndex;
    const all = [];
    for (const [key, tab] of Object.entries(TABS)) {
      try {
        const box = document.createElement('div');
        box.append(...tab.render(store).filter(Boolean));
        all.push(...extractSearchEntries(box, key, tab.title));
      } catch (err) {
        console.warn('Settings search could not index', key, err);
      }
    }
    searchIndex = all;
    searchIndexAt = Date.now();
    return all;
  }

  // Wrap typed words found in the title with <mark> (built with text nodes — no HTML injection).
  function highlightTitle(title, query) {
    const words = query.toLowerCase().split(/\s+/).filter((w) => w.length > 1);
    const lower = title.toLowerCase();
    const spans = [];
    for (const w of words) {
      let i = lower.indexOf(w);
      while (i >= 0) { spans.push([i, i + w.length]); i = lower.indexOf(w, i + w.length); }
    }
    spans.sort((a, b) => a[0] - b[0]);
    const out = [];
    let pos = 0;
    for (const [a, b] of spans) {
      if (a < pos) continue;
      if (a > pos) out.push(document.createTextNode(title.slice(pos, a)));
      const m = document.createElement('mark');
      m.textContent = title.slice(a, b);
      out.push(m);
      pos = b;
    }
    if (pos < title.length) out.push(document.createTextNode(title.slice(pos)));
    return out;
  }

  function setSearchActive(i) {
    searchActive = i;
    [...searchList.querySelectorAll('.ssr')].forEach((b, j) => {
      b.classList.toggle('active', j === i);
      b.setAttribute('aria-selected', String(j === i));
      if (j === i) {
        b.scrollIntoView({ block: 'nearest' });
        searchIn.setAttribute('aria-activedescendant', b.id);
      }
    });
  }

  function closeSearchList() {
    searchList.hidden = true;
    searchIn.setAttribute('aria-expanded', 'false');
    searchIn.removeAttribute('aria-activedescendant');
  }

  function renderSearchResults() {
    const q = searchIn.value.trim();
    searchClear.hidden = !q;
    searchBox.classList.toggle('has-value', Boolean(q));
    if (!q) { closeSearchList(); return; }
    searchResults = searchSettings(buildSearchIndex(), q, 10);
    const items = searchResults.map((r, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'ssr';
      b.id = `ssr-${i}`;
      b.setAttribute('role', 'option');
      const t = document.createElement('span');
      t.className = 'ssr-title';
      t.append(...highlightTitle(r.title, q));
      const meta = document.createElement('span');
      meta.className = 'ssr-meta';
      const where = [r.tabTitle];
      if (r.kind !== 'group' && r.group) where.push(r.group);
      if (r.parent) where.push(r.parent);
      meta.textContent = where.join(' · ');
      b.append(t, meta);
      b.addEventListener('mousedown', (e) => e.preventDefault()); // keep focus in the input
      b.addEventListener('mousemove', () => { if (searchActive !== i) setSearchActive(i); });
      b.addEventListener('click', () => jumpToSetting(r));
      return b;
    });
    if (!items.length) {
      const none = document.createElement('div');
      none.className = 'ssr-empty';
      none.textContent = `No settings match “${q}”`;
      items.push(none);
    }
    searchList.replaceChildren(...items);
    searchList.hidden = false;
    searchIn.setAttribute('aria-expanded', 'true');
    setSearchActive(searchResults.length ? 0 : -1);
  }

  function jumpToSetting(r) {
    closeSearchList();
    if (store.activeTab !== r.tab) {
      store.activeTab = r.tab;
      saveTab(r.tab);
      store.rerenderPanel(true);
    }
    const body = document.getElementById('inspector-body');
    const target = findSearchTarget(body, r);
    if (!target) return;
    // Open every collapsed disclosure around the target (and the target's own, for section hits).
    const toOpen = [];
    for (let m = target.parentElement?.closest('.s-more'); m; m = m.parentElement?.closest('.s-more')) toOpen.push(m);
    if (target.classList.contains('s-more-head')) toOpen.push(target.closest('.s-more'));
    toOpen.reverse().forEach((m) => {
      if (m && !m.classList.contains('open')) m.querySelector(':scope > .s-more-head')?.click();
    });
    const flash = target.matches('.s-group') ? (target.querySelector('.s-card') || target) : target;
    requestAnimationFrame(() => {
      target.scrollIntoView({ behavior: 'smooth', block: target.matches('.s-group') ? 'start' : 'center' });
      flash.classList.remove('search-flash');
      void flash.offsetWidth; // restart the animation
      flash.classList.add('search-flash');
      setTimeout(() => flash.classList.remove('search-flash'), 2000);
    });
  }

  function focusSearch() {
    if (settingsRoot.hidden) openSettings();
    requestAnimationFrame(() => { searchIn.focus(); searchIn.select(); });
  }

  searchIn.addEventListener('input', renderSearchResults);
  searchIn.addEventListener('focus', () => { if (searchIn.value.trim()) renderSearchResults(); });
  searchIn.addEventListener('blur', () => closeSearchList());
  searchIn.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      if (searchList.hidden) { renderSearchResults(); return; }
      e.preventDefault();
      if (!searchResults.length) return;
      const n = searchResults.length;
      setSearchActive((searchActive + (e.key === 'ArrowDown' ? 1 : -1) + n) % n);
    } else if (e.key === 'Enter') {
      e.preventDefault();
      const r = searchResults[searchActive];
      if (r && !searchList.hidden) jumpToSetting(r);
    } else if (e.key === 'Escape') {
      if (searchIn.value) {           // first Esc clears; an empty field lets Esc close Settings
        e.preventDefault();
        e.stopPropagation();
        searchIn.value = '';
        renderSearchResults();
      }
    }
  });
  searchClear.addEventListener('click', () => {
    searchIn.value = '';
    renderSearchResults();
    searchIn.focus();
  });

  /* ───────── Quick-emote popover ───────── */
  const buildEmotePopover = () =>
    document.getElementById('emote-popover-grid').replaceChildren(emoteGrid({ compact: true, showKeys: true }));
  buildEmotePopover();
  loadEmotes().then(() => {
    buildEmotePopover();
    if (store.activeTab === 'motion') store.rerenderPanel();
  });
  function openEmotes() {
    emotePop.hidden = false;
    btnEmotes.classList.add('active');
    btnEmotes.setAttribute('aria-expanded', 'true');
  }
  function closeEmotes() {
    emotePop.hidden = true;
    btnEmotes.classList.remove('active');
    btnEmotes.setAttribute('aria-expanded', 'false');
  }
  btnEmotes.addEventListener('click', (e) => { e.stopPropagation(); emotePop.hidden ? openEmotes() : closeEmotes(); });
  document.addEventListener('pointerdown', (e) => {
    if (!emotePop.hidden && !emotePop.contains(e.target) && !btnEmotes.contains(e.target)) closeEmotes();
  });
  document.getElementById('btn-quick-wave').addEventListener('click', () => {
    fetch('/api/hook/trigger', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action: 'wave' }) });
  });
  document.getElementById('btn-pop-motion').addEventListener('click', () => openSettings('motion'));

  /* ───────── Global keys ───────── */
  window.addEventListener('keydown', (e) => {
    const typing = ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName);
    if (e.key === 'Escape') {
      if (!emotePop.hidden) { closeEmotes(); return; }
      if (!settingsRoot.hidden) { closeSettings(); return; }
    }
    if ((e.ctrlKey || e.metaKey) && !e.altKey && (e.key === 'k' || e.key === 'K')) {
      e.preventDefault();
      focusSearch();
      return;
    }
    if (e.key === '/' && !typing && !settingsRoot.hidden && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.preventDefault();
      focusSearch();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key === ',') {
      e.preventDefault();
      settingsRoot.hidden ? openSettings() : closeSettings();
      return;
    }
    if (typing || e.ctrlKey || e.metaKey || e.altKey) return; // emote hotkeys work with Settings open too
    if (e.key === 'e' || e.key === 'E') { emotePop.hidden ? openEmotes() : closeEmotes(); return; }
    if (!emotePop.hidden && /^[1-9]$/.test(e.key) && EMOTES[Number(e.key) - 1]) {
      const id = EMOTES[Number(e.key) - 1].id;
      const pill = emotePop.querySelector(`[data-emote="${id}"]`);
      if (pill) firePill(pill, id);
    }
  });

  /* ───────── Room animation loop (60 FPS procedural environment & particles) ───────── */
  let previewVisible = true;
  let roomFrame = 0;

  function animRoom(now) {
    roomRenderer.render(now * 0.001, store.config.stage, ptrX, ptrY);
    roomFrame = requestAnimationFrame(animRoom);
  }

  function sendPreviewVisibility() {
    if (store.ws?.readyState === WebSocket.OPEN) {
      store.ws.send(JSON.stringify({ type: 'stage_visibility', visible: previewVisible }));
    }
  }

  function syncPreviewVisibility() {
    const visible = !document.hidden && window.__hikariDesktopVisible !== false;
    if (visible === previewVisible) return;
    previewVisible = visible;
    avatarRenderer.setPaused(!visible);
    roomRenderer.setPaused(!visible);
    if (visible) {
      roomFrame = requestAnimationFrame(animRoom);
    } else {
      cancelAnimationFrame(roomFrame);
      roomFrame = 0;
    }
    sendPreviewVisibility();
  }

  document.addEventListener('visibilitychange', syncPreviewVisibility);
  window.addEventListener('hikari-desktop-visibility', syncPreviewVisibility);
  roomFrame = requestAnimationFrame(animRoom);
  syncPreviewVisibility();

  /* ───────── Stage interaction: look-at, Shift/right-drag move, wheel scale, head-pat & poke ───────── */
  // On-screen rect of the avatar quad — mirrors AvatarGLRenderer.drawPacket's NDC placement.
  function avatarRect() {
    const cfg = store.config.stage || {};
    const W = window.innerWidth, H = window.innerHeight;
    const aspect = avatarRenderer._aspect || 0.75;
    const sy = Number(cfg.avatarScale ?? 1.0);
    const sx = (sy * aspect) / (W / H);
    const ox = (Number(cfg.avatarX ?? 0.5) * 2 - 1) - ptrX * 0.012;
    const oy = -1.0 + sy + Number(cfg.avatarY ?? 0) * 2.0;
    const left = ((ox - sx + 1) / 2) * W, right = ((ox + sx + 1) / 2) * W;
    const top = ((1 - (oy + sy)) / 2) * H, bottom = ((1 - (oy - sy)) / 2) * H;
    return { left, top, w: right - left, h: bottom - top, cx: (left + right) / 2 };
  }
  // Client → canvas-local coordinates. The stage slides right while Settings is open, so always measure
  // against the canvas's live on-screen rect (also correct mid-transition).
  function toLocal(clientX, clientY) {
    const b = avatarCanvas.getBoundingClientRect();
    return { x: clientX - b.left, y: clientY - b.top, w: b.width || window.innerWidth, h: b.height || window.innerHeight };
  }
  // nx: -1 (left) … 0 (centre) … 1 (right) across the avatar; ny: 0 (top) … 1 (bottom) of the avatar.
  function hitTest(clientX, clientY) {
    const r = avatarRect();
    const p = toLocal(clientX, clientY);
    const nx = (p.x - r.cx) / (r.w / 2);
    const ny = (p.y - r.top) / r.h;
    const headFrac = clamp(0.2 * Number(store.config.camera?.scale ?? 1.82), 0.14, 0.5);
    return {
      nx, ny,
      onBody: Math.abs(nx) < 0.62 && ny >= -0.02 && ny <= 1,
      onHead: Math.abs(nx) < 0.5 && ny >= -0.02 && ny <= headFrac,
    };
  }
  const patEnabled = () => store.config.rig?.headPatEnabled ?? true;

  function spawnFx(x, y, glyph, cls = '') {
    const n = document.createElement('span');
    n.className = `fx-pop ${cls}`.trim();
    n.textContent = glyph;
    const b = fxLayer.getBoundingClientRect(); // fx layer moves with the stage
    n.style.left = `${x - b.left}px`;
    n.style.top = `${y - b.top}px`;
    n.style.setProperty('--dx', `${(Math.random() - 0.5) * 40}px`);
    fxLayer.appendChild(n);
    setTimeout(() => n.remove(), 950);
  }

  const PAT_INTERVAL_MS = 50; // ~20 Hz
  let down = null;            // { x, y, t, moved }
  let patLast = { t: 0, x: 0, y: 0 };
  let fxLast = 0;

  avatarCanvas.addEventListener('pointermove', (e) => {
    const lp = toLocal(e.clientX, e.clientY);
    ptrX = (lp.x / lp.w) * 2 - 1;
    ptrY = (lp.y / lp.h) * 2 - 1;
    store.sendWs({ type: 'pointer', x: ptrX, y: ptrY });

    if (draggingAvatar) {
      const dx = (e.clientX - dragLastX) / window.innerWidth;
      const dy = (e.clientY - dragLastY) / window.innerHeight;
      dragLastX = e.clientX;
      dragLastY = e.clientY;
      store.patch('stage', {
        avatarX: clamp(store.config.stage.avatarX + dx, 0.1, 0.9),
        avatarY: clamp(store.config.stage.avatarY - dy, -0.25, 0.45),
      });
      return;
    }

    const hit = hitTest(e.clientX, e.clientY);
    const enabled = patEnabled();
    avatarCanvas.classList.toggle('pat-zone', enabled && hit.onHead);
    avatarCanvas.classList.toggle('poke-zone', enabled && hit.onBody && !hit.onHead);

    if (!down || !(e.buttons & 1)) return;
    if (!down.moved && Math.hypot(e.clientX - down.x, e.clientY - down.y) > 6) down.moved = true;
    if (!down.moved || !enabled || !hit.onHead) return;

    avatarCanvas.classList.add('patting');
    const now = performance.now();
    if (now - patLast.t < PAT_INTERVAL_MS) return;
    const dt = Math.max(1, now - patLast.t) / 1000;
    const r = avatarRect();
    const dist = patLast.t ? Math.hypot(e.clientX - patLast.x, e.clientY - patLast.y) : 0;
    const speed = clamp((dist / dt) / Math.max(120, r.w * 1.2), 0.35, 2.0);
    store.sendWs({ type: 'interact', kind: 'pat', x: +hit.nx.toFixed(3), y: +hit.ny.toFixed(3), speed: +speed.toFixed(2) });
    patLast = { t: now, x: e.clientX, y: e.clientY };
    if (now - fxLast > 220) { fxLast = now; spawnFx(e.clientX, e.clientY - 10, '♥'); }
  });

  avatarCanvas.addEventListener('pointerdown', (e) => {
    closeEmotes();
    if (e.shiftKey || e.button === 2) {
      draggingAvatar = true;
      avatarCanvas.classList.add('moving');
      dragLastX = e.clientX;
      dragLastY = e.clientY;
    } else if (e.button === 0) {
      down = { x: e.clientX, y: e.clientY, t: performance.now(), moved: false };
      patLast = { t: 0, x: e.clientX, y: e.clientY };
    }
  });

  window.addEventListener('pointerup', (e) => {
    if (down && !draggingAvatar && !down.moved && performance.now() - down.t < 300 && patEnabled()) {
      const hit = hitTest(e.clientX, e.clientY);
      if (hit.onBody) {
        store.sendWs({ type: 'interact', kind: 'poke', x: +hit.nx.toFixed(3), y: +hit.ny.toFixed(3) });
        spawnFx(e.clientX, e.clientY, '!', 'poke');
      }
    }
    down = null;
    draggingAvatar = false;
    avatarCanvas.classList.remove('moving', 'patting');
  });
  avatarCanvas.addEventListener('pointerleave', () => avatarCanvas.classList.remove('pat-zone', 'poke-zone'));
  avatarCanvas.addEventListener('contextmenu', (e) => e.preventDefault());
  avatarCanvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    const next = clamp(store.config.stage.avatarScale - e.deltaY * 0.0007, 0.5, 1.65);
    store.patch('stage', { avatarScale: next });
  }, { passive: false });

  /* ───────── Synchronized voice audio playback + interrupt ───────── */
  let wavStream = '';            // lip-sync track id of the WAV in <audio> (the speech event's `stream`)
  audioEl.addEventListener('timeupdate', () => {
    // Tagged with the track it reports on: the server ignores a late report about a clip it already replaced.
    if (!audioEl.paused) store.sendWs({ type: 'audio_sync', time: audioEl.currentTime, stream: wavStream });
  });
  audioEl.addEventListener('ended', () => {
    if (!store.fishCall.connected) btnInterrupt.hidden = true;
  });
  for (const event of ['playing', 'pause', 'ended']) audioEl.addEventListener(event, syncVoiceMonitor);

  /* ───────── Live raw-PCM voice: Fish HTTP `format: pcm` phrases streamed as they arrive ─────────
   * pcm_start / pcm_chunk / pcm_end (base64 s16le mono) from the server's SegmentPlayer. Blocks are scheduled
   * back to back on one WebAudio timeline that mirrors the server lip-sync track exactly (lead, phrase gap,
   * underrun = play now), and `audio_sync` keeps the mouth locked to what is heard. */
  const pcmVoice = {
    ctx: null, stream: '', clock: new PcmClock(), gap: 0, seg: null, segStarted: false,
    sources: new Set(), syncTimer: 0,
    context() {
      if (!this.ctx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!AC) return null;
        try { this.ctx = new AC({ latencyHint: 'interactive' }); } catch { return null; }
      }
      if (this.ctx.state === 'suspended') this.ctx.resume().catch(() => {});
      return this.ctx;
    },
    flush() {
      for (const src of this.sources) { try { src.onended = null; src.stop(); } catch { /* already ended */ } }
      this.sources.clear();
    },
    stop() {
      this.flush();
      this.stream = '';
      this.seg = null;
      clearInterval(this.syncTimer);
      this.syncTimer = 0;
      syncVoiceMonitor();
    },
    start(msg) {
      const ctx = this.context();
      if (!ctx) return;
      if (msg.stream !== this.stream) {            // a new reply replaces whatever was still queued
        this.stop();
        audioEl.pause();
        this.stream = msg.stream;
        this.clock.begin(ctx.currentTime, performance.now(), Number(msg.lead) || 0);
        this.syncTimer = setInterval(() => this.sync(), 200);
      }
      this.gap = Number(msg.gap) || 0;
      this.seg = { text: msg.text || '', tag: msg.tag || 'hikari', rate: Number(msg.rate) || 24000 };
      this.segStarted = false;
      btnInterrupt.hidden = false;
    },
    chunk(msg) {
      if (!this.ctx || !this.seg || msg.stream !== this.stream || typeof msg.data !== 'string') return;
      const running = this.ctx.state === 'running';
      const bin = running ? atob(msg.data) : '';
      const n = bin.length >> 1;
      if (running && !n) return;
      const gap = this.segStarted ? 0 : this.gap;
      const now = this.ctx.currentTime;
      const slot = this.clock.schedule(running, now, performance.now(), n / this.seg.rate, gap);
      if (slot.drop) {
        // Suspended (no user gesture yet / tab frozen): the context clock stands still, so every block queued now
        // would start at the same instant and burst out together later, far behind the lip-sync. The block is
        // dropped and - at the start of the stall - what was already scheduled is stopped too. audio_sync stays
        // silent meanwhile (PcmClock.syncTime), so the frozen clock is never reported to the server. Playback
        // resumes, re-anchored to real time, with the first block after the context runs again.
        if (slot.flush) this.flush();
        this.context();
        if (!this.segStarted) {
          this.segStarted = true;
          if (this.seg.text) showSubtitle(this.seg.tag, this.seg.text, Math.max(3, this.seg.text.length / 13) + 1.5);
        }
        return;
      }
      const f = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        let v = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
        if (v >= 0x8000) v -= 0x10000;
        f[i] = v / 32768;
      }
      const buf = this.ctx.createBuffer(1, n, this.seg.rate);
      buf.copyToChannel(f, 0);
      const src = this.ctx.createBufferSource();
      src.buffer = buf;
      src.connect(this.ctx.destination);
      const at = slot.at;                          // (underrun: "now", like the server's lip-sync track)
      src.start(at);
      this.sources.add(src);
      btnInterrupt.hidden = false;                 // (an underrun hid it when the queue ran dry: she is audible again)
      syncVoiceMonitor();
      src.onended = () => {
        this.sources.delete(src);
        if (!this.sources.size && !store.fishCall?.connected && this.ctx.currentTime >= this.clock.nextTime - 0.01) {
          btnInterrupt.hidden = true;
          syncVoiceMonitor();
        }
      };
      if (!this.segStarted) {
        this.segStarted = true;
        const { text, tag } = this.seg;
        const delay = Math.max(0, (at - now) * 1000);
        if (text) setTimeout(() => { if (this.stream === msg.stream) showSubtitle(tag, text, Math.max(3, text.length / 13) + 1.5); }, delay);
      }
    },
    sync() {
      if (!this.ctx || !this.stream) return;
      const t = this.ctx.currentTime;
      const running = this.ctx.state === 'running';
      if (running && !this.sources.size && t > this.clock.nextTime + 3) {   // long finished: stop reporting
        clearInterval(this.syncTimer);
        this.syncTimer = 0;
        return;
      }
      // What the viewer hears now, as track time - or null: a suspended context's clock is frozen, and reporting
      // it would make the server re-anchor the lip-sync to that same spot five times a second.
      const time = this.clock.syncTime(running, t, this.ctx.outputLatency || this.ctx.baseLatency || 0);
      // `stream` names the reply this clock belongs to (the server drops a report about one it already replaced)
      if (time !== null) store.sendWs({ type: 'audio_sync', time, stream: this.stream });
    },
  };
  // Browsers only start audio after a user gesture: unlock the PCM voice context on the first one.
  const unlockPcmVoice = () => { pcmVoice.context(); };
  window.addEventListener('pointerdown', unlockPcmVoice, { once: true, capture: true });
  window.addEventListener('keydown', unlockPcmVoice, { once: true, capture: true });

  function showSpeech(msg) {
    if (msg.text) showSubtitle(msg.tag || 'hikari', msg.text, (msg.duration || 4) + 2);
    if (msg.audioUrl) {
      pcmVoice.stop();                             // a WAV segment owns playback (and audio_sync) now
      wavStream = typeof msg.stream === 'string' ? msg.stream : '';
      audioEl.src = msg.audioUrl;
      audioEl.currentTime = 0;
      audioEl.play().catch(() => {});
      btnInterrupt.hidden = false;
    }
  }

  /* ───────── WebSocket bridge with auto-reconnect ───────── */
  let wsEverConnected = false;
  // Guards the /api/state snapshot fetched after a reconnect: it is applied only on the socket that asked for it
  // and only if no newer state (config_sync, model_changed, a full `state`) arrived over the socket meanwhile.
  const stateGate = new SnapshotGate();
  function connectWs() {
    const ws = new WebSocket(`ws://${location.host}/ws${previewVisible ? '' : '?frames=paused'}`);
    ws.binaryType = 'arraybuffer';
    store.ws = ws;
    ws.onopen = () => {
      const reconnected = wsEverConnected;
      wsEverConnected = true;
      wsOnline = true;
      sendPreviewVisibility();
      syncHostMic(true);
      updateStatus();
      if (reconnected) {
        const ticket = stateGate.begin(ws);
        fetch('/api/state', { cache: 'no-store' }).then((r) => r.json()).then((d) => {
          if (!stateGate.accepts(ticket, store.ws)) return;     // superseded: a slow answer never rolls state back
          if (d?.config) { store.applyState(d); store.rerenderPanel(); }
        }).catch(() => {});
      }
    };
    ws.onmessage = async (ev) => {
      if (typeof ev.data !== 'string') {
        // Queues the packet (newest-packet slot) and returns at once; decode + draw run inside the renderer.
        await avatarRenderer.drawPacket(ev.data, store.config.stage, ptrX, ptrY);
        return;
      }
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }
      if (msg.type === 'telemetry') {
        // Headline = avatar frames THIS window really drew in the last second. msg.fps is only the server's
        // dispatch rate (packets handed to the socket), which can read 60 while fewer frames are drawn.
        const drawn = avatarRenderer.frameStats();
        const hudFps = document.getElementById('hud-fps');
        hudFps.textContent = `${drawn.fps} FPS · srv ${msg.fps}`;
        hudFps.title = `Avatar drawn here: ${drawn.fps} draws/s (P95 interval ${drawn.p95.toFixed(1)} ms, `
          + `${drawn.superseded} superseded, ${drawn.failed} failed of ${drawn.received} packets) · `
          + `server dispatch: ${msg.fps} FPS`;
        document.getElementById('hud-viseme').textContent = `Viseme: ${msg.viseme}`;
        store.telemetry = { viseme: msg.viseme, bands: msg.bands || [] };
        store.hooks = msg.hooks || store.hooks;
        store.motionStatus = msg.motion || store.motionStatus;
        const vu = document.getElementById('vu-bars');
        if (vu && msg.bands) {
          const bars = vu.children;
          for (let i = 0; i < Math.min(bars.length, msg.bands.length); i++) {
            bars[i].style.height = `${Math.max(3, Math.round(msg.bands[i] * 28))}px`;
          }
        }
      } else if (msg.type === 'speech') {
        if (!pttLive?.voiceGate) showSpeech(msg);
      } else if (msg.type === 'pcm_start') {
        if (!pttLive?.voiceGate) pcmVoice.start(msg);
      } else if (msg.type === 'pcm_chunk') {
        if (!pttLive?.voiceGate) pcmVoice.chunk(msg);
      } else if (msg.type === 'pcm_end') {
        /* the phrase is complete; its scheduled blocks keep playing */
      } else if (msg.type === 'interrupt') {
        audioEl.pause();
        pcmVoice.stop();
        if (!store.fishCall.connected) btnInterrupt.hidden = true;
      } else if (msg.type === 'chat_error' && msg.incomplete) {
        // The LLM stream died after part of the reply was already voiced: what she said stays, but the turn is
        // reported as cut off instead of passing for a finished answer. (A turn that failed outright also sends a
        // `speech` event with its error text, so only the incomplete case is shown from here.)
        showSubtitle('chat error', String(msg.error || 'The reply was cut off.'), 6.0);
      } else if (msg.type === 'config_sync') {
        stateGate.bump();
        // Keep locally-set sections an older server doesn't know about yet (e.g. memory).
        if (store.config?.memory && msg.config && !msg.config.memory) msg.config.memory = store.config.memory;
        store.config = msg.config;
        store.onPatchVision?.();                   // vision switched off / re-pointed from another tab
        store.onVoiceInterruptionsChange?.();
        store.onStudioModeChange?.();              // Stream (the OBS stream went live): the mic is off
      } else if (msg.type === 'model_changed') {
        stateGate.bump();
        // Another puppet is on stage (switched here, in another tab, by a profile or after a delete): adopt its
        // id, framing and parameter list right away, and never draw a frame of the previous puppet that was
        // still being decoded.
        avatarRenderer.dropPending();
        if (Array.isArray(msg.paramsMeta)) store.paramsMeta = msg.paramsMeta;
        if (store.config?.stage && typeof msg.activeModel === 'string') store.config.stage.activeModel = msg.activeModel;
        if (store.config?.camera && msg.camera && typeof msg.camera === 'object') Object.assign(store.config.camera, msg.camera);
        store.setPuppetBadge(msg.activeModel || 'hikari');
        if (['look', 'motion', 'advanced'].includes(store.activeTab)) store.rerenderPanel();   // puppet-specific pages
      } else if (msg.type === 'profiles') {
        store.profiles = Array.isArray(msg.profiles) ? msg.profiles : store.profiles;
        if (store.activeTab === 'look') store.rerenderPanel();
      } else if (msg.type === 'state' && msg.state?.config) {
        stateGate.bump();
        // A Character Profile was activated (maybe from another tab): adopt the full state.
        store.activeProfileId = typeof msg.profileId === 'string' ? msg.profileId : '';
        store.applyState(msg.state);
        store.onStudioModeChange?.();
        store.rerenderPanel();
      }
    };
    ws.onclose = () => {
      wsOnline = false;
      // The studio is gone (restart / dropped viewer): whatever was queued would keep playing with a frozen mouth
      // and its audio_sync timer would keep ticking. Stop the PCM sources + timer and pause the WAV.
      pcmVoice.stop();
      audioEl.pause();
      stopVoiceMonitor();
      if (pttLive?.voiceGate) cancelPtt();
      if (!store.fishCall?.connected) btnInterrupt.hidden = true;
      updateStatus();
      setTimeout(connectWs, 1000);
    };
  }
  connectWs();
  setTimeout(() => store.fishCall?.preload?.(), 1200);

  /* ───────── Bottom bar: call, mic (push-to-talk / call mute), chat, interrupt ───────── */
  btnFishCall.addEventListener('click', () => store.toggleFishCall());

  // Push-to-talk ownership (guards.js PttLedger). A turn is registered the moment it holds mic tracks and stays in
  // the ledger - cancellable - through worklet loading, recording AND transcription. A Fish Live Call takes the
  // microphone exclusively: ptt.cancelAll() releases every turn at once, and a transcript is only ever dispatched
  // through ptt.settle(turn), which is false for a turn that was cancelled in the meantime.
  const ptt = new PttLedger();
  let pttStarting = false;
  let pttLive = null;            // realtime turn that holds the mic now (Fish streaming ASR over /ws/asr)
  let pttRec = null;             // MediaRecorder turn that holds the mic now (batch mode / worklet fallback)
  let voiceMonitor = null;      // idle capture during reply playback, promoted to pttLive on speech
  let voiceMonitorStarting = false;
  let voiceMonitorBlocked = false;
  let hostMicReported = false;
  let hostChatDispatches = 0;
  // While /ws/asr is open the SERVER owns the batch fallback (it answers `final` or `error`). This is only the
  // last resort for a socket that went silent: longer than the server's worst case (6 s commit + 20 s batch).
  const PTT_FINAL_WAIT_MS = 30000;
  const PTT_SERVER_BATCH_WAIT_MS = 45000;        // after the server took the fallback: wait, never re-upload

  function syncHostMic(force = false) {
    const monitorTurn = voiceMonitor?.live?.turn;
    const active = pttStarting || hostChatDispatches > 0 || [...ptt.turns].some((turn) => turn !== monitorTurn);
    if (!force && active === hostMicReported) return;
    hostMicReported = active;
    store.sendWs({ type: 'host_mic', active });
  }

  /** Drop every push-to-talk turn - starting, recording or waiting for its transcript - without sending anything:
   *  mic tracks stopped, /ws/asr closed, a batch upload aborted (store.toggleFishCall calls this first). */
  function cancelPtt() {
    stopVoiceMonitor();
    ptt.cancelAll();                             // -> teardownLive / teardownRec of every turn
    pttLive = null;
    pttRec = null;
    btnMic.classList.remove('active');
    syncHostMic();
  }
  store.releasePtt = cancelPtt;

  /** Stream mode: the Studio mic is for Personal mode only - the button is off and an open push-to-talk closes. */
  function syncStreamMic() {
    const stream = store.config?.studio?.mode === 'stream';
    btnMic.disabled = stream;
    btnMic.title = stream ? 'Mic is for Personal mode' : 'Push-to-talk · mute/unmute during a call';
    if (stream && (pttLive || pttRec || pttStarting || voiceMonitor)) cancelPtt();
    store.redrawStudioMode?.();
  }
  store.onStudioModeChange = syncStreamMic;
  syncStreamMic();

  const replyAudible = () => pcmVoice.sources.size > 0
    || (!audioEl.paused && !audioEl.ended && audioEl.readyState >= 2);

  function canWatchForInterruptions() {
    return store.config?.ai?.voiceInterruptions === true && store.config?.studio?.mode !== 'stream'
      && document.visibilityState === 'visible'
      && document.hasFocus() && !store.fishCall?.connected && !store.fishCall?.connecting
      && !pttStarting && !pttLive && !pttRec && replyAudible();
  }

  function stopVoiceMonitor() {
    const monitor = voiceMonitor;
    voiceMonitor = null;
    if (monitor?.live) {
      teardownLive(monitor.live);
      ptt.drop(monitor.live.turn);
    }
  }

  function syncVoiceMonitor() {
    if (!canWatchForInterruptions()) {
      stopVoiceMonitor();
      return;
    }
    if (voiceMonitor || voiceMonitorStarting || voiceMonitorBlocked || ptt.turns.size) return;
    const asrMode = store.config.ai.fishAsrMode || 'realtime';
    const monitor = { live: null, gate: new VoiceInterruption(), realtime: asrMode === 'realtime' };
    voiceMonitor = monitor;
    voiceMonitorStarting = true;
    const superseded = () => voiceMonitor !== monitor || !canWatchForInterruptions();
    startLivePtt(superseded, asrMode === 'parakeet', monitor).then((live) => {
      if (!live && voiceMonitor === monitor) stopVoiceMonitor();
    }).catch(() => {
      if (voiceMonitor !== monitor) return;
      voiceMonitorBlocked = true;   // don't reopen a failing permission prompt on every outgoing audio chunk
      stopVoiceMonitor();
    }).finally(() => {
      voiceMonitorStarting = false;
      if (voiceMonitor !== monitor) syncVoiceMonitor();
    });
  }

  function syncVoiceFocus() {
    if (pttLive?.voiceGate && (document.visibilityState !== 'visible' || !document.hasFocus())) cancelPtt();
    syncVoiceMonitor();
  }

  store.onVoiceInterruptionsChange = () => {
    if (store.config?.ai?.voiceInterruptions !== true) {
      voiceMonitorBlocked = false;
      if (pttLive?.voiceGate) cancelPtt();
    }
    syncVoiceMonitor();
  };
  window.addEventListener('focus', syncVoiceFocus);
  window.addEventListener('blur', syncVoiceFocus);
  window.addEventListener('pagehide', cancelPtt);
  document.addEventListener('visibilitychange', syncVoiceFocus);

  async function handleTranscript(r) {
    if (r && r.ok && r.text) {
      showSubtitle('you', r.text, 3.5);
      await sendChatText(r.text);
    } else {
      showSubtitle('stt', r?.error || 'No speech detected.', 3.5);
    }
  }

  /** The only way a push-to-talk transcript (realtime `final` or a batch /api/stt answer) leaves the page. */
  async function dispatchTranscript(turn, r) {
    if (!ptt.settle(turn)) return;               // cancelled meanwhile (a call owns the mic now) or already done
    hostChatDispatches += 1;                     // keep host priority until the chat endpoint takes the correction
    try {
      await handleTranscript(r);
    } finally {
      hostChatDispatches -= 1;
      syncHostMic();
    }
  }

  /** The turn ends with a message instead of a transcript. */
  function failTurn(turn, text) {
    if (!ptt.live(turn)) return;
    ptt.drop(turn);
    syncHostMic();
    showSubtitle('stt', text, 3.5);
  }

  // 16 kHz s16le mono from the mic context's rate (linear interpolation, carried across blocks).
  function makeDownsampler(inRate, outRate = 16000) {
    const step = inRate / outRate;
    let t = 0;
    let last = 0;
    return (x) => {
      const n = x.length;
      if (!n) return new Int16Array(0);
      const out = new Int16Array(Math.ceil(n / step) + 2);
      let k = 0;
      while (t < n - 1) {
        const i = Math.floor(t);
        const fr = t - i;
        const a = i < 0 ? last : x[i];
        const b = x[i + 1];
        const v = Math.max(-1, Math.min(1, a + (b - a) * fr));
        out[k++] = v < 0 ? v * 0x8000 : v * 0x7fff;
        t += step;
      }
      t -= n;
      last = x[n - 1];
      return out.slice(0, k);
    };
  }

  function pcm16ToWav(chunks, rate = 16000) {
    const bytes = chunks.reduce((acc, c) => acc + c.byteLength, 0);
    const buf = new ArrayBuffer(44 + bytes);
    const v = new DataView(buf);
    const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
    str(0, 'RIFF'); v.setUint32(4, 36 + bytes, true); str(8, 'WAVE'); str(12, 'fmt ');
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    str(36, 'data'); v.setUint32(40, bytes, true);
    const body = new Uint8Array(buf, 44);
    let off = 0;
    for (const c of chunks) { body.set(new Uint8Array(c.buffer, c.byteOffset, c.byteLength), off); off += c.byteLength; }
    return new Blob([buf], { type: 'audio/wav' });
  }

  function releaseLiveCapture(live) {
    try { live.src?.disconnect(); live.node?.disconnect(); } catch { /* already gone */ }
    if (live.node) live.node.port.onmessage = null;
    live.stream?.getTracks().forEach((t) => t.stop());
    live.ctx?.close().catch(() => {});
  }

  /** Everything a realtime turn holds: mic tracks, audio graph, /ws/asr, its timer, a batch upload in flight. */
  function teardownLive(live) {
    live.released = true;
    clearTimeout(live.timer);
    releaseLiveCapture(live);
    try {
      if (live.ws?.readyState === WebSocket.OPEN) live.ws.send(JSON.stringify({ type: 'cancel' }));
      live.ws?.close();
    } catch { /* closed */ }
    live.abort?.abort();
    if (pttLive === live) pttLive = null;
  }

  // Submit a recorded turn locally or retry a failed Fish stream, unless the server owns the retry.
  async function transcribeCapture(live) {
    const turn = live.turn;
    if (!ptt.live(turn) || live.uploading) return;
    clearTimeout(live.timer);
    if (!ptt.mayUpload(turn)) { failTurn(turn, 'Transcription failed.'); return; }
    live.uploading = true;
    try { live.ws?.close(); } catch { /* closed */ }
    if (!live.bytes) { failTurn(turn, 'No speech detected.'); return; }
    try {
      const fd = new FormData();
      fd.append('audio', pcm16ToWav(live.chunks), 'mic.wav');
      live.abort = new AbortController();        // cancelPtt() aborts the upload with the turn
      const url = live.local ? '/api/stt?mode=parakeet' : '/api/stt';
      const r = await (await fetch(url, { method: 'POST', body: fd, signal: live.abort.signal })).json();
      await live.interruption;
      await dispatchTranscript(turn, r);
    } catch (err) {
      failTurn(turn, err?.message || 'Transcription failed.');
    }
  }

  /** Start a realtime turn. Resolves to the turn's record, or null when it was superseded / cancelled while it
   *  was starting (a call took the mic, or the viewer clicked again); throws when capture cannot be set up. */
  async function startLivePtt(superseded, local, monitor = null) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC || !window.AudioWorkletNode) throw new Error('No AudioWorklet');
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    if (superseded()) {                          // a call took the mic while the permission prompt was open
      stream.getTracks().forEach((t) => t.stop());
      return null;
    }
    const live = { stream, ctx: null, node: null, src: null, ws: null, chunks: [], bytes: 0, queue: [],
                   released: false, uploading: false, abort: null, timer: 0, turn: null, local,
                   voiceGate: monitor?.gate, interruption: null };
    // Registered NOW - the mic tracks exist - not when the worklet has finished loading: a Fish call that starts
    // during the load releases this capture at once through the ledger.
    live.turn = ptt.open(() => teardownLive(live));
    if (monitor) monitor.live = live;
    else pttLive = live;
    try {
      live.ctx = new AC({ latencyHint: 'interactive', ...(monitor && { sampleRate: 48000 }) });
      await live.ctx.audioWorklet.addModule('/static/js/pcm-worklet.js');
      if (!ptt.live(live.turn)) return null;     // cancelled / stopped during the load (already torn down)
      live.src = live.ctx.createMediaStreamSource(stream);
      live.node = new AudioWorkletNode(live.ctx, 'remote-pcm');
      const mute = live.ctx.createGain();
      mute.gain.value = 0;
      live.src.connect(live.node);
      live.node.connect(mute).connect(live.ctx.destination);   // keeps the worklet pulled; never audible
    } catch (err) {
      const mine = ptt.live(live.turn);
      teardownLive(live);
      ptt.drop(live.turn);
      if (!mine) return null;
      throw err;
    }
    if (!monitor) live.turn.state = 'recording';
    const down = makeDownsampler(live.ctx.sampleRate);
    live.node.port.onmessage = (e) => {
      if (live.released) return;
      let pcm = down(new Float32Array(e.data));
      if (!pcm.length) return;
      if (monitor && voiceMonitor === monitor) {
        if (superseded()) { stopVoiceMonitor(); return; }
        // Keep 350 ms of local pre-roll so waiting for sustained voice preserves the first syllable.
        live.chunks.push(pcm);
        live.bytes += pcm.byteLength;
        while (live.bytes - live.chunks[0].byteLength >= 11200) live.bytes -= live.chunks.shift().byteLength;
        if (live.voiceGate.feed(pcm) !== 'start') return;
        voiceMonitor = null;
        pttLive = live;
        live.turn.state = 'recording';
        syncHostMic();
        live.interruption = interruptSpeech().catch(() => {});
        btnMic.classList.add('active');
        showSubtitle('listening', 'Listening…', 7.0);
        if (monitor.realtime) {
          live.queue = [...live.chunks];
          connectLiveAsr(live);
        }
        return;
      }
      // 2-minute cap: keep (and send) only what still fits, then release the mic and commit the turn. Without it
      // a mic left open kept buffering audio the server had long stopped accepting.
      const PTT_MAX_BYTES = PTT_MAX_PCM_BYTES;
      const room = PTT_MAX_BYTES - live.bytes;
      if (room <= 0) return;
      if (pcm.byteLength > room) pcm = pcm.slice(0, room >> 1);
      live.chunks.push(pcm);
      live.bytes += pcm.byteLength;
      if (live.ws?.readyState === WebSocket.OPEN) live.ws.send(pcm.buffer);
      else if (live.ws) live.queue.push(pcm);
      if (live.bytes >= PTT_MAX_BYTES && pttLive === live) {
        stopLivePtt();
        showSubtitle('stt', 'Two-minute limit reached — transcribing…', 6.0);
      } else if (live.voiceGate?.feed(pcm) === 'stop' && pttLive === live) {
        stopLivePtt();
      }
    };
    if (!local && !monitor) connectLiveAsr(live);
    return live;
  }

  function connectLiveAsr(live) {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${proto}//${location.host}/ws/asr`);
    ws.binaryType = 'arraybuffer';
    live.ws = ws;
    ws.onopen = () => {
      for (const pcm of live.queue) ws.send(pcm.buffer);
      live.queue = [];
      if (live.released) ws.send(JSON.stringify({ type: 'stop' }));
    };
    ws.onmessage = async (ev) => {
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }
      const turn = live.turn;
      if (!ptt.live(turn)) return;               // cancelled (a call owns the mic) or already dispatched
      if (msg.type === 'draft' && msg.text) {
        showSubtitle('you', msg.text, 6.0);
      } else if (msg.type === 'limit') {
        // The server reached its cap first and is committing the turn: let go of the mic, its `final` follows.
        if (pttLive === live) stopLivePtt();
      } else if (msg.type === 'fallback') {
        // Realtime failed and the SERVER is running batch ASR on the audio it kept. From here on this page must
        // not upload that audio as well: the blind-retry timer is disarmed (it used to stay armed and fire a
        // second /api/stt upload while the server's transcription was still running), and a socket that closes
        // now ends the turn with an error instead of an upload.
        ptt.serverFallback(turn);
        clearTimeout(live.timer);
        live.timer = setTimeout(() => failTurn(turn, 'Transcription timed out.'), PTT_SERVER_BATCH_WAIT_MS);
        showSubtitle('fish asr', 'Transcribing…', 25.0);
      } else if (msg.type === 'final') {
        clearTimeout(live.timer);
        if (pttLive === live) {                    // (a final that arrives while the mic is still open)
          pttLive = null;
          live.released = true;
          releaseLiveCapture(live);
          btnMic.classList.remove('active');
        }
        ws.onclose = null;
        try { ws.close(); } catch { /* closed */ }
        await live.interruption;
        await dispatchTranscript(turn, { ok: true, text: msg.text });
      } else if (msg.type === 'error') {
        if (msg.fallback !== false) {
          live.wsFailed = true;
          if (live.released) transcribeCapture(live);
        } else {
          clearTimeout(live.timer);
          failTurn(turn, msg.error || 'Transcription failed.');
        }
      }
    };
    ws.onclose = () => {
      if (!ptt.live(live.turn)) return;
      live.wsFailed = true;
      if (live.released) transcribeCapture(live);      // (ends with an error, not an upload, if the server owned it)
    };
  }

  /** Release the mic of the realtime turn. The turn itself stays in the ledger until its transcript arrives. */
  function stopLivePtt() {
    const live = pttLive;
    pttLive = null;
    if (!live) return;
    live.released = true;
    live.turn.state = 'transcribing';
    releaseLiveCapture(live);
    btnMic.classList.remove('active');
    showSubtitle('stt', 'Transcribing…', 6.0);
    if (live.wsFailed || !live.ws || live.ws.readyState > WebSocket.OPEN) {
      transcribeCapture(live);
      return;
    }
    if (live.ws.readyState === WebSocket.OPEN) live.ws.send(JSON.stringify({ type: 'stop' }));
    // The server answers `final` (realtime, or its own batch fallback) or `error`. A fixed 8 s timer here used to
    // upload the same audio to /api/stt while the server's slow commit / batch fallback was still running.
    live.timer = setTimeout(() => transcribeCapture(live), PTT_FINAL_WAIT_MS);
  }

  async function sendChatText(message, { includeScreen = false } = {}) {
    if (!message) return;
    if (store.fishCall.connected) {
      // Never bypass an active Drama 3 / Live 3 call to /api/chat (prevents overlapping TTS voice streams!).
      store.fishCall.sendMessage(message);
      showSubtitle('you', message, 3.5);
      return;
    }
    const look = Boolean(includeScreen);
    showSubtitle(look ? 'looking' : 'thinking', look ? 'Looking at your screen…' : '…', 10.0);
    btnVision.classList.toggle('busy', look);
    try {
      const payload = look ? { message, includeScreen: true } : { message };
      // Source "browser" = this page's own display picker: the server never captures the desktop in its place, so
      // a look at the screen can only use a frame sent from here (while the share is running).
      if ((store.config?.vision?.source || 'desktop') === 'browser' && store.config?.vision?.enabled !== false) {
        const frame = grabBrowserFrameDataUrl();
        if (frame) payload.imageDataUrl = frame;
      }
      const response = await fetch('/api/chat', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(result.error || `Studio returned HTTP ${response.status}`);
      // HTTP 200 can still carry a problem the viewer has to see: an explicit look at the screen that could not
      // capture (visionError / visionStatus - she answers that she could not see it) is shown here. A reply that
      // was cut off mid-stream arrives as the `chat_error` broadcast (every tab, see the socket handler).
      if (result.visionError) showSubtitle('vision', String(result.visionError), 5.0);
    } catch (error) {
      showSubtitle('chat error', error.message, 6);
    } finally {
      btnVision.classList.remove('busy');
    }
  }

  /* ───────── Continuous Screen Vision Watch (Eye button): click = ON/OFF every X sec · right-click = source & interval ───────── */
  const btnVision = document.getElementById('btn-vision');
  const visionPop = document.getElementById('vision-popover');
  const visionPopBadge = document.getElementById('vision-pop-badge');
  const visionSourceSel = document.getElementById('vision-source-select');
  const visionIntervalSel = document.getElementById('vision-interval-select');
  const visionLastObsEl = document.getElementById('vision-last-obs');
  const btnVisionRefresh = document.getElementById('btn-vision-refresh');
  const btnVisionPopToggle = document.getElementById('btn-vision-pop-toggle');
  const btnVisionPopSettings = document.getElementById('btn-vision-pop-settings');

  let visionWatching = false;
  let visionGen = 0;             // bumped by Stop / Start / source change: a tick still in flight is then discarded
  let visionEpoch = null;        // watch-session epoch issued by the server at Start (null: no session yet)
  let visionTimer = null;
  let visionTickInFlight = false;
  let visionLastSentText = '';
  let pendingFishVision = null;  // { text, gen, source }: an observation queued while she is mid-sentence
  let suppressSilentFishUntil = 0;
  let browserStream = null;
  let browserVideo = null;
  let browserCanvas = null;
  const visionState = () => {
    const v = store.config?.vision || {};
    return { enabled: v.enabled, source: v.source || 'desktop', intervalSec: Number(v.intervalSec || 10) };
  };
  let visionApplied = visionState();   // the settings Eye Watch is acting on (see onVisionSettingsChanged)

  function flushPendingFishVision() {
    const p = pendingFishVision;
    if (!p || !store.fishCall?.connected) return;
    // Rechecked at flush time: an observation queued before Stop, before Screen Vision was switched off or before
    // the source changed describes a view the viewer took away - it is dropped, never sent into the call.
    const now = visionState();
    if (!mayFlushVision(p, { watching: visionWatching, gen: visionGen, source: now.source, enabled: now.enabled })) {
      pendingFishVision = null;
      return;
    }
    if (store.fishCall.sendSilentContext(p.text)) {
      suppressSilentFishUntil = Date.now() + 3500;
      visionLastSentText = p.text;
      pendingFishVision = null;
    }
  }

  // Guards the display picker: a getDisplayMedia() that resolves after Stop / a source change / vision off (or
  // after a newer picker was opened) must not leave its tracks running (guards.js CaptureGate).
  const captureGate = new CaptureGate();

  function stopBrowserCaptureStream() {
    captureGate.invalidate();                      // a picker that is still open is superseded from here on
    if (browserStream) {
      try { browserStream.getTracks().forEach((t) => t.stop()); } catch {}
      browserStream = null;
    }
    if (browserVideo) {
      try { browserVideo.srcObject = null; } catch {}
      browserVideo = null;
    }
  }

  async function ensureBrowserCaptureStream() {
    if (browserStream && browserStream.active) return true;
    stopBrowserCaptureStream();
    if (!navigator.mediaDevices?.getDisplayMedia) {
      showSubtitle('vision', 'Browser screen picker unavailable here — pick a window or monitor instead', 4.5);
      return false;
    }
    // The capture generation is taken BEFORE the picker opens and checked when it resolves: the viewer may press
    // Stop, change the source or switch Screen Vision off while the picker is still on screen.
    const ticket = captureGate.begin();
    try {
      const stream = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: { ideal: 2, max: 5 } }, audio: false });
      if (!captureGate.adopt(ticket, stream)) return false;     // superseded: every track was stopped right there
      browserStream = stream;
      const track = browserStream.getVideoTracks()[0];
      if (track) track.addEventListener('ended', () => { if (visionWatching && (store.config?.vision?.source === 'browser')) stopVisionWatch(true); });
      browserVideo = document.createElement('video');
      browserVideo.muted = true;
      browserVideo.playsInline = true;
      browserVideo.srcObject = browserStream;
      await browserVideo.play();
      return captureGate.current(ticket);          // (released while the preview started: already stopped)
    } catch {
      if (captureGate.current(ticket)) stopBrowserCaptureStream();   // (never tear down a newer picker's capture)
      return false;
    }
  }

  function grabBrowserFrameDataUrl() {
    if (!browserVideo || !browserVideo.videoWidth || !browserVideo.videoHeight) return '';
    const maxDim = 1024;
    const scale = Math.min(1, maxDim / Math.max(browserVideo.videoWidth, browserVideo.videoHeight));
    const w = Math.max(1, Math.round(browserVideo.videoWidth * scale));
    const h = Math.max(1, Math.round(browserVideo.videoHeight * scale));
    if (!browserCanvas) browserCanvas = document.createElement('canvas');
    browserCanvas.width = w;
    browserCanvas.height = h;
    const ctx2d = browserCanvas.getContext('2d');
    ctx2d.drawImage(browserVideo, 0, 0, w, h);
    return browserCanvas.toDataURL('image/jpeg', 0.76);
  }

  function syncVisionUi() {
    const vcfg = store.config?.vision || {};
    const iv = Math.max(3, Math.min(120, Number(vcfg.intervalSec || 10)));
    const lbl = vcfg.sourceLabel || 'Primary Monitor';
    btnVision.classList.toggle('armed', visionWatching);
    btnVision.setAttribute('aria-pressed', String(visionWatching));
    btnVision.title = visionWatching
      ? `Watching ${lbl} every ${iv}s · Click to stop · Right-click to change source`
      : `Watch my screen (${lbl}, every ${iv}s) · Click: ON/OFF · Right-click: source & interval`;
    if (visionPopBadge) {
      visionPopBadge.textContent = visionWatching ? `ON · ${iv}s` : 'OFF';
      visionPopBadge.classList.toggle('on', visionWatching);
    }
    if (btnVisionPopToggle) btnVisionPopToggle.textContent = visionWatching ? 'Stop watching' : 'Start watching';
    if (visionIntervalSel && visionIntervalSel.value !== String(iv)) visionIntervalSel.value = String(iv);
  }

  async function refreshVisionSources() {
    if (!visionSourceSel) return;
    try {
      const resp = await fetch('/api/vision/sources', { cache: 'no-store' });
      const data = await resp.json();
      if (!resp.ok || !data.ok) return;
      const vcfg = store.config?.vision || {};
      const curSrc = vcfg.source || data.current?.source || 'desktop';
      const curLbl = vcfg.sourceLabel || data.current?.sourceLabel || 'Primary Monitor';
      visionSourceSel.innerHTML = '';
      let found = false;
      for (const s of data.sources || []) {
        const opt = document.createElement('option');
        opt.value = s.id;
        opt.textContent = s.label;
        if (s.id === curSrc) { opt.selected = true; found = true; }
        visionSourceSel.appendChild(opt);
      }
      if (!found && curSrc) {
        const opt = document.createElement('option');
        opt.value = curSrc;
        opt.textContent = curLbl;
        opt.selected = true;
        visionSourceSel.prepend(opt);
      }
      if (data.current?.lastObservation && visionLastObsEl) {
        visionLastObsEl.textContent = data.current.lastObservation;
      }
    } catch {}
  }

  async function runVisionTick(force = false) {
    if (!visionWatching || visionTickInFlight) return;
    const vcfg = store.config?.vision || {};
    if (vcfg.enabled === false) { stopVisionWatch(false); return; }
    visionTickInFlight = true;
    const gen = visionGen;
    btnVision.classList.add('busy');
    try {
      const src = vcfg.source || 'desktop';
      const srcLabel = vcfg.sourceLabel || 'Primary Monitor';
      // Every watch session has an epoch the server issued at Start. It travels with each tick (in the query, so
      // the server can refuse a stale frame before it even reads the upload, and in the body): a frame that was
      // still uploading when Stop was pressed can no longer switch the watch back on.
      if (visionEpoch === null) {
        const started = await fetch('/api/vision/observe', {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ start: true }),
        }).then((r) => r.json()).catch(() => ({}));
        if (gen !== visionGen || !visionWatching) return;
        if (!Number.isFinite(started.epoch)) {
          if (force && started.error) showSubtitle('vision', started.error, 4.5);
          return;
        }
        visionEpoch = started.epoch;
      }
      const epoch = visionEpoch;
      const payload = { source: src, sourceLabel: srcLabel, force: Boolean(force), epoch };
      if (src === 'browser') {
        const dataUrl = grabBrowserFrameDataUrl();
        if (!dataUrl) return;
        payload.imageDataUrl = dataUrl;
      }
      const resp = await fetch(`/api/vision/observe?epoch=${encodeURIComponent(epoch)}`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const res = await resp.json().catch(() => ({}));
      // Stopped, restarted or pointed at another source while this tick was in flight: its observation describes
      // a view the viewer already took away. It is neither shown nor passed to the call.
      if (gen !== visionGen || !visionWatching) return;
      if (res.stale) {
        // The server no longer knows this session (settings changed elsewhere, server restart): the next tick
        // opens a new one. Nothing from this tick is used.
        if (visionEpoch === epoch) visionEpoch = null;
        return;
      }
      if (!resp.ok || !res.ok) {
        if (force && res.error) showSubtitle('vision', res.error, 4.5);
        return;
      }
      if (res.description && visionLastObsEl) {
        visionLastObsEl.textContent = res.description;
      }
      if (res.description && (res.changed || force) && res.description !== visionLastSentText) {
        if (store.fishCall?.connected) {
          if (store.fishCall.sendSilentContext(res.description)) {
            suppressSilentFishUntil = Date.now() + 3500;
            visionLastSentText = res.description;
            pendingFishVision = null;
          } else {
            // She is mid-sentence — queue and deliver silently once she stops speaking (flushPendingFishVision
            // rechecks that this watch session, source and Screen Vision itself are still the same / on).
            pendingFishVision = { text: res.description, gen, source: src };
          }
        } else {
          visionLastSentText = res.description;
        }
      }
    } catch {} finally {
      visionTickInFlight = false;
      btnVision.classList.remove('busy');
    }
  }

  function scheduleVisionLoop() {
    if (visionTimer) { clearInterval(visionTimer); visionTimer = null; }
    if (!visionWatching) return;
    const iv = Math.max(3, Math.min(120, Number(store.config?.vision?.intervalSec || 10)));
    visionTimer = setInterval(() => { runVisionTick(false); }, iv * 1000);
  }

  async function startVisionWatch() {
    const vcfg = store.config?.vision || {};
    if (vcfg.enabled === false) {
      showSubtitle('vision off', 'Screen Vision is off — enable it in Voice & Brain → Chat & Speech', 4.0);
      return;
    }
    if ((vcfg.source || 'desktop') === 'browser') {
      const ok = await ensureBrowserCaptureStream();
      if (!ok) return;
      // The picker was open for a while: only start if the settings still ask for the browser picker.
      const now = visionState();
      if (now.enabled === false || now.source !== 'browser') { stopBrowserCaptureStream(); return; }
    }
    visionWatching = true;
    visionGen += 1;
    visionEpoch = null;                            // the first tick opens a new session on the server
    visionApplied = visionState();
    visionLastSentText = '';
    pendingFishVision = null;
    syncVisionUi();
    const iv = Math.max(3, Math.min(120, Number(vcfg.intervalSec || 10)));
    const lbl = vcfg.sourceLabel || 'Primary Monitor';
    showSubtitle('vision on', `Watching ${lbl} every ${iv}s (right-click eye to change)`, 3.2);
    scheduleVisionLoop();
    runVisionTick(true);
  }

  function stopVisionWatch(notify = true) {
    visionWatching = false;
    visionGen += 1;
    visionEpoch = null;
    pendingFishVision = null;
    if (visionTimer) { clearInterval(visionTimer); visionTimer = null; }
    stopBrowserCaptureStream();
    btnVision.classList.remove('busy');
    syncVisionUi();
    fetch('/api/vision/observe', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ active: false }),
    }).catch(() => {});
    if (notify) showSubtitle('vision off', 'Screen Vision stopped', 2.2);
  }

  function closeVisionPop() { if (visionPop) visionPop.hidden = true; }
  async function toggleVisionPop() {
    if (!visionPop) return;
    const open = visionPop.hidden;
    closeEmotes();
    visionPop.hidden = !open;
    if (open) {
      syncVisionUi();
      await refreshVisionSources();
    }
  }

  btnVision.addEventListener('click', () => {
    if (visionWatching) stopVisionWatch(true);
    else startVisionWatch();
  });
  btnVision.addEventListener('contextmenu', (e) => {
    e.preventDefault();
    toggleVisionPop();
  });
  btnVisionRefresh?.addEventListener('click', () => refreshVisionSources());
  btnVisionPopToggle?.addEventListener('click', () => {
    if (visionWatching) stopVisionWatch(true);
    else startVisionWatch();
  });
  btnVisionPopSettings?.addEventListener('click', () => { closeVisionPop(); openSettings('voice'); });
  visionSourceSel?.addEventListener('change', () => {
    const src = visionSourceSel.value || 'desktop';
    const lbl = visionSourceSel.options[visionSourceSel.selectedIndex]?.textContent || src;
    store.patch('vision', { source: src, sourceLabel: lbl });      // -> onVisionSettingsChanged
  });
  visionIntervalSel?.addEventListener('change', () => {
    const iv = Math.max(3, Math.min(120, Number(visionIntervalSel.value) || 10));
    store.patch('vision', { intervalSec: iv });                    // -> onVisionSettingsChanged
  });
  document.addEventListener('pointerdown', (e) => {
    if (visionPop && !visionPop.hidden && !visionPop.contains(e.target) && !btnVision.contains(e.target)) {
      closeVisionPop();
    }
  });
  /** ONE handler for every change of the vision settings, wherever it came from - the eye popover, the Settings
   *  panel, another tab (config_sync). The Settings panel used to only re-arm the timer: switching away from the
   *  browser picker left its display tracks running, switching to it never opened the picker, and an observation
   *  already queued for the Fish call was still delivered after Screen Vision was switched off. */
  async function onVisionSettingsChanged() {
    const next = visionState();
    const plan = planVisionChange(visionApplied, next, visionWatching);
    visionApplied = next;
    if (plan.clearQueued) pendingFishVision = null;
    if (plan.stop) {
      stopVisionWatch(false);                      // timer, display capture, server session, queued context
      return;
    }
    if (plan.closeBrowser) stopBrowserCaptureStream();
    if (plan.restart) {
      visionGen += 1;                              // a tick still describing the previous source is discarded
      visionEpoch = null;                          // ... and the new source gets a new watch session
      visionLastSentText = '';
      if (plan.openBrowser) {
        const gen = visionGen;                     // the watch generation this picker is opened for
        const ok = await ensureBrowserCaptureStream();
        // Stopped or re-pointed while the picker was open: that newer state owns the watch now (the stream of this
        // picker, if any, was already stopped by the capture gate) - nothing here may stop or restart it.
        if (gen !== visionGen || !visionWatching) return;
        if (!ok) { stopVisionWatch(false); return; }
      }
      scheduleVisionLoop();
      runVisionTick(true);
    } else if (plan.reschedule) {
      scheduleVisionLoop();
    }
    syncVisionUi();
  }
  store.onPatchVision = () => { onVisionSettingsChanged().catch(() => {}); };

  /* ───────── Live Call → visual backchanneling: throttled (~4 Hz) mic RMS to /api/rig/user-audio ───────── */
  let meter = null;
  function stopUserAudioMeter() {
    if (!meter) return;
    clearInterval(meter.timer);
    meter.controller.abort();
    meter.source.disconnect();
    meter.analyser.disconnect();
    meter = null;
  }

  function syncUserAudioMeter(st) {
    const call = store.fishCall;
    const room = call?.session?.getRoom();
    const pub = st.connected && !st.connecting && !st.micMuted
      ? room?.localParticipant.getTrackPublication('microphone') : null;
    const track = pub?.track?.mediaStreamTrack;
    if (track && track === meter?.track) return;
    stopUserAudioMeter();
    if (!track || !call.output) return;

    // Tap the published mic track. The call retains ownership of mic mute and release.
    const ctx = call.output.context;
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    const buf = new Float32Array(analyser.fftSize);
    const source = ctx.createMediaStreamSource(new MediaStream([track]));
    source.connect(analyser);
    const controller = new AbortController();
    let pending = false, quietSends = 0;
    const timer = setInterval(async () => {
      if (pending || !call.connected || call.micMuted || !track.enabled || track.readyState !== 'live'
          || !(store.config?.rig?.visualBackchannel ?? true)) return;
      analyser.getFloatTimeDomainData(buf);
      let sum = 0;
      for (const sample of buf) sum += sample * sample;
      const rms = Math.sqrt(sum / buf.length);
      if (rms >= 0.012) quietSends = 6;
      else if (quietSends > 0) quietSends -= 1;
      else return;
      pending = true;
      try {
        const resp = await fetch('/api/rig/user-audio', {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ rms: +rms.toFixed(4) }),
          signal: controller.signal,
        });
        if (resp.ok) {
          const result = await resp.json();
          if (!controller.signal.aborted && result.backchannel) store.backchannel = result.backchannel;
        }
      } catch { /* Metering is optional. */ }
      finally { pending = false; }
    }, 250);
    meter = { track, source, analyser, timer, controller };
  }
  window.addEventListener('pagehide', stopUserAudioMeter);

  // In a live call the mic toggles WebRTC mute. Outside a call, push-to-talk auto-sends a transcript to chat.
  btnMic.addEventListener('click', async () => {
    if (btnMic.disabled) return;                   // Stream mode: the mic is for Personal mode
    if (store.fishCall.connected) {
      await store.fishCall.toggleMic();
      return;
    }
    if (pttLive) {
      stopLivePtt();
      return;
    }
    if (pttRec) {
      stopRecorderPtt(pttRec);
      return;
    }
    if (pttStarting || store.fishCall.connecting) return;   // a call that is connecting already owns the mic
    stopVoiceMonitor();
    pttStarting = true;
    syncHostMic();
    const epoch = ptt.epoch;
    // True once a Fish call took the mic while this start was still waiting (permission prompt, worklet load).
    const superseded = () => epoch !== ptt.epoch || store.fishCall.connected || store.fishCall.connecting;
    pcmVoice.context();                            // her streamed reply can play (user gesture)
    const asrMode = store.config?.ai?.fishAsrMode || 'realtime';
    const local = asrMode === 'parakeet';
    try {
      if (asrMode === 'realtime' || local) {
        try {
          const live = await startLivePtt(superseded, local);
          if (!live) return;                       // a call took the mic meanwhile, or it was stopped while loading
          btnMic.classList.add('active');
          showSubtitle('listening', 'Speak now — click the mic again to send…', 15.0);
          return;
        } catch { /* no AudioWorklet / capture error: classic recording below */ }
      }
      if (superseded()) return;
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (superseded()) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      startRecorderPtt(stream, local);
      btnMic.classList.add('active');
      showSubtitle('listening', 'Speak now — click the mic again to send…', 15.0);
    } catch (err) {
      showSubtitle('mic error', err.message || 'Microphone access denied.', 4.0);
    } finally {
      pttStarting = false;
      syncHostMic();
    }
  });

  /* MediaRecorder push-to-talk (Fish batch, or no AudioWorklet): the same ownership rules, plus the same
   * two-minute deadline as the realtime path and a byte budget - it used to record without any limit. */
  function teardownRec(rec) {
    clearTimeout(rec.timer);
    rec.recorder.ondataavailable = null;
    rec.recorder.onstop = null;                    // nothing is uploaded
    try { if (rec.recorder.state !== 'inactive') rec.recorder.stop(); } catch { /* stopped */ }
    rec.stream.getTracks().forEach((t) => t.stop());
    rec.chunks = [];
    rec.abort?.abort();
    if (pttRec === rec) pttRec = null;
  }

  function startRecorderPtt(stream, local) {
    const rec = { stream, recorder: new MediaRecorder(stream), chunks: [], budget: new RecorderBudget(),
                  timer: 0, abort: null, turn: null, local };
    rec.turn = ptt.open(() => teardownRec(rec));
    rec.turn.state = 'recording';
    pttRec = rec;
    rec.recorder.ondataavailable = (e) => {
      if (!e.data.size || !ptt.live(rec.turn) || rec.budget.exceeded(performance.now())) return;
      rec.chunks.push(e.data);
      if (rec.budget.add(e.data.size, performance.now())) stopRecorderPtt(rec, true);
    };
    rec.recorder.onstop = () => finishRecorderPtt(rec);
    rec.budget.start(performance.now());
    rec.recorder.start(1000);                      // 1 s slices: the byte budget is enforced WHILE recording
    rec.timer = setTimeout(() => stopRecorderPtt(rec, true), rec.budget.remainingMs(performance.now()));
  }

  /** Release the mic of the recorder turn (click, or its deadline / byte budget). It stays in the ledger. */
  function stopRecorderPtt(rec, limit = false) {
    if (pttRec === rec) pttRec = null;
    clearTimeout(rec.timer);
    btnMic.classList.remove('active');
    if (ptt.live(rec.turn)) {
      rec.turn.state = 'transcribing';
      showSubtitle('stt', limit ? 'Two-minute limit reached — transcribing…' : 'Transcribing…', 6.0);
    }
    try { if (rec.recorder.state !== 'inactive') rec.recorder.stop(); } catch { /* stopped */ }
  }

  async function finishRecorderPtt(rec) {
    rec.stream.getTracks().forEach((t) => t.stop());
    if (!ptt.live(rec.turn)) return;
    try {
      const blob = new Blob(rec.chunks, { type: rec.recorder.mimeType || 'audio/webm' });
      rec.chunks = [];
      const fd = new FormData();
      fd.append('audio', blob, 'mic.webm');
      rec.abort = new AbortController();           // cancelPtt() aborts the upload with the turn
      const url = rec.local ? '/api/stt?mode=parakeet' : '/api/stt';
      const r = await (await fetch(url, { method: 'POST', body: fd, signal: rec.abort.signal })).json();
      await dispatchTranscript(rec.turn, r);       // (no-op if a call took the mic while it was transcribing)
    } catch (err) {
      failTurn(rec.turn, err?.message || 'Transcription failed.');
    }
  }

  function interruptSpeech() {
    audioEl.pause();
    pcmVoice.stop();
    if (!store.fishCall.connected) btnInterrupt.hidden = true;
    return fetch('/api/interrupt', { method: 'POST' });
  }

  btnInterrupt.addEventListener('click', async () => {
    if (store.fishCall.connected) store.fishCall.interrupt();
    await interruptSpeech();
  });

  const chatForm = document.getElementById('chat-form');
  const chatInput = document.getElementById('chat-input');
  chatForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const message = chatInput.value.trim();
    if (!message) return;
    chatInput.value = '';
    pcmVoice.context();
    await sendChatText(message);
  });

  updateStatus();

  // Deep link: /#settings or /#settings/<tab> opens the Settings modal (handy for Stream Deck / bookmarks).
  const openFromHash = () => {
    const m = location.hash.match(/^#settings(?:\/(\w+))?/);
    if (m) openSettings(m[1]);
    else if (location.hash === '#emotes') openEmotes();
  };
  window.addEventListener('hashchange', openFromHash);
  openFromHash();
}

boot();
