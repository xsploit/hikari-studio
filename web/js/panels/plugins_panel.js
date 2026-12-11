/** ADVANCED — drop-in plugins, automation webhook test, live hook telemetry. */
import { btn, el, group, noteRow, row, selectRow, slider, switchEl, textIn } from '../ui.js';

const postPlugins = async (body) => (await fetch('/api/plugins', {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
})).json();

export function renderPluginsPanel(store) {
  const plugins = store.plugins || [];

  const pluginRows = plugins.flatMap((p) => {
    const head = row({
      title: `${p.name}`, desc: p.description,
      cls: 'plugin-row',
      control: [
        el('span', { class: 'badge', text: `v${p.version}` }),
        switchEl({
          checked: p.enabled, label: p.name,
          onChange: async (on) => {
            const r = await postPlugins({ id: p.id, enabled: on });
            if (r.ok) { store.plugins = r.plugins; store.hooks = r.hooks; store.rerenderPanel(); }
          },
        }),
      ],
    });
    if (!p.enabled) return [head];
    const update = async (settings, refresh = false) => {
      const r = await postPlugins({ id: p.id, settings });
      if (!r.ok) return;
      store.plugins = r.plugins;
      store.hooks = r.hooks;
      if (refresh) store.rerenderPanel();
    };
    if (p.id === 'etlegacy_game') {
      const {
        controller, gameModel, decisionIntervalSec, keepServerFull,
        tacticalReevalEnabled = true, playstyle = 'auto',
        entertainEnabled = false, entertainMinIntervalSec = 38,
        commentaryFishModel = 's3-pro-free',
        entertainAudienceMode = 'auto', entertainMinViewers = 4,
        entertainTestOverrideMinutes = 20,
        viewerHintsEnabled = true, gameVisionEnabled = false,
        viewerChatHelpEnabled = false, viewerChatReminderMinutes = 15, viewerChatReminderMinLines = 3,
      } = p.settings;
      return [
        head,
        selectRow({
          label: 'Game controller', value: controller,
          items: [['observe', 'Observe only'], ['decider', 'Perplexity Decider'], ['schema', 'Chat model (JSON Schema)']],
          onChange: (value) => update({ controller: value }, true),
        }),
        ...(controller === 'observe' ? [] : [
          row({
            title: 'Game model',
            desc: controller === 'schema' ? 'Leave blank to use your Studio chat model.' : 'Leave blank to use Decider Flash v1.3.',
            control: textIn({ value: gameModel, maxLength: 120, 'aria-label': 'Game model',
              onchange: (event) => update({ gameModel: event.target.value.trim() }) }),
          }),
          row({
            title: 'Minimum time between decisions',
            desc: 'Normal cooldown between Decider calls (10–90s); capped at 6 calls/min.',
            control: textIn({ type: 'number', value: decisionIntervalSec, min: 10, max: 90, step: 1,
              'aria-label': 'Seconds between game decisions',
              onchange: (event) => update({ decisionIntervalSec: Number(event.target.value) }, true) }),
          }),
          row({
            title: 'Fast tactical reevaluation',
            desc: 'Re-evaluate faster (min 8s) on actionable changes like respawn, repeated sector deaths, blocked objective, or newly legal opportunities (e.g. tank turret).',
            control: switchEl({ checked: Boolean(tacticalReevalEnabled), label: 'Fast tactical reevaluation',
              onChange: (value) => update({ tacticalReevalEnabled: value }) }),
          }),
        ]),
        selectRow({
          label: 'Hikari playstyle', value: playstyle,
          items: [
            ['auto', 'Mood-driven (her mood from chat, her own lines and the match)'],
            ['careful', 'Careful (heals first below 75% health)'],
            ['normal', 'Normal (heals first below 50% health)'],
            ['aggressive', 'Aggressive (never stops for health)'],
          ],
          onChange: (value) => update({ playstyle: value }),
        }),
        row({
          title: 'Fill open slots with bots',
          control: switchEl({ checked: keepServerFull, label: 'Fill open slots with bots',
            onChange: (value) => update({ keepServerFull: value }) }),
        }),
        row({
          title: 'Entertain mode (live commentary)',
          desc: 'Event-gated reactions in Hikari’s exact persona and Fish voice; never touches viewer memory.',
          control: switchEl({ checked: Boolean(entertainEnabled), label: 'Entertain mode',
            onChange: (value) => update({ entertainEnabled: value }, true) }),
        }),
        ...(entertainEnabled ? [
          row({
            title: 'Minimum time between commentary',
            desc: 'Seconds between event-gated reactions (30–120s).',
            control: textIn({ type: 'number', value: entertainMinIntervalSec, min: 30, max: 120, step: 1,
              'aria-label': 'Seconds between commentary',
              onchange: (event) => update({ entertainMinIntervalSec: Number(event.target.value) }, true) }),
          }),
          row({
            title: 'Commentary Fish voice model',
            desc: 'Per-call override for game narration only (default s3-pro-free; blank uses Studio Drama 3).',
            control: textIn({ value: commentaryFishModel, maxLength: 64,
              'aria-label': 'Commentary Fish voice model',
              onchange: (event) => update({ commentaryFishModel: event.target.value.trim() }) }),
          }),
          selectRow({
            label: 'Commentary audience gate',
            value: entertainAudienceMode,
            items: [
              ['auto', 'Auto (Helix concurrent viewer threshold)'],
              ['test_override', 'Manual test override (1-viewer live test — requires OBS live)'],
            ],
            onChange: (value) => update({ entertainAudienceMode: value }, true),
          }),
          ...(entertainAudienceMode === 'auto' ? [
            row({
              title: 'Minimum concurrent viewers (Helix)',
              desc: 'Official Twitch Helix viewer_count (excludes chat-only bots). Suppresses autonomous commentary if offline, missing, stale, or below threshold; direct tagged replies stay active.',
              control: textIn({ type: 'number', value: entertainMinViewers, min: 1, max: 10000, step: 1,
                'aria-label': 'Minimum concurrent viewers',
                onchange: (event) => update({ entertainMinViewers: Number(event.target.value) }, true) }),
            }),
          ] : [
            row({
              title: 'Test override timeout (minutes)',
              desc: 'Auto-reverts to Auto (4 viewers) after this many minutes even across temporary OBS reconnects; 0 disables auto-expiry.',
              control: textIn({ type: 'number', value: entertainTestOverrideMinutes, min: 0, max: 180, step: 1,
                'aria-label': 'Test override timeout in minutes',
                onchange: (event) => update({ entertainTestOverrideMinutes: Number(event.target.value) }, true) }),
            }),
          ]),
        ] : []),
        row({
          title: 'Twitch viewer game hints',
          desc: 'Treat !go votes and approved tagged suggestions as input to Hikari’s next game decision.',
          control: switchEl({ checked: Boolean(viewerHintsEnabled), label: 'Twitch viewer game hints',
            onChange: (value) => update({ viewerHintsEnabled: value, ...(value ? {} : { viewerChatHelpEnabled: false }) }, true) }),
        }),
        ...(viewerHintsEnabled ? [
          row({
            title: 'Twitch command help',
            desc: 'Answer !hikari and !options in chat. Use a Twitch IRC token with chat:edit to post replies.',
            control: switchEl({ checked: Boolean(viewerChatHelpEnabled), label: 'Twitch command help',
              onChange: (value) => update({ viewerChatHelpEnabled: value }, true) }),
          }),
          ...(viewerChatHelpEnabled ? [
            row({
              title: 'Command reminder interval',
              desc: 'Remind active chat how to vote while options are available. Set to 0 to turn reminders off.',
              control: textIn({ type: 'number', value: viewerChatReminderMinutes, min: 0, max: 120, step: 5,
                'aria-label': 'Minutes between Twitch command reminders',
                onchange: (event) => update({ viewerChatReminderMinutes: Number(event.target.value) }, true) }),
            }),
            row({
              title: 'Chat messages before a reminder',
              control: textIn({ type: 'number', value: viewerChatReminderMinLines, min: 1, max: 100, step: 1,
                'aria-label': 'Minimum chat messages before a Twitch command reminder',
                onchange: (event) => update({ viewerChatReminderMinLines: Number(event.target.value) }, true) }),
            }),
          ] : []),
        ] : []),
        row({
          title: 'Gameplay vision (OBS "ET Legacy - Game")',
          desc: 'Optional low-res source screenshot on ambiguous events only; never captures desktop.',
          control: switchEl({ checked: Boolean(gameVisionEnabled), label: 'Gameplay vision',
            onChange: (value) => update({ gameVisionEnabled: value }) }),
        }),
      ];
    }
    const settings = Object.entries(p.settings || {}).map(([k, v]) => {
      if (typeof v === 'boolean') {
        return row({
          title: k, cls: 'nested',
          control: switchEl({
            checked: v, label: k,
            onChange: async (nv) => {
              const r = await postPlugins({ id: p.id, settings: { [k]: nv } });
              if (r.ok) { store.plugins = r.plugins; store.hooks = r.hooks; }
            },
          }),
        });
      }
      if (typeof v === 'number') {
        const s = slider({
          label: k, min: 0, max: Math.max(2, v * 3), step: 0.02, value: v,
          onInput: (nv) => { postPlugins({ id: p.id, settings: { [k]: nv } }); },
        });
        s.classList.add('nested');
        return s;
      }
      return null;
    }).filter(Boolean);
    return [head, ...settings];
  });

  const hookRows = Object.entries(store.hooks || {}).map(([name, entries]) =>
    row({ title: name, desc: entries.map((e) => `${e.plugin} · ${e.lastMs}ms`).join(', '), cls: 'mono-title' }));

  const triggerTest = (payload) => fetch('/api/hook/trigger', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
  });

  const enabledCount = plugins.filter((p) => p.enabled).length;
  return [
    group('Plugins', pluginRows.length ? pluginRows : [noteRow('No plugins found in plugins/*.py.')],
      { desc: `${enabledCount} of ${plugins.length} enabled · drop-in plugins/*.py` }),
    group('Automation', [
      row({
        title: 'Webhook test', desc: 'POST /api/hook/trigger — for OBS, Stream Deck, bots and agents',
        control: [
          btn('Wave', () => triggerTest({ action: 'wave' })),
          btn('Cheer', () => triggerTest({ action: 'cheer' })),
          btn('Neon look', () => triggerTest({ action: 'shader_preset', value: 'midnight_neon' })),
        ],
      }),
      ...(hookRows.length ? hookRows : [noteRow('No hooks active.')]),
    ], { desc: 'Live hook registry telemetry' }),
  ];
}
