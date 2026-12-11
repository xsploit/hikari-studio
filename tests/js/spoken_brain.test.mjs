import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';

const ui = readFileSync(new URL('../../web/js/ui.js', import.meta.url), 'utf8').replaceAll('export ', '');
const panel = readFileSync(new URL('../../web/js/panels/spoken_brain.js', import.meta.url), 'utf8')
  .replace(/^import .*\r?\n/gm, '').replace('export function', 'function');

const voice = readFileSync(new URL('../../web/js/panels/voice_design.js', import.meta.url), 'utf8')
  .replace(/^import .*\r?\n/gm, '').replaceAll('export ', '');

function fixture(config, status, saveEndpoint) {
  class Node {
    constructor(tagName) {
      this.tagName = tagName;
      this.attrs = {};
      this.children = [];
      this.textContent = '';
      this.events = {};
      this.isConnected = true;
    }
    setAttribute(key, value) { this.attrs[key] = value; this[key] = value; }
    appendChild(node) { this.children.push(node); }
    replaceChildren(...children) { this.children = children; }
    addEventListener(name, fn) { this.events[name] = fn; }
  }
  const patches = [];
  const urls = [];
  const store = {
    config: { ai: config },
    patch(section, values) { patches.push(values); Object.assign(this.config[section], values); },
    rerenderPanel() {},
  };
  const helper = '\nconst jsonFetch = (() => {\n' + voice + '\nreturn jsonFetch;\n})();';
  const render = runInNewContext(ui + helper + '\n(() => {\n' + panel + '\nreturn renderSpokenBrain;\n})()', {
    document: { createElement: (tag) => new Node(tag) },
    fetch: async (url, options) => {
      urls.push(url);
      assert.equal(options.cache, 'no-store');
      if (url === '/api/config') {
        assert.equal(options.method, 'POST');
        const result = await saveEndpoint(JSON.parse(options.body));
        return { ok: true, json: async () => result };
      }
      assert.equal(url, '/api/state?view=spoken-brain');
      return { ok: true, json: async () => ({ brain: { textRoute: status } }) };
    },
    setTimeout, clearTimeout,
  });
  const root = render(store);
  const walk = (node) => [node, ...node.children.flatMap(walk)];
  return { patches, urls, nodes: () => walk(root), text: () => walk(root).map((node) => node.textContent).join('\n') };
}

test('hosted brain shows every hosted lane without calling Basalt', () => {
  const view = fixture({ spokenTextRoute: 'hosted' });
  assert.match(view.text(), /Brain/);
  assert.match(view.text(), /Basalt \(local Qwen4\)/);
  for (const lane of ['Chat', 'Twitch', 'Game commentary']) {
    assert.ok(view.text().includes(`${lane}\nHosted gateway`));
  }
  assert.deepEqual(view.urls, []);
});

test('Basalt health, discovered models and lane metrics render in the existing controls', async () => {
  const baseUrl = 'http://127.0.0.1:18304/v1';
  const view = fixture({
    spokenTextRoute: 'local', localTextBaseUrl: baseUrl, localTextModel: 'Qwen4',
    localTextLanes: ['chat', 'commentary'], localSessionPrefix: 'test',
  }, {
    selected: 'local', baseUrl,
    basalt: {
      state: 'ready', loadedModel: 'Qwen4', contextTokens: 8192, activeSlots: 1, slotCount: 2,
      lastRequest: { decodeTps: 25, ttftSec: 0.35, cachedTokens: 50, promptTokens: 100 },
      models: [{ id: 'Qwen4', loaded: true }, { id: 'Qwen4-alt', loaded: false }],
    },
    laneStatus: {
      chat: { route: 'local', session: 'test-chat' },
      twitch: { route: 'hosted', session: 'test-twitch', reason: 'lane_off' },
      commentary: { route: 'hosted_fallback', session: 'test-commentary', reason: 'paused' },
    },
    last: { chat: { ok: true, model: 'Qwen4', session: 'test-chat', firstTextMs: 400 } },
  });
  const refresh = view.nodes().find((node) => node.textContent === 'Refresh Basalt status');
  assert.match(view.text(), /Checking… · Basalt session test-chat/);
  await refresh.events.click();
  assert.deepEqual(view.urls, ['/api/state?view=spoken-brain']);
  assert.match(view.text(), /Ready/);
  assert.match(view.text(), /Loaded model Qwen4/);
  assert.match(view.text(), /1\/2 slots active/);
  assert.match(view.text(), /350 ms last first token/);
  assert.match(view.text(), /50 of 100 prompt tokens reused \(50%\)/);
  assert.match(view.text(), /Basalt · Basalt session test-chat.*400 ms first text/);
  assert.match(view.text(), /Hosted gateway · Basalt session test-twitch/);
  assert.match(view.text(), /Hosted fallback · Basalt session test-commentary · paused/);
  const list = view.nodes().find((node) => node.tagName === 'datalist');
  const input = view.nodes().find((node) => node.attrs['aria-label'] === 'Local text model');
  assert.equal(input.attrs.list, list.id);
  assert.deepEqual(list.children.map((option) => option.value), ['Qwen4', 'Qwen4-alt']);
  input.events.change({ target: { value: '  manually entered  ' } });
  assert.equal(view.patches.at(-1).localTextModel, 'manually entered');
  await refresh.events.click();
  const twitch = view.nodes().find((node) => node.attrs['aria-label'] === 'Use Basalt for Twitch');
  twitch.events.change({ target: { checked: true } });
  assert.ok(view.patches.at(-1).localTextLanes.includes('twitch'));
  await refresh.events.click();
});

test('a rejected endpoint is corrected from the server acknowledgement before probing', async () => {
  const previous = 'http://127.0.0.1:18000/v1';
  const invalid = 'http://192.168.1.5:18304/v1';
  const baseUrl = 'http://127.0.0.1:18304/v1';
  const config = { spokenTextRoute: 'local', localTextBaseUrl: previous };
  let acknowledge;
  const ack = new Promise((resolve) => { acknowledge = resolve; });
  const view = fixture(config, {
    selected: 'local', baseUrl, basalt: { state: 'ready' },
    laneStatus: { chat: { route: 'local', session: 'hikari-chat' } },
  }, (body) => {
    assert.deepEqual(body, { ai: { localTextBaseUrl: invalid }, save: false });
    return ack;
  });
  const input = view.nodes().find((node) => node.attrs['aria-label'] === 'Local text endpoint');
  const refresh = view.nodes().find((node) => node.textContent === 'Refresh Basalt status');
  input.value = invalid;
  const saving = input.events.change({ target: input });
  await refresh.events.click();
  assert.deepEqual(view.urls, ['/api/config']);
  acknowledge({ config: { ai: { localTextBaseUrl: baseUrl } } });
  await saving;
  assert.deepEqual(view.urls, ['/api/config', '/api/state?view=spoken-brain']);
  assert.equal(input.value, baseUrl);
  assert.equal(config.localTextBaseUrl, baseUrl);
  assert.ok(view.text().includes(`Invalid loopback URL — using ${baseUrl}`));
  assert.match(view.text(), /Ready/);
  assert.match(view.text(), /Basalt · Basalt session hikari-chat/);
  assert.doesNotMatch(view.text(), /Settings are syncing/);
});
