import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';

const ui = readFileSync(new URL('../../web/js/ui.js', import.meta.url), 'utf8').replaceAll('export ', '');
const panel = readFileSync(new URL('../../web/js/panels/studio_mode.js', import.meta.url), 'utf8')
  .replace(/^import .*\r?\n/gm, '').replaceAll('export ', '');
const voice = readFileSync(new URL('../../web/js/panels/voice_design.js', import.meta.url), 'utf8')
  .replace(/^import .*\r?\n/gm, '').replaceAll('export ', '');

function fixture(config, saveEndpoint = null) {
  class Node {
    constructor(tagName) {
      this.tagName = tagName;
      this.attrs = {};
      this.children = [];
      this.textContent = '';
      this.className = '';
      this.events = {};
    }
    setAttribute(key, value) { this.attrs[key] = value; }
    appendChild(node) { this.children.push(node); }
    replaceChildren(...children) { this.children = children; }
    addEventListener(name, fn) { this.events[name] = fn; }
  }
  const posts = [];
  const store = { config, rerenderPanel() { throw new Error('the mode picker updates in place'); } };
  const helper = '\nconst jsonFetch = (() => {\n' + voice + '\nreturn jsonFetch;\n})();';
  const render = runInNewContext(ui + helper + '\n(() => {\n' + panel + '\nreturn renderStudioMode;\n})()', {
    document: { createElement: (tag) => new Node(tag) },
    localStorage: { getItem: () => null, setItem() {} },
    fetch: async (url, options) => {
      assert.equal(url, '/api/config');
      assert.equal(options.method, 'POST');
      assert.equal(options.cache, 'no-store');
      const body = JSON.parse(options.body);
      posts.push(body);
      const { status, result } = await saveEndpoint(body);
      return { ok: status === 200, status, json: async () => result };
    },
  });
  const root = render(store);
  const walk = (node) => [node, ...node.children.flatMap(walk)];
  const nodes = () => walk(root);
  return {
    store, posts, nodes,
    text: () => nodes().map((node) => node.textContent).join('\n'),
    buttons: () => nodes().filter((node) => node.tagName === 'button'),
    button: (label) => nodes().find((node) => node.tagName === 'button' && node.textContent === label),
    indicator: () => nodes().find((node) => node.attrs.role === 'status'),
    badge: () => nodes().find((node) => node.tagName === 'span' && /vis-badge/.test(node.className)),
  };
}

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
const ok = (mode) => ({ status: 200, result: { ok: true, config: { studio: { mode } } } });

test('offers Personal / Stream / Auto and shows the configured mode without a request', () => {
  const view = fixture({ studio: { mode: 'personal' } });
  assert.deepEqual(view.buttons().map((b) => b.textContent), ['Personal', 'Stream', 'Auto']);
  assert.equal(view.button('Personal').attrs['aria-pressed'], 'true');
  assert.equal(view.button('Stream').attrs['aria-pressed'], 'false');
  assert.equal(view.badge().textContent, 'Personal');
  assert.match(view.indicator().textContent, /^Personal mode is on\./);
  assert.match(view.indicator().textContent, /Twitch replies and the narrator stay silent/);
  assert.equal(view.indicator().attrs['aria-live'], 'polite');
  assert.deepEqual(view.posts, []);
});

test('a missing or unknown mode reads as Auto', () => {
  for (const config of [{}, { studio: {} }, { studio: { mode: 'toString' } }, { studio: { mode: 'party' } }]) {
    const view = fixture(config);
    assert.equal(view.button('Auto').attrs['aria-pressed'], 'true');
    assert.match(view.indicator().textContent, /^Auto mode is on\. Her replies to you stay private\./);
  }
});

test('picking Stream posts the studio mode and shows what the server confirmed', async () => {
  const view = fixture({ studio: { mode: 'auto' } },
    async () => ok('stream'));
  view.button('Stream').events.click();
  assert.match(view.indicator().textContent, /^Switching to Stream/);
  await settle();
  assert.deepEqual(view.posts, [{ studio: { mode: 'stream' } }]);
  assert.equal(view.store.config.studio.mode, 'stream');
  assert.equal(view.button('Stream').attrs['aria-pressed'], 'true');
  assert.equal(view.button('Auto').attrs['aria-pressed'], 'false');
  assert.equal(view.badge().textContent, 'Stream');
  assert.match(view.badge().className, /\bon\b/);
  assert.match(view.indicator().textContent, /^Stream mode is on\. Her replies to you go out on stream/);
  assert.match(view.indicator().textContent, /Calls stay private\./);   // Fish calls are not routed on air yet
});

test('the indicator follows the server, not the button pressed', async () => {
  const view = fixture({ studio: { mode: 'stream' } },
    async () => ok('auto'));
  view.button('Personal').events.click();
  await settle();
  assert.deepEqual(view.posts, [{ studio: { mode: 'personal' } }]);
  assert.equal(view.store.config.studio.mode, 'auto');
  assert.equal(view.button('Auto').attrs['aria-pressed'], 'true');
  assert.equal(view.button('Personal').attrs['aria-pressed'], 'false');
  assert.equal(view.badge().textContent, 'Auto');
  assert.doesNotMatch(view.badge().className, /\bon\b/);
  assert.match(view.indicator().textContent, /^Auto mode is on\. Her replies to you stay private\./);
  assert.doesNotMatch(view.indicator().textContent, /Calls stay private/);
});

test('a failed switch keeps the previous mode and says why', async () => {
  const view = fixture({ studio: { mode: 'personal' } },
    async () => ({ status: 500, result: { ok: false, error: 'Settings could not be saved.' } }));
  view.button('Stream').events.click();
  await settle();
  assert.equal(view.store.config.studio.mode, 'personal');
  assert.equal(view.button('Personal').attrs['aria-pressed'], 'true');
  assert.equal(view.badge().textContent, 'Personal');
  assert.match(view.indicator().textContent, /^Could not switch to Stream: Settings could not be saved\. Personal mode is on\./);
});

test('picking the current mode, or picking again while a switch is saving, sends nothing extra', async () => {
  let release;
  const view = fixture({ studio: { mode: 'auto' } },
    () => new Promise((resolve) => { release = () => resolve(ok('stream')); }));
  view.button('Auto').events.click();
  await settle();
  assert.deepEqual(view.posts, []);
  view.button('Stream').events.click();
  view.button('Personal').events.click();
  await settle();
  assert.deepEqual(view.posts, [{ studio: { mode: 'stream' } }]);
  release();
  await settle();
  assert.equal(view.store.config.studio.mode, 'stream');
});

test('the Voice & Brain panel shows the mode picker right before the Twitch settings', () => {
  const src = readFileSync(new URL('../../web/js/panels/ai_panel.js', import.meta.url), 'utf8');
  assert.match(src, /^import \{ renderStudioMode \} from '\.\/studio_mode\.js';$/m);
  const at = src.indexOf('renderStudioMode(store),');
  assert.ok(at > 0 && at < src.indexOf("group('Twitch Chat'"));
  assert.ok(src.indexOf("group('Twitch Chat'") < src.indexOf('narratorGroup(store),'));
});
