import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';

const source = readFileSync(new URL('../../web/js/stage.js', import.meta.url), 'utf8');

function fixture() {
  const document = { hidden: false };
  const raf = new Map();
  const fallbacks = new Map();
  let id = 0;
  const { AvatarGLRenderer, ProceduralRoomRenderer } = runInNewContext(
    source.replaceAll('export class ', 'class ') + '\n({ AvatarGLRenderer, ProceduralRoomRenderer })',
    {
      document,
      window: { innerWidth: 1280, innerHeight: 720 },
      performance: { now: () => 16 },
      requestAnimationFrame: fn => { raf.set(++id, fn); return id; },
      cancelAnimationFrame: key => raf.delete(key),
      setTimeout: fn => { fallbacks.set(++id, fn); return id; },
      clearTimeout: key => fallbacks.delete(key),
    },
  );
  const drawn = [];
  const closed = [];
  const renderer = Object.assign(Object.create(AvatarGLRenderer.prototype), {
    _readyQueue: [],
    _decodeGen: 0,
    _drawTimes: [],
    stats: { received: 0, drawn: 0, superseded: 0, failed: 0 },
    _drawPair: pair => drawn.push(pair.name),
  });
  function queue(name) {
    renderer.stats.received++;
    renderer._setReady({
      name,
      bmRgb: { close: () => closed.push(name + ' rgb') },
      bmA: { close: () => closed.push(name + ' alpha') },
    });
  }
  return { document, raf, fallbacks, renderer, drawn, closed, queue, ProceduralRoomRenderer };
}

test('normal VSync preserves a two-frame burst across successive presents', () => {
  const f = fixture();
  f.queue('older');
  f.queue('newer');
  assert.equal(f.raf.size, 1);
  f.raf.values().next().value();
  assert.deepEqual(f.drawn, ['older']);
  f.raf.values().next().value();
  assert.deepEqual(f.drawn, ['older', 'newer']);
  assert.equal(f.fallbacks.size, 0);
});

test('a stalled VSync presents the newest pair and releases both pairs', () => {
  const f = fixture();
  f.queue('older');
  f.queue('newer');
  f.fallbacks.values().next().value();
  assert.deepEqual(f.drawn, ['newer']);
  assert.deepEqual(f.closed, ['older rgb', 'older alpha', 'newer rgb', 'newer alpha']);
  assert.equal(f.renderer.stats.superseded, 1);
  assert.equal(f.raf.size + f.fallbacks.size, 0);
});

test('a tab hidden before visibilitychange releases pending pairs without presenting them', () => {
  const f = fixture();
  f.queue('older');
  f.queue('newer');
  f.document.hidden = true;
  f.fallbacks.values().next().value();
  assert.deepEqual(f.drawn, []);
  assert.equal(f.closed.length, 4);
  assert.equal(f.renderer.stats.superseded, 2);
  assert.equal(f.renderer._decodeGen, 1);
  assert.equal(f.raf.size + f.fallbacks.size, 0);
});

test('a model change invalidates a decode already in flight', async () => {
  const f = fixture();
  let finishDecode;
  f.renderer._decodePair = () => new Promise(resolve => { finishDecode = resolve; });
  const packet = new Uint8Array([0, 0, 0, 1, 1, 2]);
  f.renderer._queued = { arrayBuf: packet.buffer };
  f.renderer.stats.received++;
  const pending = f.renderer._decodeNext();
  f.renderer.dropPending();
  finishDecode([{ close: () => f.closed.push('rgb') }, { close: () => f.closed.push('alpha') }]);
  await pending;
  assert.deepEqual(f.closed, ['rgb', 'alpha']);
  assert.equal(f.renderer.stats.superseded, 1);
  assert.equal(f.raf.size + f.fallbacks.size, 0);
});

test('native preview pause releases queued images and GPU backing before restoring full size', async () => {
  const f = fixture();
  const uploads = [];
  const renderer = f.renderer;
  renderer.canvas = {};
  renderer.gl = {
    bindTexture() {},
    viewport() {},
    texImage2D(...args) { uploads.push(args.slice(3, 5)); },
  };
  f.queue('queued');
  renderer.setPaused(true);
  await renderer.drawPacket(new ArrayBuffer(0), {});
  assert.equal(renderer.stats.received, 1);
  assert.deepEqual(uploads, [[1, 1], [1, 1]]);
  assert.deepEqual(renderer.canvas, { width: 1, height: 1 });
  assert.deepEqual(f.closed, ['queued rgb', 'queued alpha']);
  assert.equal(f.raf.size + f.fallbacks.size, 0);
  renderer.setPaused(false);
  assert.deepEqual(renderer.canvas, { width: 1280, height: 720 });
});

test('a static chroma room paints once, and repaints after resize or a room change', () => {
  const f = fixture();
  const paints = [];
  const room = Object.assign(Object.create(f.ProceduralRoomRenderer.prototype), {
    canvas: { style: { filter: 'blur(1.5px)' } },
    ctx: {
      fillRect: () => paints.push('chroma'),
      clearRect: () => paints.push('transparent'),
    },
    customImg: {},
  });
  const chroma = { room: 'chroma_green' };
  room.resize();
  room.render(0, chroma, 0, 0);
  assert.equal(room.canvas.style.filter, 'none');
  room.render(1, chroma, 0, 0);
  room.resize();
  room.render(2, chroma, 0, 0);
  room.render(3, { room: 'transparent' }, 0, 0);
  room.render(4, chroma, 0, 0);
  assert.deepEqual(paints, ['chroma', 'chroma', 'transparent', 'chroma']);
});
