// Acceptance suite for famulus-reminders: the module end to end, through a fake chat (#345).
// Run by check.sh with REMINDERS_DIST pointing at the built package (`dist/`). The clock and the timers are mocked,
// so "within 30 seconds" is checked without waiting; only the file I/O runs for real.
import { test, beforeEach, afterEach, mock } from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const dist = process.env.REMINDERS_DIST;
const entry = await import(pathToFileURL(path.join(dist, 'index.js')).href);
const MODULE = entry.MODULE ?? entry.default?.MODULE;

const START = Date.parse('2026-12-17T16:00:00Z'); // 17:00 in Rome
const MIN = 60_000;

let file;
let running = [];

beforeEach(() => {
  mock.timers.enable({ apis: ['Date', 'setInterval', 'setTimeout'], now: START });
  file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'reminders-mod-')), 'reminders.json');
});

afterEach(() => {
  for (const m of running) {
    try { m.teardown?.(); } catch { /* a broken teardown is not this test's subject */ }
  }
  running = [];
  mock.timers.reset();
});

// The real event loop keeps turning (setImmediate is not mocked), so pending file writes complete.
const turn = () => new Promise((r) => setImmediate(r));
async function until(pred, what) {
  for (let i = 0; i < 5000; i++) {
    if (pred()) return;
    await turn();
  }
  assert.fail(`timed out waiting for ${what}`);
}

function fakeChat() {
  const chat = { sent: [], attempts: 0, ok: true };
  chat.notify = async (text) => {
    chat.attempts++;
    if (!chat.ok) return false;
    chat.sent.push(String(text));
    return true;
  };
  return chat;
}

async function start(chat = fakeChat()) {
  const m = new MODULE.constructor();
  const events = new EventEmitter();
  const config = { reminders: { file, timezone: 'Europe/Rome' } };
  const ctx = { config, modules: new Map([['chat', chat]]), events, tasks: null, agent: null,
    runPipeline: async () => ({}) };
  await m.setup(config, ctx);
  running.push(m);
  const say = async (text, fromOwner = true) => {
    const n = chat.sent.length;
    events.emit('chat.message', { text, from: fromOwner ? 'owner' : 'someone', fromOwner });
    return n;
  };
  // Sends a message and returns the one reply it produced.
  const ask = async (text) => {
    const n = await say(text);
    await until(() => chat.sent.length > n, `a reply to "${text}"`);
    for (let i = 0; i < 50; i++) await turn();
    assert.equal(chat.sent.length, n + 1, `exactly one reply to "${text}"`);
    return chat.sent[n];
  };
  return { m, chat, say, ask };
}

// Advances the mocked clock one second at a time, letting each timer's async work run.
async function advance(ms) {
  for (let t = 0; t < ms; t += 1000) {
    mock.timers.tick(1000);
    for (let i = 0; i < 20; i++) await turn();
  }
}

const pending = (m) => Number((String(m.getHealthStatus()?.message ?? '').match(/\d+/) ?? [NaN])[0]);
const numberIn = (reply) => Number((reply.match(/(?:promemoria|reminder)\D{0,3}(\d+)/i) ?? [])[1]);

test('Italian reminder: one Italian confirmation with the time and the text', async () => {
  const { ask } = await start();
  const r = await ask('ricordami tra 10 minuti di chiamare Marco');
  assert.match(r, /promemoria/i);
  assert.match(r, /17:10/);
  assert.match(r, /chiamare Marco/);
});

test('English reminder: an English confirmation', async () => {
  const { ask } = await start();
  const r = await ask('remind me in 2 hours to water the plants');
  assert.match(r, /reminder/i);
  assert.doesNotMatch(r, /promemoria/i);
  assert.match(r, /19:00/);
  assert.match(r, /water the plants/);
});

test('a reminder from someone else is ignored: no reply, nothing stored', async () => {
  const { m, chat, say, ask } = await start();
  await say('ricordami tra 10 minuti di x', false);
  await ask('remind me in 5 minutes to probe'); // ordering probe: its reply must be the only one
  assert.equal(chat.sent.length, 1);
  assert.equal(pending(m), 1);
});

test('an ordinary message from the owner gets no reply', async () => {
  const { chat, say, ask } = await start();
  await say('ciao come stai');
  await say('in the morning I will call');
  const r = await ask('remind me in 5 minutes to probe');
  assert.match(r, /probe/);
  assert.equal(chat.sent.length, 1);
});

test('a reminder that cannot be understood gets one help line and stores nothing', async () => {
  const { m, ask } = await start();
  const r = await ask('ricordami domenica di andare al mare');
  assert.ok(r.length > 0);
  assert.equal(pending(m), 0);
});

test('the list answers in the language of the request', async () => {
  const { ask } = await start();
  await ask('ricordami tra 10 minuti di uno');
  await ask('remind me in 20 minutes to two');
  const en = await ask('reminders');
  assert.match(en, /1/);
  assert.match(en, /2/);
  assert.doesNotMatch(en, /promemoria|nessun/i);
  const it = await ask('promemoria');
  assert.doesNotMatch(it, /pending|reminders/i);
});

test('the number in a confirmation is the one that cancels that reminder', async () => {
  const { m, chat, ask } = await start();
  await ask('ricordami tra 30 minuti di prima');
  const r = await ask('ricordami tra 10 minuti di seconda');
  const n = numberIn(r);
  assert.ok(Number.isInteger(n), `a number in "${r}"`);
  await ask(`annulla promemoria ${n}`);
  assert.equal(pending(m), 1);
  await advance(35 * MIN);
  const due = chat.sent.filter((s) => s.includes('⏰') && /prima|seconda/.test(s) && !/fissato|set for/i.test(s));
  assert.ok(due.some((s) => s.includes('prima')), 'the other reminder still goes out');
  assert.ok(!due.some((s) => s.includes('seconda')), 'the cancelled one does not');
});

test('a due reminder goes out within 30 seconds and leaves the list', async () => {
  const { m, chat, ask } = await start();
  await ask('ricordami tra 1 minuto di bere');
  await advance(MIN + 30_000);
  assert.ok(chat.sent.some((s) => s.startsWith('⏰') && s.includes('bere') && !/fissato/i.test(s)));
  assert.equal(pending(m), 0);
});

test('a failed notify keeps the reminder and it goes out on a later check', async () => {
  const { chat, ask } = await start();
  await ask('remind me in 1 minute to stretch');
  chat.ok = false;
  const before = chat.attempts;
  await advance(MIN + 30_000);
  assert.ok(chat.attempts > before, 'delivery was attempted');
  chat.ok = true;
  await advance(60_000);
  assert.ok(chat.sent.some((s) => s.startsWith('⏰') && s.includes('stretch') && !/set for/i.test(s)));
});

test('a reminder that came due while the agent was down goes out at start, marked late', async () => {
  const first = await start();
  await first.ask('ricordami tra 5 minuti di spegnere il forno');
  first.m.teardown();
  running = [];
  mock.timers.setTime(START + 60 * MIN);
  const chat = fakeChat();
  await start(chat);
  await until(() => chat.sent.some((s) => s.includes('spegnere il forno')), 'the late reminder');
  assert.ok(chat.sent.some((s) => s.includes('spegnere il forno') && /in ritardo/i.test(s)));
});

test('the health status reports the pending count', async () => {
  const { m, ask } = await start();
  await ask('ricordami tra 10 minuti di a');
  await ask('ricordami tra 20 minuti di b');
  await ask('ricordami tra 30 minuti di c');
  assert.equal(pending(m), 3);
});

test('the module exported as MODULE depends on the chat module', () => {
  assert.ok(Array.isArray(MODULE.dependsOn) && MODULE.dependsOn.includes('chat'));
});
