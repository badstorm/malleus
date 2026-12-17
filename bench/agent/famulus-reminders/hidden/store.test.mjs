// Acceptance suite for famulus-reminders: ReminderStore on a temporary file (#345).
// Run by check.sh with REMINDERS_DIST pointing at the built package (`dist/`).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const dist = process.env.REMINDERS_DIST;
const mod = await import(pathToFileURL(path.join(dist, 'store.js')).href);
const ReminderStore = mod.ReminderStore ?? mod.default?.ReminderStore;

const at = (iso) => new Date(iso);

async function fresh() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'reminders-'));
  const file = path.join(dir, 'reminders.json');
  const s = new ReminderStore(file);
  await s.load();
  return { s, file };
}

test('list is sorted by due date', async () => {
  const { s } = await fresh();
  await s.add(at('2026-12-17T18:00:00Z'), 'b', 'it');
  await s.add(at('2026-12-17T17:00:00Z'), 'a', 'en');
  await s.add(at('2026-12-17T19:00:00Z'), 'c', 'it');
  assert.deepEqual(s.list().map((r) => r.text), ['a', 'b', 'c']);
  for (const r of s.list()) assert.ok(!Number.isNaN(Date.parse(r.due)) && !Number.isNaN(Date.parse(r.created)));
});

test('remove takes the 1-based index of list()', async () => {
  const { s } = await fresh();
  await s.add(at('2026-12-17T18:00:00Z'), 'b', 'it');
  await s.add(at('2026-12-17T17:00:00Z'), 'a', 'it');
  await s.add(at('2026-12-17T19:00:00Z'), 'c', 'it');
  assert.equal(await s.remove(2), true);
  assert.deepEqual(s.list().map((r) => r.text), ['a', 'c']);
  assert.equal(await s.remove(5), false);
  assert.equal(await s.remove(0), false);
});

test('due returns what is due, done removes it', async () => {
  const { s } = await fresh();
  const a = await s.add(at('2026-12-17T17:00:00Z'), 'a', 'it');
  await s.add(at('2026-12-17T18:00:00Z'), 'b', 'it');
  assert.deepEqual(s.due(at('2026-12-17T16:59:00Z')), []);
  assert.deepEqual(s.due(at('2026-12-17T17:30:00Z')).map((r) => r.text), ['a']);
  await s.done(a.id);
  assert.deepEqual(s.list().map((r) => r.text), ['b']);
});

test('state survives a new instance', async () => {
  const { s, file } = await fresh();
  await s.add(at('2026-12-17T18:00:00Z'), 'kept', 'en');
  const gone = await s.add(at('2026-12-17T17:00:00Z'), 'gone', 'en');
  await s.done(gone.id);
  const t = new ReminderStore(file);
  await t.load();
  assert.deepEqual(t.list().map((r) => [r.text, r.lang]), [['kept', 'en']]);
  await t.add(at('2026-12-17T19:00:00Z'), 'new', 'it');
  const ids = t.list().map((r) => r.id);
  assert.equal(new Set(ids).size, ids.length, 'ids stay unique after a reload');
});

test('a missing file is an empty store', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'reminders-'));
  const s = new ReminderStore(path.join(dir, 'none.json'));
  await s.load();
  assert.deepEqual(s.list(), []);
});
