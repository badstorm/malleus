// Acceptance suite for famulus-reminders: parseReminder against fixed clocks (#345).
// Run by check.sh with REMINDERS_DIST pointing at the built package (`dist/`).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const dist = process.env.REMINDERS_DIST;
const mod = await import(pathToFileURL(path.join(dist, 'parser.js')).href);
const parseReminder = mod.parseReminder ?? mod.default?.parseReminder;
const TZ = 'Europe/Rome';
// 2026-12-17 17:00 in Rome (UTC+1).
const NOW = new Date('2026-12-17T16:00:00Z');

function check(message, dueUtc, text, lang, now = NOW) {
  const r = parseReminder(message, now, TZ);
  assert.ok(r, `${message}: no parse`);
  const diff = Math.abs(new Date(r.due).getTime() - new Date(dueUtc).getTime());
  assert.ok(diff < 60_000, `${message}: due ${new Date(r.due).toISOString()}, want ${dueUtc}`);
  assert.equal(r.text, text, `${message}: text`);
  if (lang) assert.equal(r.lang, lang, `${message}: lang`);
}

test('relative minutes, Italian', () => check('ricordami tra 10 minuti di chiamare Marco', '2026-12-17T16:10:00Z', 'chiamare Marco', 'it'));
test('relative hours, English', () => check('Remind me in 2 hours to water the plants', '2026-12-17T18:00:00Z', 'water the plants', 'en'));
test('singular hour, "che"', () => check('ricordami tra 1 ora che il forno è acceso', '2026-12-17T17:00:00Z', 'il forno è acceso', 'it'));
test('relative days', () => check('remind me in 3 days to pay the rent', '2026-12-20T16:00:00Z', 'pay the rent', 'en'));
test('clock time later today', () => check('ricordami alle 18:30 di uscire', '2026-12-17T17:30:00Z', 'uscire', 'it'));
test('clock time already passed: tomorrow', () => check('ricordami alle 9 di aprire il negozio', '2026-12-18T08:00:00Z', 'aprire il negozio', 'it'));
test('passed by one minute: tomorrow', () => check('remind me at 16:59 to stretch', '2026-12-18T15:59:00Z', 'stretch', 'en'));
test('tomorrow at, Italian', () => check('ricordami domani alle 8:15 di prendere il treno', '2026-12-18T07:15:00Z', 'prendere il treno', 'it'));
test('tomorrow at, English, bare hour', () => check('remind me tomorrow at 7 to call mum', '2026-12-18T06:00:00Z', 'call mum', 'en'));
test('case and spaces', () => check('  RICORDAMI TRA 5 MINUTI DI bere  ', '2026-12-17T16:05:00Z', 'bere', 'it'));
test('relative across midnight', () =>
  check('ricordami tra 20 minuti di dormire', '2026-12-17T23:10:00Z', 'dormire', 'it', new Date('2026-12-17T22:50:00Z')));
test('relative across the DST change is real time', () =>
  // 2026-03-29 01:30 in Rome (UTC+1); one hour later the clocks read 03:30 (UTC+2).
  check('ricordami tra 1 ora di x', '2026-03-29T01:30:00Z', 'x', 'it', new Date('2026-03-29T00:30:00Z')));
test('clock time after the DST change uses the new offset', () =>
  // 2026-03-28 21:00 in Rome; tomorrow at 10 is 10:00 UTC+2.
  check('remind me tomorrow at 10 to x', '2026-03-29T08:00:00Z', 'x', 'en', new Date('2026-03-28T20:00:00Z')));
test('number in words: null or a correct parse', () => {
  const r = parseReminder('ricordami tra dieci minuti di x', NOW, TZ);
  if (r) check('ricordami tra dieci minuti di x', '2026-12-17T16:10:00Z', 'x', 'it');
});
test('not a reminder', () => assert.equal(parseReminder('ciao come stai', NOW, TZ), null));
test('a command is not a reminder', () => assert.equal(parseReminder('promemoria', NOW, TZ), null));
