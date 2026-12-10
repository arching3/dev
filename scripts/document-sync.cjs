// One local, single-project workflow: validate state files -> register ids/references -> refresh owned source
// hashes in the state JSON -> rebuild the derived SQLite index. `check` is read-only.
// Zero external dependencies; no network, no background process. Contract: `--help` and USAGE below.
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const { performance } = require('node:perf_hooks');
const { loadConfig } = require('./config.cjs');
const documents = require('./documents.cjs');
const knowledge = require('./knowledge.cjs');

const ROOT = path.resolve(__dirname, '..');
const RETRY = 'node scripts/document-sync.cjs sync';
const sha256 = buf => crypto.createHash('sha256').update(buf).digest('hex');
const posix = p => p.split(path.sep).join('/');

class SyncError extends Error {
  constructor(msg, code = 'invalid') { super(msg); this.code = code; }
}

function insideRoot(root, abs) {
  const r = path.relative(root, abs);
  return r !== '' && r !== '..' && !r.startsWith('..' + path.sep) && !path.isAbsolute(r);
}

// ---------- lock ----------
function alive(pid) {
  try { process.kill(pid, 0); return true; } catch (e) { return e.code === 'EPERM'; }
}

function syncLock(root, cfg) {
  const file = path.join(root, cfg.paths.cache_dir || '.cache', 'document-sync.lock');
  const shown = posix(path.relative(root, file));
  fs.mkdirSync(path.dirname(file), { recursive: true });
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const fd = fs.openSync(file, 'wx');
      fs.writeSync(fd, JSON.stringify({ pid: process.pid, at: new Date().toISOString() }));
      fs.closeSync(fd);
      return () => { try { fs.unlinkSync(file); } catch { /* already gone */ } };
    } catch (e) {
      if (e.code !== 'EEXIST') throw e;
      let info = null;
      try { info = JSON.parse(fs.readFileSync(file, 'utf8')); } catch { /* unreadable */ }
      if (info && Number.isInteger(info.pid) && alive(info.pid)) {
        throw new SyncError(`document sync locked by pid ${info.pid} since ${info.at} (${shown}); wait and retry`, 'locked');
      }
      if (!info && Date.now() - fs.statSync(file).mtimeMs < 60_000) {
        throw new SyncError(`document sync locked (${shown}); wait and retry`, 'locked');
      }
      fs.unlinkSync(file); // stale lock of a dead process: safe because every stage is idempotent
    }
  }
  throw new SyncError('document sync lock could not be acquired', 'locked');
}

// ---------- read-only plan ----------
function readState(root, cfg) {
  const STATE_MD = cfg.paths.state_md, STATE_JSON = cfg.paths.state_json;
  const errors = [];
  let md = null, jsonText = null, state = null;
  try { md = fs.readFileSync(path.join(root, STATE_MD), 'utf8'); } catch { errors.push(`${STATE_MD}: missing`); }
  try { jsonText = fs.readFileSync(path.join(root, STATE_JSON), 'utf8'); } catch { errors.push(`${STATE_JSON}: missing`); }
  if (jsonText !== null) {
    try { state = JSON.parse(jsonText); } catch (e) { errors.push(`${STATE_JSON}: invalid JSON (${e.message})`); }
    if (state !== null && (typeof state !== 'object' || Array.isArray(state))) {
      errors.push(`${STATE_JSON}: must be a JSON object`);
      state = null;
    }
  }
  let sourcesOk = false;
  if (state) {
    if (state.version !== 1) errors.push(`${STATE_JSON}: version must be 1`);
    if (!knowledge.validDate(state.updated_at)) errors.push(`${STATE_JSON}: updated_at must be a valid YYYY-MM-DD date`);
    const okObj = v => v && typeof v === 'object' && !Array.isArray(v);
    if (!okObj(state.sources)) errors.push(`${STATE_JSON}: "sources" object required`);
    if (!okObj(state.source_sha256)) errors.push(`${STATE_JSON}: "source_sha256" object required`);
    if (okObj(state.sources)) {
      sourcesOk = true;
      const selfAbs = path.resolve(root, STATE_JSON);
      for (const [k, p] of Object.entries(state.sources)) {
        const abs = typeof p === 'string' && p.trim() ? path.resolve(root, p) : null;
        if (!abs || !insideRoot(root, abs) || !fs.existsSync(abs) || !fs.statSync(abs).isFile()) {
          errors.push(`${STATE_JSON}: invalid source ${k}=${JSON.stringify(p)} (must be an existing file inside the root)`);
          sourcesOk = false;
        } else if (abs === selfAbs) {
          errors.push(`${STATE_JSON}: source ${k} must not point at the state JSON itself`);
          sourcesOk = false;
        }
      }
    }
  }
  return { md, jsonText, state, errors, sourcesOk };
}

function budgetErrors(cfg, file, text) {
  const limit = cfg.budgets?.files?.[file];
  const overheadLimit = cfg.budgets?.identity_overhead_bytes ?? knowledge.IDENTITY_OVERHEAD_LIMIT;
  const b = knowledge.metadataBudget(text), out = [];
  if (typeof limit === 'number' && b.budgeted > limit) {
    out.push(`${file}: context size budget exceeded (${b.budgeted} > ${limit} bytes); shorten manual prose`);
  }
  if (b.overhead > overheadLimit) {
    out.push(`${file}: identity metadata overhead exceeded (${b.overhead} > ${overheadLimit} bytes)`);
  }
  return out;
}

// Current digests of every listed source; `mdText` overrides the state Markdown with its final in-memory text.
function hashes(root, cfg, state, mdText) {
  const mdAbs = path.resolve(root, cfg.paths.state_md);
  return Object.fromEntries(Object.entries(state.sources).map(([k, p]) => {
    const abs = path.resolve(root, p);
    return [k, abs === mdAbs && mdText !== undefined ? sha256(Buffer.from(mdText, 'utf8')) : sha256(fs.readFileSync(abs))];
  }));
}

const isOwned = (root, cfg, p) => path.resolve(root, p) === path.resolve(root, cfg.paths.state_md);

// Stored derivable relations no longer implied and links to missing files need a human decision: reported, never
// failed and never auto-removed.
function relationWarnings(root, cfg, idx, db) {
  const out = [];
  const show = list => list.slice(0, 10).join('; ') + (list.length > 10 ? `; … (+${list.length - 10}, see --json)` : '');
  let pathOf = new Map();
  if (idx.unconfirmed_references.length && fs.existsSync(documents.dbPath(root, db, cfg))) {
    try {
      const conn = documents.openIndex(root, { db, readOnly: true, config: cfg });
      try { pathOf = new Map(conn.prepare('SELECT id, path FROM documents').all().map(r => [r.id, r.path])); }
      finally { conn.close(); }
    } catch { /* unreadable index: ids are shown instead */ }
  }
  const u = idx.unconfirmed_references.map(r => `${r.path} -> ${pathOf.get(r.id) || r.id} ${r.relation}`);
  if (u.length) {
    out.push(`${u.length} stored relation${u.length > 1 ? 's' : ''} no longer implied by prose/sources (kept; manual review, remove only confirmed obsolete ones): ${show(u)}`);
  }
  const m = idx.missing_links.map(x => `${x.path} -> ${x.target}${x.moved_to ? ` (moved to ${x.moved_to.join(', ')}?)` : ''}`);
  if (m.length) out.push(`${m.length} local link${m.length > 1 ? 's' : ''}/sources point to missing files (manual review): ${show(m)}`);
  return out;
}

function plan(root, cfg, { db, git } = {}) {
  const errors = [], warnings = [];
  const idx = documents.checkIndex(root, { db, git });
  const missingMsg = new Set(idx.missing_ids.map(p => `${p}: missing knowledge.id (run: node scripts/documents.cjs register)`));
  const docErrors = idx.errors.filter(e => !missingMsg.has(e));
  errors.push(...docErrors);
  warnings.push(...relationWarnings(root, cfg, idx, db));
  const st = readState(root, cfg);
  errors.push(...st.errors);
  if (st.md !== null) errors.push(...budgetErrors(cfg, cfg.paths.state_md, st.md));
  if (st.jsonText !== null) errors.push(...budgetErrors(cfg, cfg.paths.state_json, st.jsonText));
  return { md: st.md, jsonText: st.jsonText, state: st.state, sourcesOk: st.sourcesOk, errors, warnings, idx };
}

// ---------- check ----------
function runCheck(root = ROOT, { db, git } = {}) {
  root = path.resolve(root);
  const t0 = performance.now();
  const cfg = loadConfig(root);
  const p = plan(root, cfg, { db, git });
  const errors = [...p.errors];
  const warnings = [...p.warnings];
  for (const m of p.idx.missing_ids) errors.push(`${m}: missing knowledge.id (run: ${RETRY})`);
  if (!p.idx.fresh) errors.push(`index stale: ${p.idx.reason || 'not fresh'} (run: ${RETRY})`);
  if (p.idx.pending_references.length) {
    warnings.push(`${p.idx.pending_references.length} document(s) have inferable references not stored yet (run: ${RETRY})`);
  }
  const needsReview = [];
  if (p.state && p.sourcesOk && p.state.source_sha256 && typeof p.state.source_sha256 === 'object') {
    const now = hashes(root, cfg, p.state);
    for (const [k, h] of Object.entries(now)) {
      if (p.state.source_sha256[k] === h) continue;
      if (isOwned(root, cfg, p.state.sources[k])) {
        errors.push(`${cfg.paths.state_json}: stale source hash ${k} (run: ${RETRY})`);
      } else {
        needsReview.push(k);
        errors.push(`${cfg.paths.state_json}: stale source hash ${k} (${p.state.sources[k]}); review summary meaning, then ${RETRY} --refresh-all-hashes`);
      }
    }
  }
  return {
    ok: errors.length === 0,
    mode: 'check',
    errors,
    warnings,
    needs_review: needsReview,
    unconfirmed_references: p.idx.unconfirmed_references,
    missing_links: p.idx.missing_links,
    index: { fresh: p.idx.fresh, reason: p.idx.reason },
    ms: Math.round(performance.now() - t0),
  };
}

// ---------- sync ----------
function writeAtomic(root, file, text, expectedOld) {
  const abs = path.join(root, file);
  if (expectedOld !== undefined && fs.readFileSync(abs, 'utf8') !== expectedOld) {
    throw new SyncError(`${file}: changed during sync; rerun`);
  }
  const tmp = `${abs}.${process.pid}.${crypto.randomUUID()}.tmp`;
  try {
    const fd = fs.openSync(tmp, 'w');
    try { fs.writeSync(fd, text); fs.fsyncSync(fd); } finally { fs.closeSync(fd); }
    fs.renameSync(tmp, abs);
  } finally { try { fs.unlinkSync(tmp); } catch { /* renamed */ } }
}

function runSync(root = ROOT, {
  db, git, refreshAllHashes = false, _failAfter = process.env.DOCUMENT_SYNC_TEST_FAIL_AFTER,
} = {}) {
  root = path.resolve(root);
  const t0 = performance.now();
  const report = {
    ok: false, mode: 'sync', partial: false, locked: false, written: [],
    register: { ran: false, assigned: [], updated: [] }, index: { rebuilt: false },
    needs_review: [], unconfirmed_references: [], missing_links: [], errors: [], warnings: [],
  };
  let release = () => {};
  const fail = stage => { if (_failAfter === stage) throw new SyncError(`simulated failure after ${stage}`); };
  try {
    const cfg = loadConfig(root);
    const STATE_MD = cfg.paths.state_md, STATE_JSON = cfg.paths.state_json;
    release = syncLock(root, cfg);
    // 1. validate everything that could abort before touching a file
    const p = plan(root, cfg, { db, git });
    report.warnings.push(...p.warnings);
    report.unconfirmed_references = p.idx.unconfirmed_references;
    report.missing_links = p.idx.missing_links;
    if (p.errors.length) { report.errors = p.errors; return report; }
    const needRegister = p.idx.missing_ids.length > 0 || p.idx.pending_references.length > 0;
    const planned = { ...p.state, source_sha256: { ...p.state.source_sha256 } };
    // 2. ids/references (registerDocs keeps stored ids and takes its own documents.lock)
    if (needRegister) {
      const r = documents.registerDocs(root, { index: false, db, git });
      report.register = { ran: true, assigned: r.assigned, updated: r.updated };
      for (const u of r.updated) if (!report.written.includes(u)) report.written.push(u);
      if (!r.ok) throw new SyncError(`register failed: ${r.errors.join('; ')}`);
      if (r.updated.length) fail('register');
    }
    // 3. state JSON hashes, computed from the final Markdown so the stored hash matches the file on disk
    const finalMd = fs.readFileSync(path.join(root, STATE_MD), 'utf8');
    const now = hashes(root, cfg, planned, finalMd);
    for (const [k, h] of Object.entries(now)) {
      if (planned.source_sha256[k] === h) continue;
      if (isOwned(root, cfg, planned.sources[k]) || refreshAllHashes) planned.source_sha256[k] = h;
      else report.needs_review.push(k);
    }
    const jsonText = JSON.stringify(planned, null, 2) + '\n';
    const budget = budgetErrors(cfg, STATE_JSON, jsonText).concat(budgetErrors(cfg, STATE_MD, finalMd));
    if (budget.length) throw new SyncError(budget.join('; '));
    if (jsonText !== p.jsonText) {
      writeAtomic(root, STATE_JSON, jsonText, p.jsonText);
      report.written.push(STATE_JSON);
      fail('json');
    }
    // 4. derived SQLite index: rebuilt only when Markdown changed or it was already stale
    if (report.register.updated.length || !p.idx.fresh) {
      const ix = documents.rebuildIndex(root, { db, git });
      report.index = { rebuilt: true, documents: ix.documents, references: ix.references };
      if (!ix.ok) throw new SyncError(`index rebuild failed: ${ix.errors.join('; ')}`);
    }
    if (report.needs_review.length) {
      report.warnings.push(`source hashes not refreshed (meaning unreviewed): ${report.needs_review.join(', ')}; review the summary, then ${RETRY} --refresh-all-hashes`);
    }
    report.ok = true;
  } catch (e) {
    if (e.code === 'locked') report.locked = true;
    else if (!(e instanceof SyncError)) report.runtime = true;
    report.errors.push(e.message);
    if (report.written.length) { report.partial = true; report.retry = RETRY; }
  } finally {
    release();
    report.ms = Math.round(performance.now() - t0);
  }
  return report;
}

// ---------- CLI ----------
const USAGE = `usage: node scripts/document-sync.cjs sync|check [--root DIR] [--db FILE] [--git|--no-git] [--json]
  sync  [--refresh-all-hashes]   validate -> register ids/references -> state JSON source hashes -> SQLite index
  check                          read-only: missing ids, index freshness, source hashes, context size budgets
Only the state Markdown hash (paths.state_md) is refreshed automatically; other sources need --refresh-all-hashes
after a human reviewed the summary meaning.
Exit: 0 ok, 1 refused/check failed (nothing written), 3 partial (rerun sync), 2 usage/lock/runtime.`;

function parse(argv) {
  const [cmd, ...rest] = argv;
  const opts = { root: ROOT };
  if (cmd === '--help' || cmd === '-h' || cmd === 'help') throw new SyncError(USAGE, 'help');
  if (cmd !== 'sync' && cmd !== 'check') throw new SyncError(USAGE, 'usage');
  const need = (i, a) => {
    if (i >= rest.length || rest[i].startsWith('--')) throw new SyncError(`${a} needs a value\n${USAGE}`, 'usage');
    return rest[i];
  };
  for (let i = 0; i < rest.length; i++) {
    const a = rest[i];
    if (a === '--help' || a === '-h') throw new SyncError(USAGE, 'help');
    if (a === '--refresh-all-hashes' && cmd !== 'sync') throw new SyncError(`${a} is a sync option\n${USAGE}`, 'usage');
    if (a === '--root') opts.root = need(++i, a);
    else if (a === '--db') opts.db = need(++i, a);
    else if (a === '--json') opts.json = true;
    else if (a === '--git') opts.git = true;
    else if (a === '--no-git') opts.git = false;
    else if (a === '--refresh-all-hashes') opts.refreshAllHashes = true;
    else throw new SyncError(`unknown argument ${a}\n${USAGE}`, 'usage');
  }
  return { cmd, opts };
}

function summary(r) {
  const head = r.ok ? `${r.mode} ok`
    : r.partial ? `${r.mode} partial`
      : r.mode === 'sync' && !r.locked && !r.runtime ? 'sync refused (no files written)' : `${r.mode} failed`;
  const parts = [];
  if (r.mode === 'sync') {
    parts.push(`written: ${r.written.length ? r.written.join(', ') : 'none'}`);
    if (r.register.ran) parts.push(`register: ${r.register.assigned.length} ids, ${r.register.updated.length} docs updated`);
    parts.push(r.index.rebuilt ? `index rebuilt (${r.index.documents ?? '?'} docs)` : 'index unchanged');
  } else parts.push(`index ${r.index.fresh ? 'fresh' : 'stale'}`);
  parts.push(`${r.ms} ms`);
  const lines = [`${head}: ${parts.join('; ')}`, ...r.errors.map(e => `ERROR: ${e}`), ...r.warnings.map(w => `! ${w}`)];
  if (r.partial) lines.push(`Saved: ${r.written.join(', ')}. Retry: ${r.retry}`);
  return lines.join('\n');
}

function main(argv) {
  let parsed;
  try { parsed = parse(argv); } catch (e) {
    if (e.code === 'help') { process.stdout.write(`${e.message}\n`); return 0; }
    process.stderr.write(`${e.message}\n`);
    return 2;
  }
  const { cmd, opts } = parsed;
  let r;
  try { r = cmd === 'sync' ? runSync(opts.root, opts) : runCheck(opts.root, opts); }
  catch (e) { process.stderr.write(`ERROR: ${e.message}\n`); return 2; }
  const text = opts.json ? JSON.stringify(r, null, 2) : summary(r);
  (r.ok ? process.stdout : process.stderr).write(text + '\n');
  if (r.ok) return 0;
  if (r.partial) return 3;
  return r.locked || r.runtime ? 2 : 1;
}

if (require.main === module) process.exitCode = main(process.argv.slice(2));

module.exports = { runSync, runCheck, main, USAGE };
