// Full local integrity gate for the document memory: state JSON validity and source hashes, local Markdown links,
// context size budgets, and the knowledge metadata audit (which includes id/reference integrity).
// Zero external dependencies; run from any working directory. Contract: `--help` and USAGE below.
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const { loadConfig } = require('./config.cjs');
const documents = require('./documents.cjs');
const knowledge = require('./knowledge.cjs');

const ROOT = path.resolve(__dirname, '..');
const digest = abs => crypto.createHash('sha256').update(fs.readFileSync(abs)).digest('hex');

class UsageError extends Error {}

function insideRoot(root, abs) {
  const r = path.relative(root, abs);
  return r !== '' && r !== '..' && !r.startsWith('..' + path.sep) && !path.isAbsolute(r);
}

// Returns { state, text, errors }; state is null when it cannot be used for hash checks.
function loadState(root, cfg) {
  const file = cfg.paths.state_json;
  const abs = path.join(root, file);
  const errors = [];
  if (!fs.existsSync(abs)) return { state: null, text: null, errors: [`${file}: missing`] };
  const text = fs.readFileSync(abs, 'utf8');
  let state;
  try { state = JSON.parse(text); } catch (e) { return { state: null, text, errors: [`${file}: invalid JSON (${e.message})`] }; }
  if (!state || typeof state !== 'object' || Array.isArray(state)) {
    return { state: null, text, errors: [`${file}: must be a JSON object`] };
  }
  if (state.version !== 1) errors.push(`${file}: version must be 1`);
  if (!knowledge.validDate(state.updated_at)) errors.push(`${file}: updated_at must be a valid YYYY-MM-DD date`);
  const okObj = v => v && typeof v === 'object' && !Array.isArray(v);
  let usable = true;
  if (!okObj(state.sources)) { errors.push(`${file}: "sources" object required`); usable = false; }
  if (!okObj(state.source_sha256)) { errors.push(`${file}: "source_sha256" object required`); usable = false; }
  if (okObj(state.sources)) {
    for (const [k, p] of Object.entries(state.sources)) {
      const src = typeof p === 'string' && p.trim() ? path.resolve(root, p) : null;
      if (!src || !insideRoot(root, src)) { errors.push(`${file}: source ${k}=${JSON.stringify(p)} must stay inside the root`); usable = false; }
      else if (!fs.existsSync(src) || !fs.statSync(src).isFile()) { errors.push(`${file}: source ${k}=${p} does not exist`); usable = false; }
      else if (src === path.resolve(abs)) { errors.push(`${file}: source ${k} must not point at the state JSON itself`); usable = false; }
    }
  }
  return { state: usable ? state : null, text, errors };
}

const EXTERNAL = /^(?:[a-z][a-z0-9+.-]*:|#|\/\/)/i;

function linkErrors(root, docs) {
  const errors = [];
  let checked = 0;
  for (const doc of docs) {
    for (const target of documents.linkTargets(doc.body)) {
      if (!target || EXTERNAL.test(target)) continue;
      let clean = target.split('#')[0].split('?')[0];
      if (!clean) continue;
      try { clean = decodeURIComponent(clean); } catch { errors.push(`${doc.path}: undecodable link ${target}`); continue; }
      checked++;
      const abs = path.resolve(root, path.dirname(doc.path), clean);
      if (abs !== root && !insideRoot(root, abs)) errors.push(`${doc.path}: link escapes the root ${target}`);
      else if (!fs.existsSync(abs)) errors.push(`${doc.path}: broken link ${target}`);
    }
  }
  return { errors, checked };
}

function budgetErrors(root, cfg) {
  const errors = [];
  const overheadLimit = cfg.budgets?.identity_overhead_bytes ?? knowledge.IDENTITY_OVERHEAD_LIMIT;
  for (const [file, limit] of Object.entries(cfg.budgets?.files || {})) {
    const abs = path.join(root, file);
    if (!fs.existsSync(abs)) continue;
    const size = knowledge.metadataBudget(fs.readFileSync(abs, 'utf8'));
    if (typeof limit === 'number' && size.budgeted > limit) {
      errors.push(`${file}: context size budget exceeded (${size.budgeted} > ${limit} bytes)`);
    }
    if (size.overhead > overheadLimit) {
      errors.push(`${file}: identity metadata overhead exceeded (${size.overhead} > ${overheadLimit} bytes)`);
    }
  }
  return errors;
}

function runCheck(root = ROOT, { git, strict = false, today } = {}) {
  root = path.resolve(root);
  const cfg = loadConfig(root);
  if (today !== undefined && !knowledge.validDate(today)) throw new UsageError('--today must be a valid YYYY-MM-DD date');
  const errors = [];
  if (!fs.existsSync(path.join(root, cfg.paths.state_md))) errors.push(`${cfg.paths.state_md}: missing`);
  // 1-2. state JSON validity and source hashes
  const st = loadState(root, cfg);
  errors.push(...st.errors);
  if (st.state) {
    for (const [k, p] of Object.entries(st.state.sources)) {
      if (st.state.source_sha256[k] !== digest(path.resolve(root, p))) {
        errors.push(`${cfg.paths.state_json}: stale source hash ${k} (${p}); review summary meaning, then refresh hashes`);
      }
    }
  }
  // 3. local relative links (fenced/inline code ignored; blocked dirs never inventoried)
  const docs = documents.inventoryDocs(root, { git, config: cfg });
  const links = linkErrors(root, docs);
  errors.push(...links.errors);
  // 4. context size budgets
  errors.push(...budgetErrors(root, cfg));
  // 5. metadata audit (includes id/reference integrity)
  const a = knowledge.audit(root, { strict, today });
  for (const e of a.errors) if (!errors.includes(e)) errors.push(e);
  return { ok: errors.length === 0, documents: docs.length, links: links.checked, errors, warnings: a.warnings };
}

function runSync(root = ROOT) {
  root = path.resolve(root);
  const cfg = loadConfig(root);
  const st = loadState(root, cfg);
  if (!st.state) return { ok: false, written: [], errors: st.errors };
  const source_sha256 = Object.fromEntries(Object.entries(st.state.sources).map(([k, p]) => [k, digest(path.resolve(root, p))]));
  const next = { ...st.state, source_sha256 };
  const text = JSON.stringify(next, null, 2) + '\n';
  const written = [];
  if (text !== st.text) {
    const abs = path.join(root, cfg.paths.state_json);
    const tmp = `${abs}.${process.pid}.${crypto.randomUUID()}.tmp`;
    try {
      const fd = fs.openSync(tmp, 'w');
      try { fs.writeSync(fd, text); fs.fsyncSync(fd); } finally { fs.closeSync(fd); }
      fs.renameSync(tmp, abs);
    } finally { try { fs.unlinkSync(tmp); } catch { /* renamed */ } }
    written.push(cfg.paths.state_json);
  }
  // Version/date problems are reported but do not block a hash-only refresh.
  return { ok: true, written, errors: [], warnings: st.errors };
}

// ---------- CLI ----------
const USAGE = `usage: node scripts/memory.cjs <command> [--root DIR]
  check [--git|--no-git] [--strict] [--today YYYY-MM-DD] [--json]
        state JSON validity and source hashes, local Markdown links, context size budgets, metadata audit
  sync  refresh state JSON source_sha256 only (review summary meaning and updated_at manually)
Exit: 0 pass, 1 validation errors, 2 usage/runtime errors.`;

function parse(argv) {
  const [cmd, ...rest] = argv;
  if (cmd === '--help' || cmd === '-h' || cmd === 'help') return { help: true };
  if (cmd !== 'check' && cmd !== 'sync') throw new UsageError(cmd ? `unknown command ${cmd}` : 'missing command');
  const opts = { root: ROOT };
  const need = (i, a) => {
    if (i >= rest.length || rest[i].startsWith('--')) throw new UsageError(`${a} needs a value`);
    return rest[i];
  };
  const checkOnly = ['--git', '--no-git', '--strict', '--today', '--json'];
  for (let i = 0; i < rest.length; i++) {
    const a = rest[i];
    if (a === '--help' || a === '-h') return { help: true };
    if (checkOnly.includes(a) && cmd !== 'check') throw new UsageError(`${a} is a check option`);
    if (a === '--root') opts.root = need(++i, a);
    else if (a === '--git') opts.git = true;
    else if (a === '--no-git') opts.git = false;
    else if (a === '--strict') opts.strict = true;
    else if (a === '--json') opts.json = true;
    else if (a === '--today') opts.today = need(++i, a);
    else throw new UsageError(`unknown argument ${a}`);
  }
  return { cmd, opts };
}

function main(argv) {
  let parsed;
  try { parsed = parse(argv); } catch (e) {
    process.stderr.write(`${e.message}\n${USAGE}\n`);
    return 2;
  }
  if (parsed.help) { process.stdout.write(`${USAGE}\n`); return 0; }
  const { cmd, opts } = parsed;
  try {
    if (cmd === 'sync') {
      const r = runSync(opts.root);
      if (!r.ok) { process.stderr.write(r.errors.map(e => `ERROR: ${e}`).join('\n') + '\n'); return 1; }
      for (const w of r.warnings) process.stderr.write(`! ${w}\n`);
      process.stdout.write(`Updated source hashes (${r.written.length ? 'written' : 'already current'}). Review summary meaning and updated_at manually.\n`);
      return 0;
    }
    const r = runCheck(opts.root, opts);
    if (opts.json) {
      (r.ok ? process.stdout : process.stderr).write(JSON.stringify(r, null, 2) + '\n');
    } else {
      if (r.warnings.length) {
        process.stdout.write(`NOTICE: ${r.warnings.length} knowledge maintenance warning(s); run node scripts/knowledge.cjs audit for details (legacy metadata, reachability, review dates).\n`);
      }
      if (r.ok) process.stdout.write(`PASS: ${r.documents} Markdown files, ${r.links} local links; source hashes, context size budgets and metadata audit.\n`);
      else process.stderr.write(r.errors.map(e => `ERROR: ${e}`).join('\n') + '\n');
    }
    return r.ok ? 0 : 1;
  } catch (e) {
    process.stderr.write(`ERROR: ${e.message}\n`);
    return 2;
  }
}

if (require.main === module) process.exitCode = main(process.argv.slice(2));

module.exports = { runCheck, runSync, main, USAGE };
