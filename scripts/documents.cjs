// Document identity, relations, and a local, regenerable SQLite index.
// Markdown files (and their leading `<!-- knowledge: {...} -->` head metadata) are authoritative; the DB is derived.
// Zero external dependencies (uses Node.js built-in `node:sqlite`). No network, no background process.
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const { spawnSync } = require('node:child_process');
const { loadConfig, isBlockedPath, isHistorical } = require('./config.cjs');

const ROOT = path.resolve(__dirname, '..');
const SCHEMA_VERSION = 1;
const ID_RE = /^doc_[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
// Inferred from file contents: based_on (metadata sources), supersedes (metadata supersedes), links_to (prose links).
// Explicit relations are preserved as written.
const INFERRED = ['based_on', 'supersedes', 'links_to'];
const RELATIONS = new Set([
  ...INFERRED,
  'summarizes', 'applies', 'generated_from', 'part_of', 'implements', 'derived_from', 'related_to',
]);

const posix = p => p.split(path.sep).join('/');
const sha256 = buf => crypto.createHash('sha256').update(buf).digest('hex');
const newId = () => `doc_${crypto.randomUUID()}`;

function inside(root, abs) {
  const r = path.relative(root, abs);
  return r !== '' && !r.startsWith('..') && !path.isAbsolute(r);
}

// ---------- head parsing ----------
const FRONTMATTER = /^---[ \t]*\r?\n(?:[\s\S]*?\r?\n)?(?:---|\.\.\.)[ \t]*(?:\r?\n|$)/;
const HEAD_OPEN = /^<!--\s*knowledge:/;

// Head metadata only: after optional BOM, optional YAML frontmatter on line 1, and blank lines.
// Ends at the first `-->` whose preceding text parses as JSON, so string values containing `-->` are supported.
function splitHead(text) {
  const bom = text.charCodeAt(0) === 0xFEFF ? text[0] : '';
  let rest = text.slice(bom.length);
  const fm = rest.match(FRONTMATTER);
  const frontmatter = fm ? fm[0] : '';
  rest = rest.slice(frontmatter.length);
  const nl = text.indexOf('\n');
  const newline = nl > 0 && text[nl - 1] === '\r' ? '\r\n' : '\n';
  const lead = rest.match(/^(?:[ \t]*\r?\n)*/)[0];
  const after = rest.slice(lead.length);
  const open = after.match(HEAD_OPEN);
  if (!open) return { bom, frontmatter, newline, lead: '', comment: null, raw: null, metadata: null, body: rest };
  let metadata, end = -1, raw = null;
  for (let i = after.indexOf('-->', open[0].length); i !== -1; i = after.indexOf('-->', i + 1)) {
    try {
      raw = after.slice(open[0].length, i);
      metadata = JSON.parse(raw);
      end = i + 3;
      break;
    } catch { /* try next terminator */ }
  }
  if (end < 0) throw Error('invalid knowledge metadata JSON');
  if (!metadata || typeof metadata !== 'object' || Array.isArray(metadata)) {
    throw Error('knowledge metadata must be an object');
  }
  const tail = after.slice(end).match(/^[ \t]*(\r?\n)?/);
  const comment = after.slice(0, end) + tail[0];
  return {
    bom,
    frontmatter,
    newline,
    lead,
    comment,
    commentNewline: tail[1] || '',
    raw: raw.trim(),
    metadata,
    body: after.slice(comment.length),
  };
}

// Preserves original JSON formatting style (compact, spaced, or multi-line); never emits a literal comment terminator.
function serialize(value, raw) {
  let out;
  if (raw && /\n/.test(raw)) out = JSON.stringify(value, null, 2);
  else {
    const spaced = raw ? /"\s*:\s+\S/.test(raw) : false;
    const ser = v => Array.isArray(v)
      ? `[${v.map(ser).join(spaced ? ', ' : ',')}]`
      : v && typeof v === 'object'
        ? `{${Object.entries(v).map(([k, x]) => JSON.stringify(k) + (spaced ? ': ' : ':') + ser(x)).join(spaced ? ', ' : ',')}}`
        : JSON.stringify(v);
    out = ser(value);
  }
  return out.replace(/-->/g, '--' + String.fromCharCode(92) + 'u003e');
}

function renderHead(head, metadata) {
  const comment = `<!-- knowledge: ${serialize(metadata, head.raw)} -->`;
  if (head.comment) {
    return head.bom + head.frontmatter + head.lead + comment + (head.commentNewline || head.newline) + head.body;
  }
  return head.bom + head.frontmatter + comment + head.newline + head.body;
}

// ---------- prose analysis ----------
function proseOnly(body) {
  const out = [];
  let fence = null;
  for (const line of body.split(/\n/)) {
    const m = line.match(/^ {0,3}(`{3,}|~{3,})/);
    if (fence) {
      if (m && m[1][0] === fence[0] && m[1].length >= fence.length && /^ {0,3}[`~]+\s*$/.test(line)) fence = null;
      out.push('');
      continue;
    }
    if (m) { fence = m[1]; out.push(''); continue; }
    out.push(line);
  }
  return out.join('\n').replace(/<!--[\s\S]*?-->/g, '').replace(/(`+)[\s\S]*?\1/g, '');
}

function linkTargets(body) {
  const text = proseOnly(body);
  const targets = [];
  for (const m of text.matchAll(/(?<!!)\[(?:[^\]\\]|\\.)*\]\(\s*(<[^>]*>|[^)\s]+)(?:\s+(?:"[^"]*"|'[^']*'))?\s*\)/g)) {
    targets.push(m[1].replace(/^<|>$/g, ''));
  }
  for (const m of text.matchAll(/^ {0,3}\[[^\]]+\]:\s*(<[^>]*>|\S+)/gm)) {
    targets.push(m[1].replace(/^<|>$/g, ''));
  }
  return targets;
}

function title(body) {
  const m = proseOnly(body).match(/^#\s+(.+?)\s*#*\s*$/m);
  return m ? m[1] : null;
}

function resolveLocal(root, from, target) {
  if (typeof target !== 'string' || !target || /^(?:[a-z][a-z0-9+.-]*:|#|\/\/)/i.test(target)) return null;
  let clean = target.split('#')[0].split('?')[0];
  try { clean = decodeURIComponent(clean); } catch { return null; }
  if (!clean) return null;
  const abs = path.resolve(root, path.dirname(from), clean);
  return inside(root, abs) ? posix(path.relative(root, abs)) : null;
}

// ---------- inventory ----------
function git(cwd, args) {
  const r = spawnSync('git', ['-C', cwd, ...args], { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024, windowsHide: true });
  return r.status === 0 ? r.stdout : null;
}

function sameDir(a, b) {
  try { return fs.realpathSync.native(a).toLowerCase() === fs.realpathSync.native(b).toLowerCase(); }
  catch { return false; }
}

function isGitRoot(root) {
  const top = git(root, ['rev-parse', '--show-toplevel']);
  return top !== null && sameDir(top.trim(), root);
}

function gitList(root, prefix = '') {
  const dir = path.join(root, prefix);
  const files = (git(dir, ['ls-files', '-z', '--cached', '--others', '--exclude-standard']) || '')
    .split('\0').filter(Boolean).map(p => prefix + p);
  const staged = git(dir, ['ls-files', '-z', '-s']) || '';
  for (const entry of staged.split('\0')) {
    const m = entry.match(/^160000 [0-9a-f]+ \d+\t(.+)$/);
    if (m && fs.existsSync(path.join(dir, m[1], '.git'))) files.push(...gitList(root, `${prefix}${m[1]}/`));
  }
  return files;
}

function walkList(root, cfg) {
  const files = [];
  (function visit(rel) {
    for (const e of fs.readdirSync(path.join(root, rel), { withFileTypes: true })) {
      const p = rel ? `${rel}/${e.name}` : e.name;
      if (e.isSymbolicLink()) continue;
      if (e.isDirectory()) {
        if (!isBlockedPath(cfg, `${p}/x`)) visit(p);
      } else {
        files.push(p);
      }
    }
  })('');
  return files;
}

function classify(p, text, cfg) {
  const base = p.split('/').pop();
  const history = isHistorical(cfg, p, text);
  let kind = 'doc';
  if (/^(?:AGENTS|CLAUDE|GEMINI)\.md$/.test(base)) kind = 'agent_instructions';
  else if (/^\.[^/]+\/skills\//.test(p)) kind = 'skill_entrypoint';
  else if (/^\./.test(p)) kind = 'agent_config';
  else if (/^skills\/[^/]+\/SKILL\.md$/.test(p)) kind = 'skill';
  else if (/^skills\//.test(p)) kind = 'skill_reference';
  else if (/(?:^|\/)docs\/archive\//.test(p)) kind = 'archive';
  else if (/(?:^|\/)docs\/logs\//.test(p) || base === 'WORKLOG.md') kind = 'log';
  else if (/(?:^|\/)docs\/sources\//.test(p)) kind = 'source';
  else if (/(?:^|\/)docs\/decisions\//.test(p) || base === 'DECISIONS.md') kind = 'decision';
  else if (/(?:^|\/)docs\/architecture\//.test(p)) kind = 'architecture';
  else if (/(?:^|\/)docs\/workflows\//.test(p)) kind = 'workflow';
  else if (/(?:^|\/)docs\/knowledge\//.test(p)) kind = 'knowledge';
  else if (/(?:^|\/)docs\/state\//.test(p)) kind = 'state';
  else if (/(?:^|\/)specs\//.test(p)) kind = 'spec';
  else if (/(?:^|\/)tasks\//.test(p)) kind = 'task';
  else if (/(?:^|\/)retros\//.test(p)) kind = 'retro';
  else if (base === 'README.md') kind = 'readme';
  return { kind, history };
}

function parseDocument(p, text, cfg = loadConfig(ROOT)) {
  const doc = {
    path: p,
    text,
    ...classify(p, text, cfg),
    metadata: null,
    id: null,
    references: [],
    body: text,
    frontmatter: '',
    newline: '\n',
    title: null,
    error: null,
  };
  try {
    const head = splitHead(text);
    Object.assign(doc, { metadata: head.metadata, body: head.body, frontmatter: head.frontmatter, newline: head.newline });
    doc.id = head.metadata && head.metadata.id !== undefined ? head.metadata.id : null;
    doc.references = head.metadata && Array.isArray(head.metadata.references) ? head.metadata.references : [];
  } catch (e) {
    doc.error = e.message;
  }
  doc.title = title(doc.body);
  return doc;
}

function inventoryDocs(root = ROOT, { git: useGit, config } = {}) {
  root = path.resolve(root);
  const cfg = config || loadConfig(root);
  const mode = useGit ?? isGitRoot(root);
  const list = [...new Set((mode ? gitList(root) : walkList(root, cfg))
    .filter(p => p.endsWith('.md') && !isBlockedPath(cfg, p)))].sort();
  const docs = [];
  for (const p of list) {
    const abs = path.join(root, p);
    let st;
    try { st = fs.lstatSync(abs); } catch { continue; }
    if (!st.isFile() || st.isSymbolicLink()) continue;
    try { if (!inside(fs.realpathSync.native(root), fs.realpathSync.native(abs))) continue; } catch { continue; }
    const buf = fs.readFileSync(abs);
    docs.push({ ...parseDocument(p, buf.toString('utf8'), cfg), sha256: sha256(buf), bytes: buf.length });
  }
  return docs;
}

// ---------- validation ----------
function validateDocs(docs, planned = new Map()) {
  const errors = [], warnings = [], byId = new Map();
  const idOf = d => d.id ?? planned.get(d.path) ?? null;
  for (const d of docs) {
    if (d.error) { errors.push(`${d.path}: ${d.error}`); continue; }
    if (d.id === null) continue;
    if (typeof d.id !== 'string' || !ID_RE.test(d.id)) {
      errors.push(`${d.path}: invalid id ${JSON.stringify(d.id)}`);
    }
  }
  for (const d of docs) {
    const id = idOf(d);
    if (typeof id === 'string' && ID_RE.test(id)) byId.set(id, [...(byId.get(id) || []), d.path]);
  }
  for (const [id, paths] of byId) {
    if (paths.length > 1) errors.push(`duplicate id ${id}: ${paths.join(', ')}`);
  }
  for (const d of docs) {
    if (d.error || !d.metadata || d.metadata.references === undefined) continue;
    if (!Array.isArray(d.metadata.references)) { errors.push(`${d.path}: references must be an array`); continue; }
    const seen = new Set();
    for (const r of d.metadata.references) {
      if (!r || typeof r !== 'object' || Array.isArray(r) || typeof r.id !== 'string' || typeof r.relation !== 'string') {
        errors.push(`${d.path}: reference must be {id, relation}`);
        continue;
      }
      if (!RELATIONS.has(r.relation)) errors.push(`${d.path}: invalid relation ${r.relation}`);
      if (!ID_RE.test(r.id)) errors.push(`${d.path}: invalid reference id ${r.id}`);
      else if (!byId.has(r.id)) errors.push(`${d.path}: dangling reference ${r.id}`);
      else if (r.id === idOf(d)) warnings.push(`${d.path}: self reference`);
      const key = `${r.id} ${r.relation}`;
      if (seen.has(key)) warnings.push(`${d.path}: duplicate reference ${key}`);
      seen.add(key);
    }
  }
  return { errors, warnings, byId };
}

// ---------- lock & atomic write ----------
function cachePath(root, cfg, name) {
  return path.join(root, cfg.paths.cache_dir || '.cache', name);
}

function alive(pid) {
  try { process.kill(pid, 0); return true; }
  catch (e) { return e.code === 'EPERM'; }
}

function acquireLock(root, cfg) {
  const file = cachePath(root, cfg, 'documents.lock');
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
      try { info = JSON.parse(fs.readFileSync(file, 'utf8')); } catch { /* unreadable lock */ }
      if (info && Number.isInteger(info.pid) && alive(info.pid)) {
        throw Error(`registration locked by pid ${info.pid} since ${info.at} (${posix(path.relative(root, file))})`);
      }
      if (!info && Date.now() - fs.statSync(file).mtimeMs < 60_000) {
        throw Error(`registration locked (${posix(path.relative(root, file))})`);
      }
      fs.unlinkSync(file); // stale lock from a dead process
    }
  }
  throw Error('registration lock could not be acquired');
}

function writeDurable(file, text) {
  const tmp = `${file}.${process.pid}.${crypto.randomUUID()}.tmp`;
  const fd = fs.openSync(tmp, 'w');
  try { fs.writeSync(fd, text); fs.fsyncSync(fd); } finally { fs.closeSync(fd); }
  fs.renameSync(tmp, file);
}

// ---------- registration ----------
const dedupe = list => [...new Map(list.map(x => [JSON.stringify(x), x])).values()];

function inferReferences(root, doc, docs, idOf) {
  const byPath = new Map(docs.map(d => [d.path, d]));
  const m = doc.metadata || {};
  const inferred = [], missingLinks = [], missingSources = [], unregistered = [];
  const add = (origin, relation, raw, missingList) => {
    const p = resolveLocal(root, doc.path, raw);
    if (!p || !p.endsWith('.md') || p === doc.path) return;
    const t = byPath.get(p);
    if (!t) {
      if (!fs.existsSync(path.join(root, p))) missingList?.push({ path: doc.path, target: raw });
      return;
    }
    const id = idOf(t);
    if (!id) { unregistered.push({ path: doc.path, target: p }); return; }
    inferred.push({ id, relation, origin });
  };
  if (Array.isArray(m.sources)) for (const s of m.sources) add('sources', 'based_on', s, missingSources);
  if (Array.isArray(m.supersedes)) for (const s of m.supersedes) add('supersedes', 'supersedes', s, missingSources);
  for (const t of linkTargets(doc.body)) add('prose', 'links_to', t, missingLinks);
  const refs = Array.isArray(m.references) ? m.references.map(r => ({ ...r })) : [];
  let added = 0;
  for (const r of inferred) {
    const dup = r.relation === 'links_to'
      ? refs.some(x => x.id === r.id)
      : refs.some(x => x.id === r.id && x.relation === r.relation);
    if (!dup) { refs.push({ id: r.id, relation: r.relation }); added++; }
  }
  return {
    refs,
    added,
    inferred,
    missingLinks: dedupe(missingLinks),
    missingSources: dedupe(missingSources),
    unregistered: dedupe(unregistered),
  };
}

function normalizePaths(root, paths) {
  return paths && new Set(paths.map(p => posix(path.relative(root, path.resolve(root, p)))));
}

function registerDocs(root = ROOT, { paths, dryRun = false, index = true, db, git: useGit, _failAfterWrites } = {}) {
  root = path.resolve(root);
  const cfg = loadConfig(root);
  const release = dryRun ? () => {} : acquireLock(root, cfg);
  let report;
  try {
    const docs = inventoryDocs(root, { git: useGit, config: cfg });
    const scope = normalizePaths(root, paths);
    const inScope = d => !scope || scope.has(d.path);
    const planned = new Map();
    for (const d of docs) if (!d.error && d.id === null && inScope(d)) planned.set(d.path, newId());
    const check = validateDocs(docs, planned);
    report = {
      ok: false,
      dry_run: dryRun,
      root,
      assigned: [],
      updated: [],
      unchanged: 0,
      references_added: 0,
      missing_links: [],
      missing_sources: [],
      unregistered_links: [],
      conflicts: [],
      errors: check.errors,
      warnings: check.warnings,
    };
    if (scope) {
      for (const p of scope) {
        if (!docs.some(d => d.path === p)) report.errors.push(`${p}: not an inventoried Markdown document`);
      }
    }
    if (report.errors.length) return report;
    const idOf = d => d.id ?? planned.get(d.path) ?? null;
    const writes = [];
    for (const d of docs.filter(inScope)) {
      const inf = inferReferences(root, d, docs, idOf);
      report.missing_links.push(...inf.missingLinks);
      report.missing_sources.push(...inf.missingSources);
      report.unregistered_links.push(...inf.unregistered);
      const old = d.metadata || {};
      const next = old.id === undefined ? { id: idOf(d), ...old } : { ...old };
      if (inf.refs.length || old.references !== undefined) next.references = inf.refs;
      const head = splitHead(d.text);
      if (d.id === null) report.assigned.push({ path: d.path, id: next.id });
      const text = renderHead(head, next);
      if (text === d.text) { report.unchanged++; continue; }
      report.references_added += inf.added;
      report.updated.push(d.path);
      writes.push({ doc: d, text });
    }
    if (!dryRun) {
      let wrote = 0;
      for (const w of writes) {
        const abs = path.join(root, w.doc.path);
        const now = fs.readFileSync(abs);
        if (sha256(now) !== w.doc.sha256) {
          report.conflicts.push(w.doc.path);
          report.errors.push(`${w.doc.path}: modified during registration`);
          continue;
        }
        writeDurable(abs, w.text);
        wrote++;
        if (_failAfterWrites && wrote >= _failAfterWrites) throw Error(`simulated failure after ${wrote} writes`);
      }
      if (!report.errors.length && index) {
        const idx = rebuildIndex(root, { db, git: useGit });
        report.index = { ok: idx.ok, db: idx.db, documents: idx.documents, references: idx.references };
        if (!idx.ok) report.errors.push(...idx.errors);
      }
    }
    report.ok = report.errors.length === 0;
    return report;
  } finally {
    release();
  }
}

// ---------- SQLite index ----------
const SCHEMA = `
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE documents(
  id TEXT PRIMARY KEY,
  path TEXT NOT NULL UNIQUE,
  sha256 TEXT NOT NULL,
  bytes INTEGER NOT NULL,
  kind TEXT NOT NULL,
  history INTEGER NOT NULL,
  title TEXT,
  status TEXT,
  checked TEXT,
  review_after TEXT,
  metadata_json TEXT NOT NULL,
  body TEXT NOT NULL
);
CREATE TABLE doc_references(
  source_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  target_id TEXT NOT NULL REFERENCES documents(id),
  relation TEXT NOT NULL,
  ord INTEGER NOT NULL,
  origin TEXT NOT NULL,
  PRIMARY KEY(source_id, target_id, relation)
);
CREATE TABLE doc_sources(
  doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  ord INTEGER NOT NULL,
  source TEXT NOT NULL,
  is_url INTEGER NOT NULL,
  resolved_path TEXT,
  PRIMARY KEY(doc_id, ord)
);
CREATE TABLE doc_aliases(
  doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  alias TEXT NOT NULL
);
CREATE INDEX documents_kind ON documents(kind);
CREATE INDEX documents_status ON documents(status, checked);
CREATE INDEX doc_references_target ON doc_references(target_id, relation);
CREATE INDEX doc_sources_resolved ON doc_sources(resolved_path);
CREATE INDEX doc_aliases_alias ON doc_aliases(alias);`;

const TABLES = ['doc_aliases', 'doc_sources', 'doc_references', 'documents', 'meta'];

function dbPath(root, db, cfg) {
  const resolvedRoot = path.resolve(root);
  const loaded = cfg || loadConfig(resolvedRoot);
  return path.resolve(resolvedRoot, db || process.env.DOC_MEMORY_DB || loaded.paths.db || '.cache/documents.sqlite');
}

function openIndex(root = ROOT, { db, readOnly = false, config } = {}) {
  let DatabaseSync;
  try { ({ DatabaseSync } = require('node:sqlite')); }
  catch (e) { throw Error(`node:sqlite unavailable (Node.js 22.5+ required): ${e.message}`); }
  const resolvedRoot = path.resolve(root);
  const file = dbPath(resolvedRoot, db, config);
  if (!readOnly) fs.mkdirSync(path.dirname(file), { recursive: true });
  const conn = new DatabaseSync(file, { readOnly });
  conn.exec('PRAGMA busy_timeout = 5000; PRAGMA foreign_keys = ON;');
  return conn;
}

function commits(root, useGit) {
  if (!(useGit ?? isGitRoot(root))) return {};
  const out = {};
  const head = git(root, ['rev-parse', 'HEAD']);
  if (head) out['.'] = head.trim();
  return out;
}

const inventoryHash = docs => sha256(docs.filter(d => d.id).map(d => `${d.path}\0${d.id}\0${d.sha256}\n`).join(''));

function rebuildIndex(root = ROOT, { db, git: useGit } = {}) {
  root = path.resolve(root);
  const cfg = loadConfig(root);
  const docs = inventoryDocs(root, { git: useGit, config: cfg });
  const check = validateDocs(docs);
  const registered = docs.filter(d => !d.error && d.id);
  const report = {
    ok: false,
    db: dbPath(root, db, cfg),
    documents: registered.length,
    references: 0,
    unregistered: docs.filter(d => !d.error && !d.id).map(d => d.path),
    errors: check.errors,
    warnings: check.warnings,
  };
  if (check.errors.length) return report; // leave existing DB untouched
  const byPath = new Map(docs.map(d => [d.path, d]));
  const conn = openIndex(root, { db, config: cfg });
  try {
    conn.exec('BEGIN IMMEDIATE');
    try {
      for (const t of TABLES) conn.exec(`DROP TABLE IF EXISTS ${t}`);
      conn.exec(SCHEMA);
      const insDoc = conn.prepare('INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?)');
      const insRef = conn.prepare('INSERT OR IGNORE INTO doc_references VALUES (?,?,?,?,?)');
      const insSrc = conn.prepare('INSERT INTO doc_sources VALUES (?,?,?,?,?)');
      const insAlias = conn.prepare('INSERT INTO doc_aliases VALUES (?,?)');
      const idOf = d => d.id;
      for (const d of registered) {
        const m = d.metadata;
        const str = v => (typeof v === 'string' ? v : null);
        insDoc.run(
          d.id, d.path, d.sha256, d.bytes, d.kind, d.history ? 1 : 0,
          d.title, str(m.status), str(m.checked), str(m.review_after),
          JSON.stringify(m), d.body,
        );
      }
      for (const d of registered) {
        const origin = new Map(inferReferences(root, d, docs, idOf).inferred.map(r => [`${r.id} ${r.relation}`, r.origin]).reverse());
        d.references.forEach((r, i) => {
          insRef.run(d.id, r.id, r.relation, i, origin.get(`${r.id} ${r.relation}`) || 'explicit');
          report.references++;
        });
        (Array.isArray(d.metadata.sources) ? d.metadata.sources : []).forEach((s, i) => {
          if (typeof s !== 'string') return;
          const url = /^[a-z][a-z0-9+.-]*:/i.test(s);
          const p = url ? null : resolveLocal(root, d.path, s);
          insSrc.run(d.id, i, s, url ? 1 : 0, p && (byPath.has(p) || fs.existsSync(path.join(root, p))) ? p : null);
        });
        for (const a of Array.isArray(d.metadata.aliases) ? d.metadata.aliases : []) {
          if (typeof a === 'string') insAlias.run(d.id, a);
        }
      }
      const meta = conn.prepare('INSERT INTO meta VALUES (?,?)');
      const c = commits(root, useGit);
      meta.run('schema_version', String(SCHEMA_VERSION));
      meta.run('indexed_commit', c['.'] || '');
      meta.run('repo_commits', JSON.stringify(c));
      meta.run('indexed_at', new Date().toISOString());
      meta.run('inventory_hash', inventoryHash(registered));
      conn.exec('COMMIT');
    } catch (e) { conn.exec('ROLLBACK'); throw e; }
  } finally { conn.close(); }
  report.ok = true;
  return report;
}

function checkIndex(root = ROOT, { db, git: useGit } = {}) {
  root = path.resolve(root);
  const cfg = loadConfig(root);
  const docs = inventoryDocs(root, { git: useGit, config: cfg });
  const check = validateDocs(docs);
  const registered = docs.filter(d => !d.error && d.id && ID_RE.test(d.id));
  const report = {
    ok: false,
    fresh: false,
    db: dbPath(root, db, cfg),
    reason: null,
    indexed_commit: null,
    current_commit: null,
    stale: { added: [], removed: [], changed: [], moved: [] },
    lost_ids: [],
    unregistered: docs.filter(d => !d.error && !d.id).map(d => d.path),
    errors: check.errors,
    warnings: check.warnings,
  };
  report.missing_ids = report.unregistered;
  for (const p of report.missing_ids) {
    report.errors.push(`${p}: missing knowledge.id (run: node scripts/documents.cjs register)`);
  }
  report.pending_references = [];
  report.unconfirmed_references = [];
  report.missing_links = [];
  const pathOfId = new Map(registered.map(d => [d.id, d.path]));
  for (const d of registered) {
    const inf = inferReferences(root, d, docs, x => x.id);
    if (inf.added) report.pending_references.push({ path: d.path, count: inf.added });
    const implied = new Set(inf.inferred.map(r => `${r.id} ${r.relation}`));
    for (const r of d.references) {
      if (INFERRED.includes(r.relation) && !implied.has(`${r.id} ${r.relation}`)) {
        report.unconfirmed_references.push({ path: d.path, id: r.id, relation: r.relation });
      }
    }
    for (const miss of [...inf.missingLinks, ...inf.missingSources]) {
      const base = miss.target.split('#')[0].split('/').pop();
      const candidates = d.references.map(r => pathOfId.get(r.id)).filter(q => q && q.split('/').pop() === base);
      report.missing_links.push(candidates.length ? { ...miss, moved_to: candidates } : miss);
    }
  }
  report.current_commit = commits(root, useGit)['.'] || null;
  if (!fs.existsSync(report.db)) { report.reason = 'missing index'; return report; }
  let rows, meta;
  const conn = openIndex(root, { db, readOnly: true, config: cfg });
  try {
    meta = Object.fromEntries(conn.prepare('SELECT key, value FROM meta').all().map(r => [r.key, r.value]));
    rows = conn.prepare('SELECT id, path, sha256 FROM documents').all();
  } catch { report.reason = 'unreadable index'; return report; } finally { conn.close(); }
  report.indexed_commit = meta.indexed_commit || null;
  if (meta.schema_version !== String(SCHEMA_VERSION)) {
    report.reason = `schema ${meta.schema_version} != ${SCHEMA_VERSION}`;
    return report;
  }
  const dbById = new Map(rows.map(r => [r.id, r]));
  const fileById = new Map(registered.map(d => [d.id, d]));
  const byPath = new Map(docs.map(d => [d.path, d]));
  for (const d of registered) {
    const r = dbById.get(d.id);
    if (!r) report.stale.added.push(d.path);
    else if (r.path !== d.path) report.stale.moved.push({ id: d.id, from: r.path, to: d.path });
    else if (r.sha256 !== d.sha256) report.stale.changed.push(d.path);
  }
  for (const r of rows) {
    if (!fileById.has(r.id)) {
      report.stale.removed.push(r.path);
      const now = byPath.get(r.path);
      if (now && !now.id) report.lost_ids.push(r.path);
    }
  }
  for (const p of report.lost_ids) {
    report.errors.push(`${p}: indexed id ${rows.find(r => r.path === p).id} is missing from the file (regenerated without metadata?)`);
  }
  const s = report.stale;
  report.fresh = !(s.added.length || s.removed.length || s.changed.length || s.moved.length);
  if (!report.fresh) report.reason = 'files changed since index';
  report.ok = report.fresh && report.errors.length === 0;
  return report;
}

// ---------- queries (read-only, over the local index) ----------
function withIndex(root, db, fn) {
  const resolvedRoot = path.resolve(root);
  const cfg = loadConfig(resolvedRoot);
  const file = dbPath(resolvedRoot, db, cfg);
  if (!fs.existsSync(file)) throw Error(`index missing: ${file} (run: node scripts/documents.cjs rebuild)`);
  const conn = openIndex(resolvedRoot, { db, readOnly: true, config: cfg });
  try { return fn(conn); } finally { conn.close(); }
}

function indexInfo(root, db) {
  return withIndex(root, db, conn => {
    const m = Object.fromEntries(conn.prepare('SELECT key, value FROM meta').all().map(r => [r.key, r.value]));
    return { indexed_at: m.indexed_at || null, indexed_commit: m.indexed_commit || null, verified_current: false };
  });
}

function resolveKey(conn, root, key) {
  if (ID_RE.test(key)) return key;
  const rel = posix(path.relative(path.resolve(root), path.resolve(path.resolve(root), key)));
  const row = conn.prepare('SELECT id FROM documents WHERE path = ?').get(rel);
  return row ? row.id : null;
}

const REL_SQL = `SELECT r.source_id, s.path AS source_path, r.target_id, t.path AS target_path,
  t.title AS target_title, s.title AS source_title, r.relation, r.origin
  FROM doc_references r
  JOIN documents s ON s.id = r.source_id
  JOIN documents t ON t.id = r.target_id`;

function relationsOf(root = ROOT, key, { direction = 'both', relation, db } = {}) {
  return withIndex(root, db, conn => {
    const id = resolveKey(conn, root, key);
    if (!id) return [];
    const where = [], args = [];
    if (direction === 'out') { where.push('r.source_id = ?'); args.push(id); }
    else if (direction === 'in') { where.push('r.target_id = ?'); args.push(id); }
    else { where.push('(r.source_id = ? OR r.target_id = ?)'); args.push(id, id); }
    if (relation) { where.push('r.relation = ?'); args.push(relation); }
    return conn.prepare(`${REL_SQL} WHERE ${where.join(' AND ')} ORDER BY s.path, r.ord`).all(...args);
  });
}

function findDocument(root = ROOT, key, { body = false, db } = {}) {
  return withIndex(root, db, conn => {
    const id = resolveKey(conn, root, key);
    const doc = id && conn.prepare(
      `SELECT id, path, sha256, bytes, kind, history, title, status, checked, review_after, metadata_json${body ? ', body' : ''}
       FROM documents WHERE id = ?`,
    ).get(id);
    if (!doc) return null;
    const { metadata_json, ...rest } = doc;
    return {
      ...rest,
      history: !!doc.history,
      metadata: JSON.parse(metadata_json),
      outgoing: conn.prepare(`${REL_SQL} WHERE r.source_id = ? ORDER BY r.ord`).all(id),
      incoming: conn.prepare(`${REL_SQL} WHERE r.target_id = ? ORDER BY s.path`).all(id),
      sources: conn.prepare('SELECT source, is_url, resolved_path FROM doc_sources WHERE doc_id = ? ORDER BY ord').all(id),
      aliases: conn.prepare('SELECT alias FROM doc_aliases WHERE doc_id = ?').all(id).map(r => r.alias),
    };
  });
}

function queryDocuments(root = ROOT, { kind, status, history, alias, relation, target, limit = 100, db } = {}) {
  return withIndex(root, db, conn => {
    const where = [], args = [];
    if (kind) { where.push('d.kind = ?'); args.push(kind); }
    if (status) { where.push('d.status = ?'); args.push(status); }
    if (history !== undefined) { where.push('d.history = ?'); args.push(history ? 1 : 0); }
    if (alias) { where.push('d.id IN (SELECT doc_id FROM doc_aliases WHERE alias = ?)'); args.push(alias); }
    if (relation || target) {
      const tid = target ? resolveKey(conn, root, target) : null;
      if (target && !tid) return [];
      where.push(`d.id IN (SELECT source_id FROM doc_references WHERE 1=1${relation ? ' AND relation = ?' : ''}${tid ? ' AND target_id = ?' : ''})`);
      if (relation) args.push(relation);
      if (tid) args.push(tid);
    }
    const sql = `SELECT d.id, d.path, d.kind, d.history, d.title, d.status, d.checked
      FROM documents d${where.length ? ' WHERE ' + where.join(' AND ') : ''}
      ORDER BY d.path LIMIT ?`;
    return conn.prepare(sql).all(...args, Math.max(1, Number(limit) || 100)).map(r => ({ ...r, history: !!r.history }));
  });
}

// ---------- CLI ----------
const USAGE = `usage: node scripts/documents.cjs <command> [--root DIR] [--db FILE] [--git|--no-git]
  register [--dry-run] [--no-index] [--paths P...]
            assign missing doc_<uuid> ids and inferred references in head metadata, then rebuild the index
  rebuild   regenerate the local SQLite index from files (DB untouched if files are invalid)
  check     validate ids/relations and report index freshness
  show <id|path> [--body]            one indexed document with outgoing/incoming relations
  relations <id|path> [--direction in|out|both] [--relation R]
  query [--kind K] [--status S] [--alias A] [--relation R] [--target id|path] [--history|--current] [--limit N]
Output is JSON. Exit 0 ok, 1 validation/stale/not found, 2 usage or runtime error.`;

function main(argv) {
  const [cmd, ...rest] = argv;
  if (cmd === '--help' || cmd === '-h' || cmd === 'help') {
    process.stdout.write(`${USAGE}\n`);
    return 0;
  }
  const opts = {}, positional = [];
  let root = ROOT;
  const value = (i, a) => {
    if (i >= rest.length || rest[i].startsWith('--')) throw Error(`${a} needs a value`);
    return rest[i];
  };
  try {
    for (let i = 0; i < rest.length; i++) {
      const a = rest[i];
      if (a === '--root') root = value(++i, a);
      else if (a === '--db') opts.db = value(++i, a);
      else if (a === '--dry-run') opts.dryRun = true;
      else if (a === '--no-index') opts.index = false;
      else if (a === '--git') opts.git = true;
      else if (a === '--no-git') opts.git = false;
      else if (a === '--body') opts.body = true;
      else if (a === '--history') opts.history = true;
      else if (a === '--current') opts.history = false;
      else if (['--kind', '--status', '--alias', '--relation', '--target', '--limit', '--direction'].includes(a)) {
        opts[a.slice(2)] = value(++i, a);
      } else if (a === '--paths') {
        opts.paths = [];
        while (i + 1 < rest.length && !rest[i + 1].startsWith('--')) opts.paths.push(rest[++i]);
      } else if (!a.startsWith('--')) positional.push(a);
      else throw Error(`unknown argument ${a}`);
    }
  } catch (e) { process.stderr.write(`${e.message}\n${USAGE}\n`); return 2; }
  const commands = {
    register: () => registerDocs(root, opts),
    rebuild: () => rebuildIndex(root, opts),
    check: () => checkIndex(root, opts),
    show: () => {
      const doc = findDocument(root, positional[0], opts);
      return { ok: !!doc, index: indexInfo(root, opts.db), document: doc };
    },
    relations: () => ({ ok: true, index: indexInfo(root, opts.db), relations: relationsOf(root, positional[0], opts) }),
    query: () => ({ ok: true, index: indexInfo(root, opts.db), documents: queryDocuments(root, opts) }),
  };
  const needsKey = cmd === 'show' || cmd === 'relations';
  if (!commands[cmd] || (needsKey ? positional.length !== 1 : positional.length)) {
    process.stderr.write(`${USAGE}\n`);
    return 2;
  }
  try {
    const report = commands[cmd]();
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
    return report.ok ? 0 : 1;
  } catch (e) {
    process.stdout.write(`${JSON.stringify({ ok: false, error: e.message })}\n`);
    return 2;
  }
}

if (require.main === module) process.exitCode = main(process.argv.slice(2));

module.exports = {
  ROOT, SCHEMA_VERSION, SCHEMA, ID_RE, RELATIONS, INFERRED,
  splitHead, renderHead, proseOnly, parseDocument, classify, linkTargets, resolveLocal, validateDocs, inferReferences,
  inventoryDocs, registerDocs, rebuildIndex, checkIndex, openIndex, dbPath,
  findDocument, relationsOf, queryDocuments, main,
};
