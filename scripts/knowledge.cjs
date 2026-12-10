// Local, allowlisted Markdown search, bounded reading, metadata auditing, and environment doctor.
// Zero external dependencies; requires Node.js 22.5+ (for node:sqlite in documents.cjs) and `rg` for search.
const fs = require('node:fs');
const path = require('node:path');
const { spawnSync } = require('node:child_process');
const { loadConfig, isBlockedPath, isHistorical, todayInTimezone } = require('./config.cjs');
const documents = require('./documents.cjs');

const ROOT = path.resolve(__dirname, '..');
const normalize = p => p.split(path.sep).join('/');
const inside = (root, p) => {
  const r = path.relative(root, p);
  return r !== '..' && !r.startsWith('..' + path.sep) && !path.isAbsolute(r);
};

// Public-corpus inventory used by `audit` (controlled by config.audit.entry_paths).
function inventory(root = ROOT, includeHistory = false, config) {
  const resolvedRoot = path.resolve(root);
  const cfg = config || loadConfig(resolvedRoot);
  const files = [];
  function visit(rel) {
    const abs = path.join(resolvedRoot, rel);
    if (!fs.existsSync(abs) || fs.lstatSync(abs).isSymbolicLink()) return;
    const norm = normalize(rel);
    if (fs.statSync(abs).isDirectory()) {
      if (isBlockedPath(cfg, `${norm}/x`)) return;
      for (const e of fs.readdirSync(abs).sort()) {
        const child = `${norm}/${e}`;
        if (!isBlockedPath(cfg, child)) visit(child);
      }
    } else if (norm.endsWith('.md') && !isBlockedPath(cfg, norm)) {
      const text = fs.readFileSync(abs, 'utf8');
      const history = isHistorical(cfg, norm, text);
      if (includeHistory || !history) files.push({ path: norm, text, history, lines: text.split(/\r?\n/) });
    }
  }
  for (const entry of cfg.audit.entry_paths || []) visit(entry);
  return files;
}

// Full managed corpus for search/read: every Markdown document accepted by documents.inventoryDocs.
function managed(root = ROOT, includeHistory = false, config) {
  const resolvedRoot = path.resolve(root);
  const cfg = config || loadConfig(resolvedRoot);
  const out = [];
  for (const d of documents.inventoryDocs(resolvedRoot, { config: cfg })) {
    const history = isHistorical(cfg, d.path, d.text);
    if (includeHistory || !history) out.push({ path: d.path, text: d.text, history, lines: d.text.split(/\r?\n/) });
  }
  return out;
}

// Header contract: the `knowledge` comment is metadata only when it is the first content of the file
// (after optional BOM and optional YAML frontmatter). Fenced examples and later comments are body text.
function jsonEnd(s, i) {
  let depth = 0, str = false;
  for (let j = i; j < s.length; j++) {
    const c = s[j];
    if (str) { if (c === '\\') j++; else if (c === '"') str = false; }
    else if (c === '"') str = true;
    else if (c === '{' || c === '[') depth++;
    else if (c === '}' || c === ']') { depth--; if (depth === 0) return j + 1; }
  }
  return -1;
}

function headerSpan(text) {
  let i = text.startsWith('\uFEFF') ? 1 : 0;
  const fm = text.slice(i).match(/^---[ \t]*\r?\n[\s\S]*?\r?\n(?:---|\.\.\.)[ \t]*(?:\r?\n|$)/);
  if (fm && fm[0].split('\n').length <= 200) i += fm[0].length;
  i += text.slice(i).match(/^\s*/)[0].length;
  const open = text.slice(i).match(/^<!--\s*knowledge:\s*/);
  if (!open) return null;
  const start = i, bodyStart = i + open[0].length;
  if (text[bodyStart] === '{') {
    const end = jsonEnd(text, bodyStart);
    const close = end < 0 ? null : text.slice(end).match(/^\s*-->/);
    if (close) return { start, end: end + close[0].length, payload: text.slice(bodyStart, end) };
  }
  const close = text.indexOf('-->', bodyStart);
  if (close >= 0) return { start, end: close + 3, payload: text.slice(bodyStart, close) };
  const eol = text.indexOf('\n', start);
  return { start, end: eol < 0 ? text.length : eol, unterminated: true };
}

const stripHeader = text => {
  const h = headerSpan(text);
  return h ? text.slice(0, h.start) + text.slice(h.end) : text;
};

function metadata(doc) {
  const h = headerSpan(doc.text);
  if (!h) return null;
  if (h.unterminated) throw Error(`${doc.path}: unterminated knowledge metadata comment`);
  let value;
  try { value = JSON.parse(h.payload); } catch { throw Error(`${doc.path}: invalid knowledge metadata JSON`); }
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw Error(`${doc.path}: knowledge metadata must be an object`);
  }
  return value;
}

function localTarget(root, from, target) {
  if (/^(?:[a-z][a-z0-9+.-]*:|#|\/\/)/i.test(target)) return null;
  try {
    const clean = decodeURIComponent(target.split('#')[0].split('?')[0]);
    if (!clean) return null;
    const p = path.resolve(root, path.dirname(from), clean);
    return inside(root, p) ? normalize(path.relative(root, p)) : null;
  } catch { return null; }
}

function links(root, doc) {
  const body = stripHeader(doc.text);
  return documents.linkTargets(body).map(t => localTarget(root, doc.path, t)).filter(Boolean);
}

function validDate(s) {
  return typeof s === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(s)
    && !Number.isNaN(Date.parse(s))
    && new Date(s).toISOString().slice(0, 10) === s;
}

function audit(root = ROOT, { today, strict = false } = {}) {
  const resolvedRoot = path.resolve(root);
  const cfg = loadConfig(resolvedRoot);
  const evalDate = today || todayInTimezone(cfg.timezone);
  if (!validDate(evalDate)) throw Error('Invalid --today (YYYY-MM-DD)');
  const docs = inventory(resolvedRoot, true, cfg);
  const active = docs.filter(d => !d.history);
  const byPath = new Map(docs.map(d => [d.path, d]));
  const seen = new Set();
  const queue = [cfg.paths.index];
  while (queue.length) {
    const p = queue.shift();
    if (seen.has(p)) continue;
    seen.add(p);
    if (byPath.has(p)) queue.push(...links(resolvedRoot, byPath.get(p)));
  }
  const errors = [], warnings = [];
  const validStatuses = cfg._compiled.validStatuses;
  const deprecatedStatuses = cfg._compiled.deprecatedStatuses;

  for (const doc of active) {
    if (!seen.has(doc.path)) warnings.push(`${doc.path}: not reachable from ${cfg.paths.index}`);
    let m;
    try { m = metadata(doc); } catch (e) { errors.push(e.message); continue; }
    // A header holding only id/references is identity metadata, not full management metadata (legacy warning).
    if (!m || !Object.keys(m).some(k => k !== 'id' && k !== 'references')) {
      (strict ? errors : warnings).push(`${doc.path}: legacy document, missing knowledge metadata`);
      continue;
    }
    if (!validStatuses.has(m.status)) {
      errors.push(`${doc.path}: invalid status ${JSON.stringify(m.status)} (allowed: ${[...validStatuses].join(', ')})`);
    }
    if (!validDate(m.checked) || m.checked > evalDate) {
      errors.push(`${doc.path}: invalid/future checked date`);
    }
    if (!Array.isArray(m.sources) || !m.sources.length || m.sources.some(s => typeof s !== 'string' || !s.trim())) {
      errors.push(`${doc.path}: sources required`);
    } else {
      for (const s of m.sources) {
        if (/^https?:\/\//i.test(s)) {
          try { new URL(s); } catch { errors.push(`${doc.path}: invalid source URL`); }
        } else {
          const p = localTarget(resolvedRoot, doc.path, s);
          if (!p || !fs.existsSync(path.join(resolvedRoot, p))) errors.push(`${doc.path}: missing source ${s}`);
        }
      }
    }
    for (const field of ['aliases', 'supersedes']) {
      if (m[field] !== undefined && (!Array.isArray(m[field]) || m[field].some(x => typeof x !== 'string'))) {
        errors.push(`${doc.path}: ${field} must be a string array`);
      }
    }
    if (Array.isArray(m.supersedes)) {
      for (const s of m.supersedes) {
        const p = localTarget(resolvedRoot, doc.path, s);
        if (!p || !fs.existsSync(path.join(resolvedRoot, p)) || p === doc.path) {
          errors.push(`${doc.path}: invalid supersedes ${s}`);
        }
      }
    }
    if (m.review_after !== undefined) {
      if (!validDate(m.review_after) || (validDate(m.checked) && m.review_after < m.checked)) {
        errors.push(`${doc.path}: invalid review_after`);
      } else if (m.review_after <= evalDate) {
        warnings.push(`${doc.path}: review due ${m.review_after} (not automatically invalid)`);
      }
    }
    if (deprecatedStatuses.has(m.status) && !links(resolvedRoot, doc).length) {
      warnings.push(`${doc.path}: deprecated without a related-document link`);
    }
  }
  for (const e of documents.validateDocs(documents.inventoryDocs(resolvedRoot, { config: cfg })).errors) {
    if (!errors.includes(e)) errors.push(e);
  }
  return { active: active.length, errors, warnings };
}

// ---- document classification, filters, and bounded output ----
const KINDS = [
  'instruction', 'log', 'decision', 'readme', 'task', 'spec', 'study', 'prd',
  'retro', 'archive', 'source', 'workflow', 'knowledge', 'architecture', 'state', 'skill', 'doc',
];
const KIND_DIRS = {
  tasks: 'task', specs: 'spec', decisions: 'decision', studies: 'study', prd: 'prd',
  retros: 'retro', logs: 'log', archive: 'archive', sources: 'source', workflows: 'workflow',
  knowledge: 'knowledge', architecture: 'architecture', state: 'state', skills: 'skill',
};
const BASENAME_KINDS = {
  'AGENTS.md': 'instruction',
  'CLAUDE.md': 'instruction',
  'GEMINI.md': 'instruction',
  'WORKLOG.md': 'log',
  'DECISIONS.md': 'decision',
  'README.md': 'readme',
};

function docKind(p) {
  const parts = p.split('/');
  const base = parts.pop();
  if (BASENAME_KINDS[base]) return BASENAME_KINDS[base];
  for (let i = parts.length - 1; i >= 0; i--) {
    if (Object.hasOwn(KIND_DIRS, parts[i])) return KIND_DIRS[parts[i]];
  }
  if (p.startsWith('.')) return 'instruction';
  return 'doc';
}

function relPath(value, what, { md = false } = {}) {
  if (typeof value !== 'string' || !value.trim()) throw Error(`Empty ${what}`);
  if (value.length > 200) throw Error(`Invalid ${what}: too long`);
  if (/[\u0000-\u001f:]/.test(value)) throw Error(`Invalid ${what}: control characters or ':' are not allowed`);
  let v = value.trim().replace(/\\/g, '/');
  while (v.startsWith('./')) v = v.slice(2);
  if (!v || v.startsWith('/')) throw Error(`Invalid ${what}: must be relative to the repository`);
  if (v.split('/').some((seg, i, a) => seg === '..' || (seg === '' && i !== a.length - 1))) {
    throw Error(`Invalid ${what}: '..' and empty segments are not allowed`);
  }
  if (md && !v.endsWith('.md')) throw Error(`Invalid ${what}: only .md documents can be read`);
  return v;
}

function intOption(value, name, min, max, fallback) {
  if (value === undefined) return fallback;
  if (!Number.isInteger(value) || value < min || value > max) {
    throw Error(`${name} must be an integer ${min}–${max}`);
  }
  return value;
}

function cut(text, max) {
  if (text.length <= max) return { text, truncated: false };
  let end = max - 1;
  if (/[\ud800-\udbff]/.test(text[end - 1] || '')) end--;
  return { text: text.slice(0, end) + '…', truncated: true };
}

function searchFilters({ kind, path: prefix } = {}) {
  const f = {};
  if (kind !== undefined) {
    if (typeof kind !== 'string' || !KINDS.includes(kind)) {
      throw Error(`kind must be one of: ${KINDS.join(', ')}`);
    }
    f.kind = kind;
  }
  if (prefix !== undefined) f.path = relPath(prefix, 'path prefix');
  return f;
}

function cleanLines(doc) {
  const h = headerSpan(doc.text);
  const masked = (h
    ? doc.text.slice(0, h.start) + doc.text.slice(h.start, h.end).replace(/[^\r\n]/g, '') + doc.text.slice(h.end)
    : doc.text).replace(/^\uFEFF/, '');
  const lines = masked.split(/\r?\n/);
  const fm = (() => {
    if (lines[0] !== '---') return 0;
    const end = lines.slice(1, 200).findIndex(l => l === '---' || l === '...');
    return end < 0 ? 0 : end + 2;
  })();
  let fence = null;
  return lines.map((text, i) => {
    const dropped = text.trim() === '' && doc.lines[i].trim() !== '';
    const inFm = i < fm;
    let code = false;
    if (!inFm && !dropped) {
      const f = text.match(/^ {0,3}(`{3,}|~{3,})/);
      if (fence) {
        code = true;
        if (f && f[1][0] === fence[0] && f[1].length >= fence.length && text.trim() === f[1]) fence = null;
      } else if (f) {
        code = true;
        fence = f[1];
      }
    }
    return { n: i + 1, text: text.trimEnd(), dropped, frontmatter: inFm, code };
  });
}

function headingsOf(cl) {
  const out = [];
  for (const l of cl) {
    if (l.dropped || l.frontmatter || l.code) continue;
    const m = l.text.match(/^(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$/);
    if (m) out.push({ n: l.n, level: m[1].length, heading: m[2].trim() });
  }
  return out;
}

function snippet(doc, cl, terms, lines) {
  const lower = t => t.toLocaleLowerCase();
  const cands = (lines || [])
    .map(n => cl[n - 1])
    .filter(l => l && !l.dropped)
    .map(l => ({ l, count: terms.filter(t => lower(l.text).includes(t)).length }))
    .filter(c => c.count);
  const best = list => list.sort((a, b) => b.count - a.count || a.l.n - b.l.n)[0];
  const prose = best(cands.filter(c => !c.l.code && !c.l.frontmatter));
  const code = best(cands.filter(c => c.l.code));
  const around = n => {
    const prev = cl[n - 2];
    const out = prev && !prev.dropped && prev.text.trim() ? [prev.text, cl[n - 1].text] : [cl[n - 1].text];
    const cap = out.length + 2;
    for (let i = n; i < cl.length && out.length < cap; i++) {
      const l = cl[i];
      if (l.dropped || !l.text.trim()) continue;
      if (!l.code && /^#{1,6}\s/.test(l.text)) break;
      out.push(l.text);
    }
    return out.join('\n');
  };
  if (prose || code) {
    const n = (prose || code).l.n;
    return { line: n, context: around(n), match: prose ? 'body' : 'code' };
  }
  const body = cl.filter(l => !l.dropped && !l.frontmatter && !l.code);
  const first = body.findIndex(l => l.text.trim() && !/^#{1,6}\s|^(?:-{3,}|\*{3,})$/.test(l.text));
  if (first >= 0) {
    const para = [];
    for (let i = first; i < body.length && para.length < 3 && body[i].text.trim() && !/^#{1,6}\s/.test(body[i].text); i++) {
      para.push(body[i]);
    }
    return { line: body[first].n, context: para.map(l => l.text).join('\n'), match: 'fallback' };
  }
  const any = body.find(l => l.text.trim());
  return { line: any ? any.n : 1, context: any ? any.text : '', match: 'fallback' };
}

function termsFor(query) {
  const terms = [...new Set(query.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean))];
  if (!terms.length) throw Error('Search query is empty');
  if (query.length > 500 || terms.length > 30) throw Error('Search query too long');
  return terms;
}

function matches(root, docs, terms) {
  const hits = new Map();
  for (let start = 0; start < docs.length; start += 80) {
    const args = ['--no-config', '--json', '--fixed-strings', '--ignore-case', '--no-heading'];
    for (const term of terms) args.push('-e', term);
    args.push('--', ...docs.slice(start, start + 80).map(d => d.path));
    const r = spawnSync('rg', args, { cwd: root, encoding: 'utf8', maxBuffer: 16 * 1024 * 1024, windowsHide: true });
    if (r.error) throw Error(`ripgrep (rg) unavailable: ${r.error.message}`);
    if (r.status !== 0 && r.status !== 1) throw Error(`ripgrep failed: ${r.stderr.trim()}`);
    for (const line of r.stdout.trim().split('\n').filter(Boolean)) {
      const item = JSON.parse(line);
      if (item.type !== 'match') continue;
      const p = normalize(item.data.path.text);
      const list = hits.get(p) || [];
      list.push(item.data.line_number);
      hits.set(p, list);
    }
  }
  return hits;
}

function search(query, { root = ROOT, includeHistory = false, limit = 5, baseline = false, maxChars, corpus, ...filterOptions } = {}) {
  const resolvedRoot = path.resolve(root);
  const cfg = loadConfig(resolvedRoot);
  if (!Number.isInteger(limit) || limit < 1 || limit > 100) throw Error('limit must be 1–100');
  const max = intOption(maxChars, 'max-chars', 40, 4000, 600);
  const filter = searchFilters(filterOptions);
  const terms = termsFor(query);
  const docs = (corpus || managed(resolvedRoot, includeHistory, cfg))
    .filter(d => (!filter.kind || docKind(d.path) === filter.kind) && (!filter.path || d.path.startsWith(filter.path)));
  const hits = matches(resolvedRoot, docs, terms);
  const deprecatedStatuses = cfg._compiled.deprecatedStatuses;
  const dateLabelRe = cfg._compiled.dateLabelRe;
  const unmarked = cfg.statuses.unmarked_label || 'unmarked';
  const results = [];
  for (const doc of docs) {
    if (!hits.has(doc.path)) continue;
    let m; try { m = metadata(doc); } catch { m = null; }
    const title = (doc.text.match(/^#\s+(.+)$/m) || [null, doc.path])[1];
    const aliases = Array.isArray(m?.aliases) ? m.aliases.join(' ').toLocaleLowerCase() : '';
    const body = stripHeader(doc.text).replace(/^(`{3,}|~{3,})[^\n]*\n[\s\S]*?^\1[^\n]*$/gm, '').toLocaleLowerCase();
    const heading = title.toLocaleLowerCase();
    const coverage = terms.filter(t => body.includes(t) || aliases.includes(t)).length;
    const score = coverage * 100
      + terms.filter(t => heading.includes(t)).length * 30
      + terms.filter(t => aliases.includes(t)).length * 25
      + (body.includes(query.toLocaleLowerCase()) ? 15 : 0);
    const snip = snippet(doc, cleanLines(doc), terms, hits.get(doc.path));
    const ctx = cut(snip.context, max);
    const checked = m?.checked || (dateLabelRe && (doc.text.match(dateLabelRe) || [])[1]) || null;
    results.push({
      path: doc.path,
      title,
      line: snip.line,
      context: ctx.text,
      context_truncated: ctx.truncated,
      match: snip.match,
      checked,
      status: m?.status || unmarked,
      history: doc.history,
      id: typeof m?.id === 'string' ? m.id : null,
      kind: docKind(doc.path),
      score,
    });
  }
  results.sort(baseline
    ? (a, b) => a.path.localeCompare(b.path, 'en')
    : (a, b) => Number(a.history || deprecatedStatuses.has(a.status)) - Number(b.history || deprecatedStatuses.has(b.status))
      || b.score - a.score
      || a.path.localeCompare(b.path, 'en'));
  return results.slice(0, limit);
}

function readDocument(target, { root = ROOT, section, occurrence, offset = 0, maxChars } = {}) {
  const resolvedRoot = path.resolve(root);
  const cfg = loadConfig(resolvedRoot);
  const max = intOption(maxChars, 'max-chars', 20, 100000, 6000);
  if (typeof target !== 'string' || !target.trim()) throw Error('Empty document target');
  if (!Number.isInteger(offset) || offset < 0) throw Error('offset must be a nonnegative integer');
  if (occurrence !== undefined && (section === undefined || !Number.isInteger(occurrence) || occurrence < 1)) {
    throw Error('occurrence needs --section and must be a positive integer');
  }
  const docs = managed(resolvedRoot, true, cfg);
  const t = target.trim();
  let doc;
  if (/^doc_/i.test(t) && !/[\\/]/.test(t) && !/\.md$/i.test(t)) {
    if (!documents.ID_RE.test(t.toLowerCase())) throw Error(`Invalid document ID: ${t.slice(0, 60)}`);
    const found = docs.filter(d => { try { return String(metadata(d)?.id).toLowerCase() === t.toLowerCase(); } catch { return false; } });
    if (!found.length) throw Error(`Document ID not found: ${t}`);
    if (found.length > 1) throw Error(`Duplicate document ID ${t}: ${found.map(d => d.path).sort().join(', ')}`);
    doc = found[0];
  } else {
    const rel = relPath(t, 'document path', { md: true });
    doc = docs.find(d => d.path === rel);
    if (!doc) throw Error(`Document not found in the allowlisted scope: ${rel}`);
  }
  let m = null, metadataError = false;
  try { m = metadata(doc); } catch { metadataError = true; }
  const cl = cleanLines(doc);
  const total = doc.text.endsWith('\n') ? doc.lines.length - 1 : doc.lines.length;
  let content, sec = null;
  if (section === undefined) {
    content = cl.filter(l => !l.dropped).map(l => l.text).join('\n');
  } else {
    if (typeof section !== 'string' || !section.trim() || section.length > 200) throw Error('Invalid section');
    const q = section.trim().match(/^(#{1,6})[ \t]+(.+)$/);
    const want = (q ? q[2] : section).trim();
    const level = q ? q[1].length : null;
    const hs = headingsOf(cl);
    const found = hs.filter(h => h.heading === want && (level === null || h.level === level));
    if (!found.length) {
      throw Error(`Section not found: ${section.trim()}. Headings: ${hs.slice(0, 20).map(h => `${'#'.repeat(h.level)} ${h.heading} (line ${h.n})`).join('; ') || '(none)'}${hs.length > 20 ? '; …' : ''}`);
    }
    if (found.length > 1 && occurrence === undefined) {
      throw Error(`Ambiguous section ${section.trim()}: ${found.map(h => `line ${h.n}`).join(', ')}; use --occurrence N or include the heading level`);
    }
    const h = found[(occurrence || 1) - 1];
    if (!h) throw Error(`Section occurrence ${occurrence} not found; ${found.length} match`);
    const next = hs.find(x => x.n > h.n && x.level <= h.level);
    const end = next ? next.n - 1 : total;
    content = cl.filter(l => !l.dropped && l.n >= h.n && l.n <= end).map(l => l.text + '\n').join('');
    sec = { heading: h.heading, level: h.level, start_line: h.n, end_line: end };
  }
  if (offset > content.length) throw Error(`offset ${offset} is beyond the content length ${content.length}`);
  if (offset > 0 && /[\udc00-\udfff]/.test(content[offset]) && /[\ud800-\udbff]/.test(content[offset - 1])) {
    throw Error('offset splits a character');
  }
  let end = Math.min(content.length, offset + max);
  if (end < content.length && /[\ud800-\udbff]/.test(content[end - 1])) end--;
  const title = (doc.text.match(/^#\s+(.+)$/m) || [null, doc.path])[1];
  const unmarked = cfg.statuses.unmarked_label || 'unmarked';
  return {
    path: doc.path,
    id: typeof m?.id === 'string' ? m.id : null,
    title,
    kind: docKind(doc.path),
    status: m?.status || unmarked,
    checked: m?.checked || null,
    history: doc.history,
    metadata_error: metadataError,
    section: sec,
    total_chars: content.length,
    offset,
    truncated: end < content.length,
    next_offset: end < content.length ? end : null,
    content: content.slice(offset, end),
  };
}

// Size budgets count the file as if it carried no identity metadata: a valid knowledge.id and valid references
// are excluded, bounded separately at identity_overhead_bytes per file. Everything else keeps counting.
const IDENTITY_OVERHEAD_LIMIT = 64 * 1024;
const validReferences = v => Array.isArray(v) && v.every(
  r => r && typeof r === 'object' && !Array.isArray(r)
    && Object.keys(r).sort().join() === 'id,relation'
    && typeof r.id === 'string' && documents.ID_RE.test(r.id)
    && documents.RELATIONS.has(r.relation),
);

function metadataBudget(text) {
  const bytes = Buffer.byteLength(text);
  const same = { bytes, budgeted: bytes, overhead: 0, excluded: [] };
  let head;
  try { head = documents.splitHead(text); } catch { return same; }
  if (!head.metadata) return same;
  const rest = { ...head.metadata }, excluded = [];
  if (typeof rest.id === 'string' && documents.ID_RE.test(rest.id)) { delete rest.id; excluded.push('id'); }
  if ('references' in rest && validReferences(rest.references)) { delete rest.references; excluded.push('references'); }
  if (!excluded.length) return same;
  const stripped = Object.keys(rest).length ? documents.renderHead(head, rest) : head.bom + head.frontmatter + head.body;
  const budgeted = Math.min(bytes, Buffer.byteLength(stripped));
  return { bytes, budgeted, overhead: bytes - budgeted, excluded };
}

function doctor(root = ROOT) {
  const resolvedRoot = path.resolve(root);
  const errors = [];
  let sqliteOk = false;
  try { require('node:sqlite'); sqliteOk = true; } catch (e) { errors.push(`node:sqlite unavailable (Node.js 22.5+ required): ${e.message}`); }

  const rg = spawnSync('rg', ['--version'], { encoding: 'utf8', windowsHide: true });
  const rgOk = !rg.error && rg.status === 0;
  const rgVersion = rgOk ? rg.stdout.split(/\r?\n/)[0].trim() : null;
  if (!rgOk) errors.push('ripgrep (rg) is not available on PATH (required for knowledge.cjs search)');

  const gitCheck = spawnSync('git', ['-C', resolvedRoot, 'rev-parse', '--show-toplevel'], { encoding: 'utf8', windowsHide: true });
  const gitOk = !gitCheck.error && gitCheck.status === 0;

  let configOk = false, configInfo = null;
  try {
    const cfg = loadConfig(resolvedRoot);
    configOk = true;
    configInfo = {
      exists: cfg._meta.exists,
      language: cfg.language,
      timezone: cfg.timezone,
      index: cfg.paths.index,
      state_md: cfg.paths.state_md,
      state_json: cfg.paths.state_json,
    };
  } catch (e) {
    errors.push(`config error: ${e.message}`);
  }

  return {
    ok: errors.length === 0,
    root: resolvedRoot,
    node: process.version,
    node_sqlite: sqliteOk,
    ripgrep: { ok: rgOk, version: rgVersion },
    git: gitOk,
    config: configInfo,
    config_ok: configOk,
    errors,
  };
}

// ---------- CLI ----------
const OPTIONS = {
  search: ['history', 'json', 'limit', 'kind', 'path', 'max-chars', 'root'],
  read: ['json', 'section', 'occurrence', 'offset', 'max-chars', 'root'],
  audit: ['strict', 'today', 'json', 'root'],
  doctor: ['json', 'root'],
};
const FLAGS = new Set(['history', 'json', 'strict']);
const INTS = { limit: 'limit', occurrence: 'occurrence', offset: 'offset', 'max-chars': 'maxChars' };
const USAGE = `Usage: node scripts/knowledge.cjs <command> [options]
  search <keywords> [--kind K] [--path PREFIX] [--limit N] [--max-chars N] [--history] [--root DIR] [--json]
  read <doc_ID|path.md> [--section HEADING] [--occurrence N] [--offset N] [--max-chars N] [--root DIR] [--json]
  audit [--strict] [--today YYYY-MM-DD] [--root DIR] [--json]
  doctor [--root DIR] [--json]`;

function parseArgs(mode, args) {
  const allowed = OPTIONS[mode], options = {}, words = [];
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (!a.startsWith('--')) { words.push(a); continue; }
    const name = a.slice(2);
    const allKnown = new Set(Object.values(OPTIONS).flat());
    if (!allKnown.has(name)) throw Error(`Unknown option: ${a}`);
    if (!allowed.includes(name)) throw Error(`${a} is not a ${mode} option`);
    const key = INTS[name] || (name === 'history' ? 'includeHistory' : name);
    if (key in options) throw Error(`Duplicate option: ${a}`);
    if (FLAGS.has(name)) { options[key] = true; continue; }
    const value = args[++i];
    if (value === undefined || (value.startsWith('--') && !['path', 'section'].includes(name))) {
      throw Error(`Missing value for ${a}`);
    }
    if (INTS[name]) {
      if (!/^\d+$/.test(value)) throw Error(`${a} must be a nonnegative integer`);
      options[key] = Number(value);
    } else {
      options[key] = value;
    }
  }
  return { options, words };
}

function main(args) {
  const mode = args.shift();
  if (mode === '--help' || mode === '-h' || mode === 'help') { console.log(USAGE); return; }
  if (!OPTIONS[mode]) throw Error(USAGE);
  const { options, words } = parseArgs(mode, args);
  const root = options.root || ROOT;
  if (mode === 'search') {
    const results = search(words.join(' '), { ...options, root });
    if (options.json) console.log(JSON.stringify(results, null, 2));
    else if (!results.length) console.log('No results. Try fewer keywords or --history.');
    else {
      for (const r of results) {
        console.log(`${r.path}:${r.line} | ${r.title} | checked ${r.checked || 'unmarked'} | ${r.status}${r.history ? ' | history' : ''}\n${r.context}${r.context_truncated ? ' [truncated]' : ''}\n`);
      }
    }
  } else if (mode === 'read') {
    if (words.length !== 1) throw Error('read takes exactly one document ID or path');
    const r = readDocument(words[0], { ...options, root });
    if (options.json) console.log(JSON.stringify(r, null, 2));
    else {
      console.log(`# ${r.path} | ${r.id || 'no-id'} | ${r.kind} | ${r.status} | checked ${r.checked || 'unmarked'}${r.history ? ' | history' : ''}${r.section ? ` | section "${r.section.heading}" L${r.section.start_line}-${r.section.end_line}` : ''}`);
      process.stdout.write(r.content + (r.content.endsWith('\n') ? '' : '\n'));
      if (r.truncated) console.log(`[truncated: ${r.offset + r.content.length} of ${r.total_chars} chars shown; continue with --offset ${r.next_offset}]`);
    }
  } else if (mode === 'audit') {
    if (words.length) throw Error('audit takes no positional arguments');
    const result = audit(root, options);
    console.log(JSON.stringify(result, null, 2));
    if (result.errors.length) process.exitCode = 1;
  } else if (mode === 'doctor') {
    if (words.length) throw Error('doctor takes no positional arguments');
    const result = doctor(root);
    console.log(JSON.stringify(result, null, 2));
    if (!result.ok) process.exitCode = 1;
  }
}

if (require.main === module) {
  try { main(process.argv.slice(2)); }
  catch (e) { console.error(e.message); process.exitCode = 2; }
}

module.exports = {
  inventory, managed, metadataBudget, IDENTITY_OVERHEAD_LIMIT,
  metadata, audit, search, readDocument, doctor, docKind, validDate, KINDS,
};
