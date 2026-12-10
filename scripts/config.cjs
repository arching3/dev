// Shared configuration loader for the local document memory system.
// Reads optional `doc-memory.config.json` from the target repository root and merges it over safe defaults.
// Zero external dependencies; Node.js built-ins only.
const fs = require('node:fs');
const path = require('node:path');

const CONFIG_FILENAME = 'doc-memory.config.json';

const LANGUAGE_PRESETS = {
  en: {
    timezone: 'UTC',
    statuses: {
      valid: ['confirmed', 'assumption', 'unverified', 'deprecated'],
      deprecated: ['deprecated'],
      unmarked_label: 'unmarked',
    },
    history: {
      path_patterns: ['^docs/(?:archive|logs|sources)/'],
      redirect_heading_patterns: ['^# Redirect\\s', '^# Moved\\s'],
    },
    date_labels: ['Checked', 'Updated', 'Date', 'As of'],
  },
  ko: {
    timezone: 'Asia/Seoul',
    statuses: {
      valid: ['확정', '가정', '미확인', '폐기'],
      deprecated: ['폐기'],
      unmarked_label: '미표기',
    },
    history: {
      path_patterns: ['^docs/(?:archive|logs|sources)/'],
      redirect_heading_patterns: ['^# 이동 안내\\s', '^# Redirect\\s'],
    },
    date_labels: ['확인일', '기준일', '날짜', 'Checked', 'Updated', 'Date'],
  },
};

const BASE_DEFAULTS = {
  version: 1,
  language: 'en',
  timezone: 'UTC',
  paths: {
    index: 'docs/INDEX.md',
    state_md: 'docs/state/current.md',
    state_json: 'docs/state/current.json',
    open_items: 'docs/state/open-items.md',
    cache_dir: '.cache',
    db: '.cache/documents.sqlite',
  },
  statuses: LANGUAGE_PRESETS.en.statuses,
  history: LANGUAGE_PRESETS.en.history,
  audit: {
    entry_paths: ['README.md', 'AGENTS.md', 'CLAUDE.md', 'GEMINI.md', 'docs'],
    allowed_hidden_dirs: ['.claude', '.agents', '.agent', '.gemini', '.github', '.codex'],
    blocked_dirs: [
      'node_modules', 'vendor', 'venv', '.venv', '__pycache__',
      'tmp', 'temp', 'cache', '.cache', 'dist', 'build', 'out',
      '.next', '.nuxt', '.turbo', 'coverage', 'site-packages',
      'private', 'data', 'secrets', 'test-results', 'playwright-report',
      '.obsidian', '.pytest_cache', '.runtime', '.orca-preparing',
    ],
    blocked_name_pattern: '(?:secret|credential|customer[-_ ]?raw|private[-_ ]?key)',
    safe_names: ['customer-research'],
  },
  budgets: {
    identity_overhead_bytes: 65536,
    files: {
      'AGENTS.md': 6144,
      'docs/INDEX.md': 5120,
      'docs/state/current.md': 6144,
      'docs/state/current.json': 4096,
    },
  },
  date_labels: LANGUAGE_PRESETS.en.date_labels,
};

function isPlainObject(v) {
  return Boolean(v) && typeof v === 'object' && !Array.isArray(v);
}

function deepMerge(base, override) {
  if (!isPlainObject(override)) return structuredClone(base);
  const out = structuredClone(base);
  for (const [k, v] of Object.entries(override)) {
    if (isPlainObject(v) && isPlainObject(out[k])) out[k] = deepMerge(out[k], v);
    else if (v !== undefined) out[k] = structuredClone(v);
  }
  return out;
}

function compileRegexList(patterns, label) {
  if (!Array.isArray(patterns)) throw Error(`${label} must be an array of regex strings`);
  return patterns.map(p => {
    if (typeof p !== 'string' || !p) throw Error(`${label} entries must be non-empty strings`);
    try { return new RegExp(p); } catch (e) { throw Error(`Invalid regex in ${label} (${p}): ${e.message}`); }
  });
}

function compileHeadingRegexList(patterns, label) {
  if (!Array.isArray(patterns)) throw Error(`${label} must be an array of regex strings`);
  return patterns.map(p => {
    if (typeof p !== 'string' || !p) throw Error(`${label} entries must be non-empty strings`);
    try { return new RegExp(p, 'm'); } catch (e) { throw Error(`Invalid regex in ${label} (${p}): ${e.message}`); }
  });
}

function loadConfig(root) {
  const resolvedRoot = path.resolve(root);
  const configPath = path.join(resolvedRoot, CONFIG_FILENAME);
  let raw = null;
  let exists = false;
  if (fs.existsSync(configPath)) {
    exists = true;
    const text = fs.readFileSync(configPath, 'utf8');
    try { raw = JSON.parse(text); } catch (e) { throw Error(`${CONFIG_FILENAME}: invalid JSON (${e.message})`); }
    if (!isPlainObject(raw)) throw Error(`${CONFIG_FILENAME}: root value must be a JSON object`);
  }

  const lang = typeof raw?.language === 'string' ? raw.language.trim().toLowerCase() : 'en';
  const preset = LANGUAGE_PRESETS[lang] || LANGUAGE_PRESETS.en;
  const seeded = deepMerge(BASE_DEFAULTS, {
    language: lang,
    timezone: preset.timezone,
    statuses: preset.statuses,
    history: preset.history,
    date_labels: preset.date_labels,
  });

  // Replace `budgets.files` explicitly if provided so users can remove or rename budgeted files.
  const cfg = deepMerge(seeded, raw || {});
  if (raw && isPlainObject(raw.budgets) && isPlainObject(raw.budgets.files)) {
    cfg.budgets.files = structuredClone(raw.budgets.files);
  }

  const blockedDirs = new Set((cfg.audit.blocked_dirs || []).map(s => String(s).toLowerCase()));
  const allowedHidden = new Set(cfg.audit.allowed_hidden_dirs || []);
  const safeNames = new Set((cfg.audit.safe_names || []).map(s => String(s).toLowerCase()));
  let blockedNameRe = null;
  if (cfg.audit.blocked_name_pattern) {
    try { blockedNameRe = new RegExp(cfg.audit.blocked_name_pattern, 'i'); }
    catch (e) { throw Error(`${CONFIG_FILENAME}: invalid audit.blocked_name_pattern (${e.message})`); }
  }

  const historyPathRes = compileRegexList(cfg.history.path_patterns, 'history.path_patterns');
  const redirectHeadingRes = compileHeadingRegexList(cfg.history.redirect_heading_patterns, 'history.redirect_heading_patterns');
  const escapedDateLabels = (cfg.date_labels || [])
    .filter(s => typeof s === 'string' && s.trim())
    .map(s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const dateLabelRe = escapedDateLabels.length
    ? new RegExp(`(?:${escapedDateLabels.join('|')}):\\s*(\\d{4}-\\d{2}-\\d{2})`, 'i')
    : null;

  return {
    ...cfg,
    _meta: { root: resolvedRoot, configPath, exists },
    _compiled: {
      blockedDirs,
      allowedHidden,
      safeNames,
      blockedNameRe,
      historyPathRes,
      redirectHeadingRes,
      dateLabelRe,
      validStatuses: new Set(cfg.statuses.valid || []),
      deprecatedStatuses: new Set(cfg.statuses.deprecated || []),
    },
  };
}

function isHistorical(cfg, relPath, text = '') {
  const c = cfg._compiled;
  if (c.historyPathRes.some(re => re.test(relPath))) return true;
  if (text && c.redirectHeadingRes.some(re => re.test(text))) return true;
  return false;
}

function isBlockedPath(cfg, relPath) {
  const c = cfg._compiled;
  const parts = relPath.split('/');
  return parts.some((seg, i) => {
    const low = seg.toLowerCase();
    if (c.blockedDirs.has(low)) return true;
    if (seg.startsWith('.')) return !(i < parts.length - 1 && c.allowedHidden.has(seg));
    if (c.blockedNameRe && c.blockedNameRe.test(seg) && !c.safeNames.has(low)) return true;
    return false;
  });
}

function todayInTimezone(timezone) {
  try {
    return new Date().toLocaleDateString('en-CA', { timeZone: timezone || 'UTC' });
  } catch {
    return new Date().toISOString().slice(0, 10);
  }
}

module.exports = {
  CONFIG_FILENAME,
  LANGUAGE_PRESETS,
  BASE_DEFAULTS,
  loadConfig,
  isHistorical,
  isBlockedPath,
  todayInTimezone,
};
