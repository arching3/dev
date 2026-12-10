---
name: doc-memory-cli
description: Search and read a repository's local document memory, audit document metadata, and keep the derived SQLite index and state hashes in sync using the vendored scripts/knowledge.cjs, documents.cjs, document-sync.cjs, and memory.cjs. Use for finding local evidence, checking document metadata, or refreshing memory after an authorized doc edit.
---
<!-- knowledge: {"id":"doc_ec4c1831-fc30-4e45-808a-140c274d1aa8"} -->

# doc-memory-cli

Zero-dependency CLIs (Node.js >= 22.5, `rg`) run from the repository root. All accept `--root DIR`. This skill does not expand permissions: only edit docs when the task authorizes it, and never push.

## Find and read (read-only)

```
node scripts/knowledge.cjs doctor                       # environment + index health
node scripts/knowledge.cjs search <keywords> [--kind K] [--path PREFIX] [--limit N] [--max-chars N] [--history] [--json]
node scripts/knowledge.cjs read <doc_ID|path.md> [--section HEADING] [--occurrence N] [--offset N] [--max-chars N] [--json]
node scripts/knowledge.cjs audit [--strict] [--today YYYY-MM-DD] [--json]
```

1. Search with 2-4 specific keywords; history (logs/archives) is hidden unless `--history`.
2. Read the hit with `--section` and a small `--max-chars`; page with `--offset`.
3. Check `status` and `checked` before trusting a result. Prefer originals over summaries.
4. `audit` reports missing/invalid metadata, stale dates, and broken links; `--strict` turns warnings into failures.

## Inspect the graph

```
node scripts/documents.cjs show <id|path> [--body]
node scripts/documents.cjs relations <id|path> [--direction in|out|both] [--relation R]
node scripts/documents.cjs query [--kind K] [--status S] [--alias A] [--relation R] [--target id|path] [--history|--current] [--limit N]
node scripts/documents.cjs rebuild | check
node scripts/documents.cjs register --dry-run           # preview ID/index changes
```

The SQLite DB (`.cache/documents.sqlite`, override with `DOC_MEMORY_DB` or `--db`) is derived and per worktree. Rebuild it after a Git merge or branch switch; never commit it.

## After editing documents

1. Keep the head `<!-- knowledge: {...} -->` comment valid (`status`, `checked`, `sources`). Never invent or copy `id`/`references`.
2. Run `node scripts/document-sync.cjs sync` (exit 0 ok, 1 refused, 2 usage/lock/runtime error, 3 partial: rerun).
3. Run `node scripts/document-sync.cjs check` and `node scripts/memory.cjs check [--strict]`.
4. A hash refresh does not review meaning: if a source changed, update dependent summaries (`docs/state/current.*`) by hand first. Use `sync --refresh-all-hashes` only after reviewing every change.
5. `node scripts/memory.cjs sync` is a hash-only refresh for setups that do not use `document-sync.cjs`.

## Rules

- Keep entry files within budget (AGENTS.md 6 KiB, INDEX 5 KiB, current.md 6 KiB, current.json 4 KiB by default).
- Unmeasured or unverified is not true; record it in `docs/state/open-items.md`.
- No secrets or personal data in docs. Report commands not run as not verified.