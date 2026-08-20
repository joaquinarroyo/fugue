---
name: update-docs
description: Auto-document project docs (CHANGELOG.md, AGENTS.md, README.md) based on what changed before a commit. Use this skill EVERY TIME the user is about to commit, asks to update docs, says "actualizar docs", "auto-doc", "qué hay que documentar", or whenever code changes have been staged or recently made. Triggers automatically alongside the git-commit skill — if the user is committing, run this first to catch doc updates that should go in the same commit.
---

# update-docs — Auto Documentation Before Committing

This skill inspects what changed in the repo and updates the relevant project docs so they stay in sync with the code.

## Which docs to update and when

| Doc | Update when… |
|-----|-------------|
| `CHANGELOG.md` | Any architectural or design change: new functions, ABCs, refactors, scheduling logic, concurrency estimation, CSV schema changes, new CLI flags. **Never** add entries for results, plots, VRAM data, paper additions, or black/isort formatting. |
| `AGENTS.md` | New modules or files, new CLI commands or flags, new experiments (E-numbers), schema changes, new helpers or registries, changed architecture overview. |
| `README.md` | New dependencies, changed setup steps, changed hardware/software requirements, changed install commands. |

If a doc doesn't need updating, skip it — don't add empty or trivial entries.

## Step-by-step workflow

### 1. Inspect changes

```bash
git diff --stat HEAD          # overview of what changed
git diff HEAD -- <file>       # detailed diff for each relevant file
git status                    # catch untracked files too
```

Read the diff output carefully. Pay attention to:
- New functions, classes, or methods added
- Logic changes in executors, workloads, hardware estimation, or training
- Schema changes (new columns in CSVs, new fields in JobSpec/SplitSpec)
- New CLI flags or removed flags
- New files or renamed files
- Changes to `requirements/`, `setup.sh`, `pyproject.toml`

### 2. Decide which docs need updates

For each doc in the table above, decide yes/no based on the diff. Be conservative — only update what's genuinely affected.

### 3. Update CHANGELOG.md (if needed)

**Format** — always prepend under `## [Unreleased] — branch \`main\``:

```markdown
### `path/to/changed_file.py`
- **`FunctionOrClass` description of change.** One or two sentences explaining *what* changed and *why* it matters. Focus on design intent, not line-level detail.
```

Rules:
- Group changes by file. Use the file path as a heading.
- Each bullet names the function/class first, in bold backticks, then explains the change.
- Explain the *design rationale* — why this is better, what problem it solves — not just what the diff shows.
- Keep it under ~5 bullets per file. If more are needed, summarise.
- If `## [Unreleased]` section doesn't exist yet, create it at the top after the title and intro.

### 4. Update AGENTS.md (if needed)

AGENTS.md is the project guide that Claude reads to understand the codebase. Update:
- **Architecture** section: if new classes, files, or strategy implementations were added
- **Key commands** section: if CLI changed
- **Key files** section: if new helpers, registries, or modules were added
- **CSV schema** section: if column names changed

Keep AGENTS.md terse — it's consumed as context, not read as prose. Prefer tables and bullet lists over paragraphs.

### 5. Update README.md (if needed)

README is for human setup/installation. Update only if:
- New system packages are required
- Python version requirement changed
- Install steps changed
- A new sub-command was added to `fugue` (see `core/commands.py`)

### 6. Stage and confirm

After updating, show the user a brief summary:
```
Updated:
- CHANGELOG.md: added entry for <file> — <one-line description>
- AGENTS.md: added <X> to Key files section
```
Then let the git-commit skill handle the actual commit message.

## Examples

### Example: new helper function added

Diff shows a new function `cache_hardware_reads()` in `helpers/hardware.py`.

→ CHANGELOG: add bullet under `### \`helpers/hardware.py\`` explaining caching rationale.
→ AGENTS.md: likely no change (unless it's exposed in the architecture overview).
→ README: no change.

### Example: new experiment E16 added to experiments.json

→ CHANGELOG: no change (data additions don't go in changelog).
→ AGENTS.md: update range E01–E15 → E01–E16 if mentioned.
→ README: no change.

### Example: new CLI flag `--compile` added

→ CHANGELOG: add bullet under `### \`experiments/cli.py\`` explaining the flag.
→ AGENTS.md: add `--compile` to Key commands example.
→ README: no change (unless it changes install/setup).

### Example: new column `compile` added to master_groups.csv

→ CHANGELOG: add bullet under the executor/artifact file that produces it.
→ AGENTS.md: update the CSV schema section.
→ README: no change.

## What NOT to document

- Fixing a typo or formatting (`ruff format`)
- Adding run data to `runs/`
- A new render under `figs/`
- Adding a paper to `docs/papers/`
- VRAM profiling data in `ram_profiles.json`
- Anything where the only change is "added result" or "added data"
