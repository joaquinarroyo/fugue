---
name: update-docs
description: Auto-document project docs (AGENTS.md, README.md) based on what changed before a commit. Use this skill EVERY TIME the user is about to commit, asks to update docs, says "actualizar docs", "auto-doc", "qué hay que documentar", or whenever code changes have been staged or recently made. Triggers automatically alongside the git-commit skill — if the user is committing, run this first to catch doc updates that should go in the same commit.
---

# update-docs — Auto Documentation Before Committing

This skill inspects what changed in the repo and updates the relevant project docs so they stay in sync with the code.

There is **no `CHANGELOG.md`** — it was deleted in commit `1633f812`. The git history is
the changelog: a good Conventional Commits message is the entry. Do not recreate the file,
and do not open a "changelog" section in any other doc.

## Which docs to update and when

| Doc | Update when… |
|-----|-------------|
| `AGENTS.md` | New modules or files, new CLI sub-commands or flags, new experiments (E-numbers), CSV schema changes, new helpers or registries, changed architecture overview, changed code conventions or CI, a new skill under `.claude/skills/`. |
| `README.md` | New dependencies, changed setup steps, changed hardware/software requirements, changed install commands, a new `fugue` sub-command, a change to what a user-visible command produces. |
| `.claude/skills/*/SKILL.md` | A path, flag, filename or output the skill spells out changed. A skill that describes a flag that no longer exists is worse than no skill. |

`CLAUDE.md` is just a pointer to `AGENTS.md` — it never needs an update of its own.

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
- Changes to `pyproject.toml`, `setup.sh`, `.github/workflows/ci.yml`

### 2. Decide which docs need updates

For each doc in the table above, decide yes/no based on the diff. Be conservative — only update what's genuinely affected.

### 3. Update AGENTS.md (if needed)

AGENTS.md is the project guide Claude reads to understand the codebase. Its sections, and
what makes each one stale:

| Section | Update when |
|---------|-------------|
| `Architecture` | New classes, files, or strategy implementations — including its `Key files:` block |
| `Key commands` | The `fugue` CLI changed (sub-commands, flags, quality gates) |
| `runs/ layout and CSV schema` | Column added/renamed — keep the count in the header (`master_groups.csv (26)`) honest |
| `Code conventions` | Formatter, type checker, or registration pattern changed |
| `Dependencies` / `CI` | `pyproject.toml`, `setup.sh` or the workflow changed |
| `Configuration (environment)` | A `FUGUE_*` variable was added or its default moved |
| `Experiment size classification` | New model tier or VRAM class |
| `Available skills` | A skill was added, removed, or its triggers changed |

Keep AGENTS.md terse — it's consumed as context, not read as prose. Prefer tables and bullet lists over paragraphs. English only, like the rest of the code.

### 4. Update README.md (if needed)

README is for a human setting the project up and running it — and it is written **in
Spanish**, so keep it that way. Update only if:
- New system packages are required, or `setup.sh` changed
- Python version or driver requirement changed
- Install steps changed
- A new sub-command was added to `fugue` (see `core/commands.py`) — the `Uso` table lists them
- What a command produces changed (the `Qué produce` tree, the `Figuras y tablas` examples)
- The experiment catalogue grew (the `Experimentos` table: families, ID ranges, K)

### 5. Check the skills the change touches

A refactor that moves a path or renames a flag silently rots `.claude/skills/`. Grep for
whatever moved before committing:

```bash
grep -rn "old_path\|--old-flag" .claude/skills/ AGENTS.md README.md
```

### 6. Stage and confirm

After updating, show the user a brief summary:
```
Updated:
- AGENTS.md: added <X> to the Key files block
- README.md: nueva fila en la tabla de subcomandos para `fugue simulate`
```
Then let the git-commit skill handle the actual commit message.

## Examples

### Example: new helper function added

Diff shows a new function `cache_hardware_reads()` in `helpers/hardware.py`.

→ AGENTS.md: no change, unless it appears in the architecture overview or changes a documented behaviour.
→ README: no change.

### Example: new experiment E18 added to `helpers/experiments.py`

→ AGENTS.md: update the `E01–E17` ranges (intro, execution environment, the `Key files:` block) to `E01–E18`.
→ README: add it to the `Experimentos` table if it changes a family's ID range or K.

### Example: new CLI flag `--compile` added

→ AGENTS.md: add `--compile` to the `Key commands` examples.
→ README: add it to the `Uso` section only if a user runs into it; no change to install/setup.
→ `.claude/skills/run-experiment/SKILL.md`: add it to the flag table — that is where flags are documented for day-to-day use.

### Example: new column `compile` added to master_groups.csv

→ AGENTS.md: update the CSV schema section, including the column count.
→ `.claude/skills/analyze-results/SKILL.md`: add the column to its reference table.
→ README: no change (the schema lives in AGENTS.md; README points at it).

## What NOT to document

- Fixing a typo or formatting (`ruff format`)
- Adding run data to `runs/`
- A new render under `figs/`
- Adding a paper to `thesis/docs/papers/`
- VRAM profiling data in `ram_profiles.json`
- Anything where the only change is "added result" or "added data"
