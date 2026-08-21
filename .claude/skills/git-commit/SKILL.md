---
name: git-commit
description: Write semantic git commits following the Conventional Commits convention used throughout this repo. Use this skill whenever the user wants to commit changes, write a commit message, stage files, or review what changed before committing. Always trigger this skill when the user says "commit", "hacer commit", "qué commiteo", or asks how to describe a set of changes.
---

# Git Commit — Semantic Commits

This repo follows [Conventional Commits](https://www.conventionalcommits.org/). Every commit message takes the form:

```
<type>[optional scope]: <short description>
```

## Commit Types

| Type | When to use |
|------|-------------|
| `feat` | New feature, new experiment, new executor/workload |
| `fix` | Bug fix, corrects wrong behavior |
| `refactor` | Code restructure with no behavior change |
| `add` | Adding data, results, plots, papers (not code features) |
| `docs` | README, LaTeX thesis, comments only |
| `test` | Test scripts, sanity checks |
| `chore` | Deps, CI, tooling (ruff, mypy, pre-commit, pyproject.toml) |
| `perf` | Performance improvement (training loop, GPU monitoring) |

> `add:` is used in this repo for non-code additions (results, papers, plots). It's not standard Conventional Commits but is established practice here — keep using it.

## Scopes (optional but helpful)

Use a scope in parentheses to narrow the area of change:

```
feat(ray): implement per-workload native Ray APIs
fix(mps): restart daemon on VRAM overflow
docs(thesis): add speedup analysis section
add(results): E01–E15 second run data
```

Common scopes: `ray`, `mps`, `seq`, `cli`, `plots`, `registry`, `helpers`, `thesis`, `results`, `deps`.

## Examples from This Repo

```
feat: Refactor RayExecutor to use native Ray APIs per workload type
fix: Update README to reflect changes in training logic and experiment size categorization
feat: Add experiment size categorization and new plots for performance metrics
add: new experiments + results
refactor: Replace 'training' for 'ensemble'
chore: Add Black; centralize logging; replace prints; unify HPO
```

## Workflow

1. **See what changed**: `git status` and `git diff --stat`
2. **Stage selectively** if changes span multiple concerns:
   ```bash
   git add core/executors/ray.py helpers/hardware.py
   git commit -m "feat(ray): ..."

   git add runs/ figs/
   git commit -m "add(results): ..."
   ```
3. **Write the message**: short imperative description (<72 chars for the subject). Add a body after a blank line for non-obvious rationale.
4. **Avoid**: `git add .` when changes mix features + results + docs — split into logical commits.

## Quick Check Before Committing

```bash
git diff --stat HEAD        # what changed
git log --oneline -5        # recent commit style reference
```

## Multi-line commits (when needed)

```bash
git commit -m "feat(executors): add RayExecutor ensemble support

Uses per-workload Ray remote functions instead of generic actor pool.
Reduces scheduling overhead ~20% on E01–E03."
```

## Docs in the same commit

There is no `CHANGELOG.md` in this repo any more — the git history is the changelog.
What a feature or fix can still leave stale is `AGENTS.md` (architecture, key commands,
CSV schema, experiment ids) and `README.md` (install steps, dependencies, sub-commands).
Run the `update-docs` skill before writing the message, and put any doc edit it produces
in the same commit as the change that caused it.