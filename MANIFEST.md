# MANIFEST — goodhart-mol

**Original path:** `C:\mnt\00-goodhart-mol`

Trimmed copy for public GitHub. Originals were not modified.

## Kept

- Source / docs / config under this tree (~100 files, ~35 source)
- README, requirements/pyproject when present
- Small results / figures within the 10 MB / file and 20 MB results caps

## Dropped (this packaging pass or prior staging)

- `oracle/drd2_current.pkl` (33.8 MB) — over 10 MB cap

## Policy

- Max 10 MB per file
- No model weights / large pkl / archives unless explicitly kept
- No `.git` from originals (fresh `git init` here)
