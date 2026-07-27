#!/usr/bin/env bash
# Scaffold for goodhart-mol — Goodhart's Molecules
# Run once from the repo root. Idempotent: will not overwrite existing files.
set -euo pipefail

say() { printf '  %s\n' "$1"; }

# --- directories ---------------------------------------------------------
mkdir -p src/goodhart configs experiments tests notebooks
mkdir -p docs/concepts docs/stages
mkdir -p .cursor/rules
say "directories created"

# --- python package ------------------------------------------------------
[ -f src/goodhart/__init__.py ] || cat > src/goodhart/__init__.py <<'EOF'
"""Goodhart's Molecules: reward over-optimization in generative drug design."""
__version__ = "0.1.0"
EOF

# --- CLAUDE.md pointer ---------------------------------------------------
[ -f CLAUDE.md ] || cat > CLAUDE.md <<'EOF'
See AGENTS.md for all project context, conventions, and invariants.
EOF

# --- spiral curriculum concept files ------------------------------------
CONCEPTS=(
  "smiles-and-chemical-space"
  "policy-gradient-and-dap"
  "kl-to-prior"
  "docking-and-scoring-functions"
  "qed-sa-admet"
  "reward-hacking"
  "sample-efficiency-and-oracle-budget"
  "proxy-vs-gold-oracles"
)

for c in "${CONCEPTS[@]}"; do
  f="docs/concepts/${c}.md"
  [ -f "$f" ] && continue
  title=$(echo "$c" | tr '-' ' ')
  cat > "$f" <<EOF
# ${title}

> Spiral curriculum note. Three passes, written at three different times.
> Pass 1 BEFORE using the concept. Pass 2 AFTER using it. Pass 3 AFTER it broke on me.
> Not done until Pass 3 contains something I observed myself, not something I read.
>
> **Written by me. Not agent-authored.**

---

## Pass 1 — Big picture
*Date:*

What is this, in one paragraph, with no jargon?

What is the mental picture I hold for it?

Why should I care — what breaks without it?

---

## Pass 2 — Mechanism
*Date:*

How does it actually work? Equation / algorithm / code path.

What are the knobs, and what does each one do?

Where does this live in my repo?

---

## Pass 3 — Edges and failure
*Date:*

When does it break?

**What did I observe breaking, in my own runs?**
(experiment dir / figure / number:)

How does this connect to the other concepts here?

How would I explain this in an interview, in 60 seconds?
EOF
done
say "${#CONCEPTS[@]} concept templates created"

# --- decisions log -------------------------------------------------------
[ -f docs/DECISIONS.md ] || cat > docs/DECISIONS.md <<'EOF'
# Decisions

Append-only. Newest at the bottom. Never edit or delete a past entry —
if a decision is reversed, add a new entry that says so and why.

Rationale is human-authored. An agent may append the decision line;
I write the reasoning.

Format:

## YYYY-MM-DD — <decision>
**Decision:**
**Rationale:**
**Alternatives rejected:**
**Reversible?**

---

## <!-- first entry goes here -->
EOF

# --- confusions log ------------------------------------------------------
[ -f docs/confusions.md ] || cat > docs/confusions.md <<'EOF'
# Confusions

Confusion is data. Capture it precisely instead of pushing past it.
A vaguely-stated confusion never resolves; a precisely-stated one often
resolves itself weeks later.

**Human-authored only.**

Format:

### <short handle>
- *Raised:* YYYY-MM-DD
- *The confusion, stated as precisely as I can:*
- *What kind is it?* (missing prerequisite / conflicting sources / bad mental model / genuinely open question / notation)
- *What would resolve it?*
- *Status:* open | resolved YYYY-MM-DD
- *Resolution:*

---
EOF

# --- resume bullets ------------------------------------------------------
[ -f docs/resume-bullets.md ] || cat > docs/resume-bullets.md <<'EOF'
# Resume bullets — living draft

Rule: a bracket gets filled only when I can name the script that produced the
number, the seed count, and the oracle budget. Otherwise it stays empty.

Language discipline: predicted / in silico / computational. Never "binding
affinity" for a docking score. Never imply synthesis or assay.

---

## Drug-discovery framing

- [ ] Built an end-to-end reinforcement learning pipeline for structure-based de novo
      molecular design, coupling a ChEMBL-pretrained chemical language model to a
      GPU-accelerated docking oracle against `[TARGET]`, generating `[N]` candidate
      molecules under a controlled 10,000-oracle-call budget.
      - evidence:
- [ ] Demonstrated and quantified reward hacking: proxy docking score improved `[X]%`
      while held-out bioactivity performance degraded `[Y]%`.
      - evidence:
- [ ] Evaluated `[5]` mitigation strategies across 3 seeds, improving held-out oracle
      performance `[Z]%` at matched budget and raising mean QED from `[A]` to `[B]`.
      - evidence:
- [ ] Implemented evaluation for generative chemistry — validity/uniqueness/novelty,
      scaffold diversity, synthetic accessibility, sample efficiency (AUC top-10 vs.
      oracle calls) — following MolScore/PMO conventions.
      - evidence:

## RL / post-training framing (same work, retargeted)

- [ ] Implemented KL-regularized policy-gradient RL over a pretrained autoregressive
      generative model; characterized the reward-vs-KL trade-off across a `[N]`-point
      regularization sweep.
      - evidence:
- [ ] Reproduced reward-model over-optimization in a non-language domain and
      benchmarked mitigations including uncertainty-aware reward gating.
      - evidence:
- [ ] Authored spiral-curriculum technical documentation (`[N]` concept modules,
      three-pass depth) and `[3]` public writeups.
      - evidence:
EOF

# --- experiment template -------------------------------------------------
mkdir -p experiments/_template
[ -f experiments/_template/README.md ] || cat > experiments/_template/README.md <<'EOF'
# <experiment name>

- **Date:**
- **Stage:**
- **Config:** `configs/<file>.yaml` (copy committed here)
- **Seeds:**
- **Oracle budget:** proxy `[N]` / gold `[N]`
- **W&B:**
- **Rerun:** `bash rerun.sh`

## Result

<figure or table>

## What I take from this

<my own words — one paragraph minimum, written before this gets committed>
EOF

# --- gitignore -----------------------------------------------------------
[ -f .gitignore ] || cat > .gitignore <<'EOF'
__pycache__/
*.py[cod]
.venv/
.ipynb_checkpoints/
wandb/
*.pdbqt
*.sdf
*.log
data/raw/
data/interim/
experiments/**/checkpoints/
.DS_Store
EOF

# --- README --------------------------------------------------------------
[ -f README.md ] || cat > README.md <<'EOF'
# Goodhart's Molecules

*Measuring and mitigating reward over-optimization in structure-based generative drug design.*

<!-- MONEY FIGURE GOES HERE: proxy reward rising while held-out gold oracle peaks and declines -->

An RL agent designs molecules against `[TARGET]` using a GPU docking score as its
reward. This repo measures how far the agent games that score — proxy reward
improves while an independent held-out oracle degrades — and benchmarks which
mitigations actually close the gap at a matched oracle budget.

Same phenomenon as reward-model over-optimization in RLHF, in a domain where you
can see the failure by looking at the molecule.

## Status
Stage 0 — scaffolding.

## Results
_pending_

## Reproducing
_pending_

## Built on
[REINVENT 4](https://github.com/MolecularAI/REINVENT4) (AstraZeneca, Apache 2.0),
MolScore, Therapeutics Data Commons, RDKit.

**My contribution:** experimental design, the proxy-vs-gold over-optimization
measurement, the mitigation comparison, and the evaluation harness.

## Scope
All results are computational. Docking scores are predicted quantities, not
measured binding affinities. No synthesis or assay work is claimed.
EOF

say "docs, README, gitignore, experiment template created"
echo
echo "Done. Next:"
echo "  1. Put AGENTS.md at the repo root"
echo "  2. Put project-invariants.mdc in .cursor/rules/"
echo "  3. Fill in [TARGET] in README.md and AGENTS.md"
echo "  4. git add -A && git commit -m 'Scaffold: Goodhart's Molecules'"
