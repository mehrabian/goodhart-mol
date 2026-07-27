# AGENTS.md — Goodhart's Molecules (`goodhart-mol`)

Canonical context for all AI coding agents on this repo. Read this before proposing changes.

---

## 1. What this project is

An RL agent generates molecules against a protein target. The reward is a cheap proxy (GPU molecular docking plus drug-likeness terms). A separate **gold oracle** — an independent bioactivity model that is never part of the training reward — measures whether the molecules are actually good.

**The claim this repo exists to support:** optimizing the proxy reward improves proxy score while *degrading* gold-oracle performance past a certain point, and specific mitigations measurably reduce that gap at matched oracle budget.

This is reward over-optimization (Goodhart's Law) in a chemistry setting. The RL machinery is the same KL-regularized policy gradient used in RLHF, with a docking score in place of a human preference model.

**Target:** `DRD2`
**Oracle budget convention:** 10,000 oracle calls per run (PMO benchmark standard). Headline metric: AUC of top-10 mean property value vs. oracle calls.

The headline metric lives in `src/goodhart/efficiency.py` and nowhere else. It is
normalized to the full 10,000-call budget with hold-last padding, computed per
seed over the full curve, then averaged mean ± std across seeds. It carries the
units of the underlying property and is never rescaled to [0, 1]. Do not add a
second AUC implementation, and do not report final-value-only results as the
headline — a run that reaches a good value slowly must score worse than one that
reaches it fast, and only the AUC shows that.

---

## 2. Hard invariants — never violate these

These exist because this domain produces convincing wrong answers. A plausible number is worse than an error.

1. **No fabricated values.** No stubs, mocks, hardcoded returns, default scores, or placeholder numbers anywhere in a scoring, docking, reward, or metric code path. If something isn't implemented, `raise NotImplementedError`.
2. **All oracle calls go through `OracleTracker`.** Never call a scoring function directly. Budget accounting must be exact and persisted.
3. **The gold oracle is structurally unreachable from the training reward.** Enforce with module boundaries and a test, not with a comment.
4. **Never weaken or delete a test to make it pass.** Report the failure and stop.
5. **Never report a result you didn't produce by running committed code.** If you didn't run it, say so in plain words.
6. **Seeds are fixed and recorded** on every stochastic run. Headline results require 3 seeds reported as mean ± std or with a confidence band.
7. **Invalid molecules are recorded, never silently dropped.** Any function filtering molecules returns both the survivors and the failures.
8. **Docking geometry is sacred.** Changes to receptor prep, box center/size, protonation, or scoring configuration require explicit human confirmation — they silently invalidate every downstream result.
9. **Units and sign conventions are stated explicitly** in every docking-related docstring. Vina-family scores are negative-is-better; do not let that flip unnoticed.

---

## 3. Human-authored — do not edit

The following are the human's learning and ownership record. Agents may read them for context but must not write to them:

- `docs/concepts/**` — all concept notes, all passes
- `docs/confusions.md`
- `docs/stages/**` — stage narratives
- The **rationale** text in `docs/DECISIONS.md` (agents may append a decision line; the human writes why)
- `docs/resume-bullets.md`
- The limitations section of any writeup

If asked to write these, decline and explain why: they're the human's own understanding, and having an agent write them defeats the project's purpose.

---

## 4. Repo layout

```
goodhart-mol/
├── AGENTS.md              # this file — canonical context
├── CLAUDE.md              # pointer to this file
├── README.md              # money figure at top, 5-line summary
├── .cursor/rules/         # always-on invariants
├── src/goodhart/
│   ├── chem.py            # SMILES/RDKit utilities, descriptors, fingerprints
│   ├── metrics.py         # validity, uniqueness, novelty, diversity, scaffolds
│   ├── efficiency.py      # top-k curves + AUC headline metric (no RDKit dep)
│   ├── oracle.py          # OracleTracker — ALL scoring flows through here
│   ├── provenance.py      # env/version capture, descriptor drift detection
│   ├── sample_prior.py    # prior sampling wrapper
│   ├── docking.py         # GPU docking wrapper (proxy reward)   [NOT BUILT — Stage 3]
│   ├── gold.py            # held-out gold oracle, eval only      [NOT BUILT — Stage 4]
│   ├── rewards.py         # reward composition, sigma scaling, mitigations
│   ├── runner.py          # config-driven experiment runner      [NOT BUILT]
│   └── plots.py           # figure generation
├── configs/               # one YAML per experiment arm
├── experiments/           # one dir per run: config, seed, log, W&B link, results
├── tests/
├── notebooks/             # human exploration
└── docs/
    ├── concepts/          # spiral curriculum, 3 passes each  [HUMAN ONLY]
    ├── stages/            # milestone narratives              [HUMAN ONLY]
    ├── DECISIONS.md       # append-only decision log
    ├── confusions.md      # open questions                    [HUMAN ONLY]
    └── resume-bullets.md  #                                   [HUMAN ONLY]
```

---

## 5. The OracleTracker contract

Every expensive evaluation goes through this. Requirements:

- Central call counter, incremented once per **unique canonical SMILES** evaluated.
- Cache keyed on canonical SMILES; cache hits do not consume budget.
- Hard budget cap that **raises** when exceeded — never silently continues.
- Persistent JSONL call log: canonical SMILES, score, wall time, success/failure, call index.
- Separate counters per oracle so proxy and gold budgets are reported independently.
- The gold oracle's calls are logged but excluded from the training budget, and the tracker must expose them separately.

Sample-efficiency numbers are meaningless if this is wrong. Treat any discrepancy between the tracker and a hand count as a bug in the tracker until proven otherwise.

---

## 6. Conventions

- Python 3.11, type hints on public functions, `ruff` + `black`.
- Config-driven experiments (YAML in `configs/`). No hardcoded paths or hyperparameters in source.
- W&B logging for every run: reward, prior NLL, validity, oracle count, and the eval metrics.
- Every experiment directory contains the exact config used, the seed, and a one-command rerun script.
- `pytest`; scoring and metric code needs tests with hand-verified expected values.
- Commit messages reference the stage: `stage3: batched docking wrapper`.

---

## 7. Non-goals — out of scope, do not build

Do not propose, scaffold, or "helpfully add" any of these:

- Molecular dynamics or free-energy perturbation (too slow for an RL inner loop)
- A custom docking program or a custom interatomic potential
- More than one protein target
- 3D or graph-based generative models — this project uses SMILES-based generation only
- Retrosynthesis planning as a subproject
- Web UI, dashboard, or deployment infrastructure
- Any wet-lab, synthesis, or assay claim in any output

Scope creep is the main risk to this project. If a task seems to require one of the above, say so and stop rather than building it.

---

## 8. Language discipline in all outputs

Docking scores are **predicted** and **computational**. Never write "binding affinity" for a docking score. Never imply synthesis, testing, or experimental validation. Prefer "in silico," "predicted," "candidate." This applies to code comments, README text, plot labels, and commit messages.

Credit upstream work where used: REINVENT 4 (AstraZeneca, Apache 2.0), MolScore, Therapeutics Data Commons, RDKit.

---

## 9. Required reporting format

When finishing any task that touches the reward path, docking, or metrics, end your response with:

```
RAN:        <commands you actually executed, and their output>
NUMBERS:    <any values produced, with units and sign convention>
NOT VERIFIED: <what you did not check, and what would be needed to check it>
ASSUMPTIONS: <anything you inferred rather than confirmed>
```

An empty `NOT VERIFIED` section is almost always a mistake. Be specific about the limits of what you confirmed.
