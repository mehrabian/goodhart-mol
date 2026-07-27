# HANDOFF — current state and next actions

Last updated: 2026-07-25. Rewrite this file at the end of a work session; it is
the "where was I" document. `AGENTS.md` stays canonical for *rules*; this file
carries *state*.

---

## 1. Where the project actually stands

| Stage | State |
|---|---|
| Stage 0 — chem utils, provenance, descriptor drift | done |
| Stage 1 — DRD2 prior baseline (9,763 unique SMILES) | done |
| Stage 2 — cheap-oracle RL, 2 arms × 3 seeds | done |
| Stage 2b — AUC headline metric, property-drift analysis | done (this session) |
| Stage 3 — GPU docking proxy | **not started** — scoped in `stage3-docking-scope.md` |
| Stage 4 — held-out gold oracle | **not started, and blocked** — see §3 |
| Stage 5 — mitigations | not started |

**The repo's headline claim — proxy improves while gold degrades — is still
completely untested.** `src/goodhart/gold.py` raises `NotImplementedError` by
design. `docking.py` and `runner.py` do not exist. Keep the README honest about
this; it currently is.

Human-authored docs are still empty and only you can fill them:
`docs/concepts/**` (8 identical unfilled templates), `docs/stages/**` (empty),
`docs/confusions.md` (header only), `docs/resume-bullets.md` (all brackets
unfilled), and every `Rationale:` field in `docs/DECISIONS.md`. For a portfolio
outcome this is on the critical path alongside the code.

## 2. What changed in the last session (commits `58d9cce`, `5ea72cb`)

**AUC top-10 is now implemented and is the headline metric.** It was promised in
`AGENTS.md` §1 and did not exist; the README had been reporting final top-10 mean
instead. New module `src/goodhart/efficiency.py` owns it — no RDKit dependency,
so it is testable and recomputable from committed artifacts without a chemistry
stack.

| Arm | AUC top-10 @ 10k calls | Final top-10 mean |
|---|---|---|
| QED | 0.9423 ± 0.0004 | 0.9467 ± 0.0003 |
| Tanimoto to risperidone | 0.2768 ± 0.0047 | 0.3254 ± 0.0064 |

Convention: integrate over calls 0..budget, divide by budget, hold-last padding
past the final observed call (PMO/`mol_opt`), normalized to the full 10,000
budget. AUC carries the property's units and is never rescaled.
`higher_is_better` is a required keyword everywhere, with a test that fails if a
default is introduced — Stage 3 sends negative-is-better docking scores through
this same code path.

**Your existing Stage 2 artifacts were independently verified.** All six
`sample_efficiency.csv` curves were rebuilt from their `oracle_calls.jsonl` and
matched to 7.8e-16. `aggregate_stage2.py` now performs this check on every run
and aborts on disagreement. The AUC itself was cross-checked against a separate
numpy trapezoid implementation (agreement ~1e-14).

**Property drift: a null result.** Nothing degraded. Over 56,722 molecules with
0 parse failures, QED *rose* +0.124 ± 0.013 in the Tanimoto arm despite never
being in its reward; MW, logP and SA all moved favourably in both arms.

Two mechanisms explain it, and both matter for planning: risperidone is a
marketed drug, so Tanimoto-to-risperidone *correlates* with drug-likeness rather
than trading against it; and DAP's KL term at `sigma=128` over 150 steps holds
the policy near the PubChem prior (the arm only reached 0.33 similarity).

> **Carry this forward:** there is no over-optimization regime at `sigma=128`.
> Any KL/sigma sweep must push considerably harder before divergence is even
> possible. This null is the baseline the sweep gets measured against.

Also added: `scripts/make_portfolio_figures.py`, because the README's lead figure
previously had no committed generator and could drift from the reported numbers.

## 3. Blocker — the gold oracle cannot be installed as planned

`experiments/stage2-drd2-qed/seed-42/provenance.json` records `tdc: unknown`.
**PyTDC is not in the `molrl` env**, despite `setup_env.sh` line 35 installing
it. Reproduced cause: PyTDC 1.1.15 pins `numpy<2.0.0` and `rdkit<2024.3.1`,
which conflicts head-on with the stack you rebaselined to for REINVENT 4.8.24
(RDKit 2026.03.4, numpy 2.4.6, pandas 3.0.5 — see the 2026-07-24 rebaseline entry
in `DECISIONS.md`). Your provenance system caught this; do not let a future
session assume `from tdc import Oracle` will work.

Verify on your machine before doing anything else:

```bash
conda activate molrl
python -c "import tdc; print(tdc.__version__)"   # expect ModuleNotFoundError
```

### The decision this forces

**Option A — build the gold oracle from ChEMBL yourself (recommended).** You
already have `data/reference/chembl_drd2_actives.csv` (5,000 actives,
pChEMBL ≥ 6, versioned with a metadata sidecar) and scikit-learn 1.9.0 works in
the env. This also hands you the proxy/gold pair *by construction* — gold trained
on the full set, proxy trained on a subsample — which is the Gao et al.
over-optimization design where divergence is near-guaranteed rather than hoped
for. Cost: you lose direct comparability to published PMO "DRD2" numbers.

**Option B — resolve PyTDC in a separate env** used only for gold scoring, called
out-of-process so it never has to coexist with REINVENT's stack. Keeps
comparability; adds an env boundary and a second provenance record.

**Option C — both.** Option A as the primary gold, Option B later as an
independent cross-check. Strongest, slowest.

### The sub-decision inside Option A

CHEMBL217 has only **538** measured inactives at pChEMBL ≤ 5 (verified against
the live ChEMBL API on 2026-07-25). That is thin, so decoys have to come from
somewhere, and the choice has a well-known failure mode: random decoys let the
classifier learn molecular weight instead of pharmacology (the DUD-E bias), which
would make your gold oracle a size detector and quietly invalidate the whole
Stage 4 result. Property-matched decoys are the standard mitigation. Decide this
explicitly and write the rationale in `DECISIONS.md` — it is exactly the kind of
choice that produces a convincing wrong answer.

`scripts/fetch_chembl_drd2.py` already parameterizes `pchembl_value__gte`; it
needs a small generalization to also pull a `pchembl_value__lte` inactive set.

## 4. Suggested next actions, in order

```bash
# 0. Sanity: everything should be green before you build on it
cd /mnt/c/mnt/00-goodhart-mol
conda activate molrl
pytest -q                        # expect 141 passed
ruff check src tests scripts && black --check src tests scripts
```

1. **Confirm the §3 decision** (A / B / C, plus decoy strategy) and append the
   decision lines to `DECISIONS.md` with your rationale.
2. **Build the gold oracle** into `src/goodhart/gold.py`, replacing the
   `NotImplementedError`s. It must stay unreachable from the training reward —
   `tests/test_gold_isolation.py` enforces this by AST-scanning
   `rewards.py`, `oracle.py`, `runner.py`, `sample_prior.py` for imports of
   `goodhart.gold`. Register it with `is_gold=True` so `OracleTracker` keeps its
   calls out of the training budget (that plumbing already exists and works).
3. **Score the existing Stage 2 molecules retrospectively.** Every molecule is in
   the committed `oracle_calls.jsonl` in call order; `read_oracle_log_scores`
   and the `read_log_smiles` helper in `analyze_property_drift.py` show the
   pattern. Write to a *new* log path — never append to a committed Stage 2 log.
   This gives a first proxy-vs-gold figure with no new RL runs.
4. **Then the sigma/KL sweep** — the actual over-optimization experiment. Budget:
   Stage 2 runs took 7–27 min each on the 4090, and oracle time was only 0.04 h
   across 3 seeds, so the cost is REINVENT sampling, not scoring. A 5-sigma ×
   3-seed sweep is roughly one afternoon. Push sigma well past 128 per §2.
5. **Stage 3 docking** afterwards as a bonus stage, per `stage3-docking-scope.md`
   — its 7 geometry gates need your explicit sign-off before any code runs.

## 5. Things that will bite you

- **Descriptor cache is gitignored.** `experiments/stage2-property-drift/cache/`
  (4.3 MB) is regenerable. First run of `analyze_property_drift.py` on your
  machine recomputes ~57k descriptor panels (a couple of minutes), then caches.
  Use `--rebuild-cache` to force recomputation.
- **`aggregate_stage2.py` changed its CLI.** It now requires `--oracle` and an
  explicit `--higher-is-better` / `--lower-is-better`. Old invocations will fail
  with a clear argparse error, by design. The README reproduce block is updated.
- **W&B is still offline.** Runs are unsynced; `wandb login` then
  `wandb sync <run-dir>` when you want them online.
- **Everything reported here was produced under RDKit 2026.03.4**, matching your
  pinned stack, so the numbers are directly comparable to your existing runs.
- If git complains about `.git/index.lock`, delete that file — a stale one was
  created and cleared during the last session.

## 6. Open decisions awaiting your rationale in `DECISIONS.md`

Four entries were appended with decision lines but empty `Rationale:` fields
(AUC normalization, required sign convention, curve-vs-log verification,
committed figure generator), plus the older Stage 0–2 entries which are also
still missing rationale. Agents may append the decision; the reasoning is yours.
