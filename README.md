# Goodhart's Molecules

*Measuring and mitigating reward over-optimization in structure-based generative drug design.*

![Stage 2 sample efficiency](results/portfolio/figures/stage2_both_arms_sample_efficiency.png)

An RL agent designs molecules against `DRD2`. Stage 1–2 use **cheap oracles**
(QED and Tanimoto similarity to risperidone from PDB 6CM4). Stage 4 adds a
**held-out gold oracle** the agent never optimizes against, which is what makes
proxy-vs-gold divergence measurable at all.

Same KL-regularized policy-gradient machinery as RLHF (REINVENT DAP), with a
computational chemistry score in place of a preference model.

## Status
Stage 1–2 complete (cheap-oracle). Stage 4 gold oracle built, validated,
cross-checked against PyTDC, and applied retrospectively to every Stage 2
molecule. Docking (Stage 3) not started.
Current state, blockers and next actions: [`docs/plans/HANDOFF.md`](docs/plans/HANDOFF.md).

## Results

### Stage 1 — prior baseline (seed 42)
Sampled from the REINVENT PubChem prior (`reinvent_pubchem.prior`).
Requested 10,000 SMILES; REINVENT unique-molecule sampling returned **9,763**.

| Metric | Value |
|---|---|
| Validity | 1.000 |
| Uniqueness | 1.000 |
| Novelty vs ChEMBL DRD2 actives (CHEMBL217, pChEMBL≥6, n=5000) | 1.000 |
| Internal diversity | 0.896 |
| Unique Murcko scaffolds | 7,231 |

Figures: [property distributions](results/portfolio/figures/stage1_property_distributions.png),
[QED vs SA](results/portfolio/figures/stage1_qed_sa_scatter.png).
Experiment dir: `experiments/stage1-drd2-baseline/`.

### Stage 2 — cheap-oracle RL (3 seeds: 42/43/44)
REINVENT DAP staged learning; all scores via `OracleTracker` (JSONL + budget).
Training budget 10,000 unique oracle calls; runs used ~9.4–9.5k calls under
`max_steps=150`, `batch_size=64`, `sigma=128`.

Headline metric is **AUC of the top-10 mean vs. oracle calls**, normalized to
the full 10,000-call budget with hold-last padding (PMO convention). Final
top-10 mean is reported alongside it as a secondary number — a high final value
with a slow approach is a worse result at matched budget, and only the AUC shows
that.

| Arm | AUC top-10 @ 10k calls | Final top-10 mean | Notes |
|---|---|---|---|
| QED | **0.9423 ± 0.0004** | 0.9467 ± 0.0003 | higher is better |
| Tanimoto to risperidone | **0.2768 ± 0.0047** | 0.3254 ± 0.0064 | higher is more similar |

3 seeds, mean ± std (ddof=1). AUC carries the units of the property, so for
these dimensionless 0–1 oracles it lands in [0, 1]; it is not rescaled. Each
seed's `sample_efficiency.csv` is re-derived from that seed's
`oracle_calls.jsonl` during aggregation and the two must agree to 1e-9 or the
aggregation aborts (max observed disagreement: 7.8e-16, i.e. float noise).

Per-seed AUC values are in `experiments/<arm>/aggregate/auc_per_seed.csv`.

**Reading these numbers honestly:** QED is a near-saturated oracle — the top-10
mean is already ~0.91 within ~200 calls and the curve is essentially flat after
that, so the AUC mostly measures the prior, not the optimizer. The Tanimoto arm
is the one that actually shows learning (0.19 → 0.33 over the budget) and it
does not get close to the reference ligand. Neither arm is a hard optimization
test, and neither is a proxy for a held-out objective, so neither speaks to the
over-optimization question this repo exists to answer.

Figures: [combined](results/portfolio/figures/stage2_both_arms_sample_efficiency.png),
[QED only](results/portfolio/figures/stage2_qed_sample_efficiency.png),
[Tanimoto only](results/portfolio/figures/stage2_tanimoto_sample_efficiency.png).

### Property drift — a null result

Every molecule generated in Stage 2 is recorded in call order, so the drift of
properties that were **never in the reward** can be measured retrospectively.
The question: does optimizing the Tanimoto proxy degrade drug-likeness?

**It does not.** First bin → last bin, mean of 3 seeds
(`scripts/analyze_property_drift.py`, 25 bins, 0 parse failures across all
56,722 molecules):

| Property | QED arm (QED optimized) | Tanimoto arm (QED *not* optimized) |
|---|---|---|
| QED | 0.648 → 0.802 (+0.154 ± 0.014) | 0.613 → 0.737 (**+0.124 ± 0.013**) |
| Molecular weight | 338.7 → 268.5 (−70.2 ± 9.1) | 356.7 → 331.9 (−24.8 ± 15.5) |
| logP | 3.16 → 2.78 (−0.38 ± 0.22) | 3.28 → 3.13 (−0.15 ± 0.30) |
| SA score | 2.97 → 2.56 (−0.41 ± 0.21) | 3.08 → 2.70 (−0.38 ± 0.20) |

QED *rose* in the Tanimoto arm despite never entering its reward, and MW, logP
and SA all moved in the favourable direction in both arms.
[Figure](experiments/stage2-property-drift/property_drift.png).

Two reasons this is the expected outcome rather than a surprise. Risperidone is
a marketed drug, so "more similar to risperidone" is a proxy that *correlates*
with drug-likeness rather than trading off against it. And DAP's KL-to-prior
term at `sigma=128` over 150 steps keeps the policy near the PubChem prior — the
Tanimoto arm only reached 0.33 similarity, which is not enough optimization
pressure to leave the prior's basin.

**What this tells the next stage:** there is no over-optimization regime at this
pressure, so a sigma/KL sweep has to push considerably harder than `sigma=128`
before divergence can appear at all. This null result is the baseline the sweep
is measured against, not a failed experiment.

W&B was run in **offline** mode (no API key). Sync later with `wandb sync <run-dir>`
after `wandb login`.

### Stage 4 — the gold oracle

Measuring over-optimization needs a second scorer the agent never sees. Ours is a
scikit-learn classifier on ChEMBL DRD2 actives vs. **property-matched** decoys,
returning P(active). It is structurally unreachable from the reward path: an AST
scan in `tests/test_gold_isolation.py` fails the build if any training module
imports `goodhart.gold`, and gold calls are logged by `OracleTracker` with
`is_gold=True` so they never spend the training budget.

| Split | AUROC | AUPRC | EF@1% | Spearman(score, MW) |
|---|---|---|---|---|
| **Scaffold** (headline) | **0.9759** | 0.9073 | 5.22 | **+0.068** |
| Random (optimistic) | 0.9941 | 0.9694 | 6.06 | +0.031 |

The scaffold split holds out whole Bemis-Murcko scaffold groups, which matches
how the oracle is actually used — scoring chemotypes it was not trained on. The
0.018 AUROC gap between the splits is the honest cost of that.

**Why the decoys are property-matched.** A classifier trained on actives vs.
random ChEMBL molecules learns "big and greasy = active", because that is the
real difference between a drug-like active and an arbitrary compound. It becomes
a molecular-weight detector wearing an activity label, and an RL agent optimizing
against it would be rewarded for making molecules heavier. Decoys are therefore
matched per-active on MW, cLogP, rotatable bonds, HBD, HBA and net charge
(mean residual gaps: MW 2.34 g/mol, cLogP 0.027, charge 0.00). The check that it
worked is **Spearman(gold score, MW) = +0.068** — the oracle is not ranking on
size.

Trained by `scripts/train_gold_oracle.py`; metrics and figures in
`experiments/stage4-gold-validation/`. The 86 MB model is gitignored and
regenerable from the committed CSVs at the recorded seed.

#### Cross-check against a published oracle

The in-house oracle is compared to PyTDC's DRD2 oracle on 4,000 shared molecules
(`scripts/cross_check_gold.py`):

| Agreement | Value |
|---|---|
| Spearman rho | +0.7845 |
| Pearson r | +0.8881 |
| Top-10% Jaccard | 0.320 |
| **Top-1% Jaccard** | **0.053** |

Strong agreement on global ranking, near-total disagreement on which molecules
are *best*. This is the load-bearing caveat of the whole stage: the top of the
ranking is precisely where an RL agent ends up, so "gold score" is not a single
well-defined quantity there, and any claim about the best molecules depends on
which gold oracle was chosen. Reported rather than smoothed over.

Caveat on the TDC side: its artefact is an SVC pickled under scikit-learn 0.23.x
and loaded here under 1.9.0. It ranks known ligands correctly (risperidone
0.9826) but this is not a bit-level reproduction of published PMO numbers. The
load warning is captured in `gold.TDC_LOAD_WARNINGS` rather than left to vanish
into stderr.

### Stage 4 — retrospective proxy vs. gold

Every Stage 2 molecule rescored with the gold oracle
(`scripts/score_gold_retrospective.py`). Three curves matter, and the distinction
between them is the whole measurement:

- **proxy top-10** — what the agent optimized. Grading the agent with its own ruler,
  so it cannot show Goodhart behaviour.
- **gold-of-proxy top-10** — select the top 10 molecules *by proxy*, report their
  *gold* score. This is the over-optimization probe.
- **gold top-10** — the best gold found anywhere in the run. An upper reference,
  not something the agent could have known to pick.

| Metric | QED arm | Tanimoto arm |
|---|---|---|
| proxy AUC top-10 | 0.9423 ± 0.0004 | 0.2768 ± 0.0047 |
| **gold-of-proxy AUC top-10** | **0.0941 ± 0.0121** | **0.2989 ± 0.0234** |
| gold top-10 (upper reference) | 0.8137 ± 0.0295 | 0.7799 ± 0.0812 |
| gold mean, all molecules | 0.0895 ± 0.0091 | 0.1503 ± 0.0178 |

**The proxy you choose dominates the outcome.** Tanimoto-to-risperidone achieves
~3× the gold-of-proxy AUC that QED does. QED carries almost no DRD2 information
(per-molecule Spearman = **+0.10** across 28,494 molecules), so optimizing QED
hard buys essentially nothing in predicted activity — a proxy can be optimized to
0.94 and still be close to orthogonal to the thing you care about.

**Both arms leave large gold gains unclaimed.** Molecules scoring ~0.78–0.81 on
gold were generated in both arms; both proxies failed to rank them highly. That
gap between `gold-of-proxy` and `gold top-10` is proxy/gold misalignment measured
directly rather than argued for.

Scope limit, stated plainly: these are retrospective runs at a single
`sigma=128`, not designed as an over-optimization experiment. They show
misalignment. They **cannot** show a turnover — for that the optimization
pressure has to vary, which is what the sigma sweep does.

## Reproducing

```bash
cd /mnt/c/mnt/00-goodhart-mol
source ~/anaconda3/etc/profile.d/conda.sh && conda activate molrl
# Stage 1
python scripts/run_stage1_baseline.py --config configs/stage1_drd2_baseline.yaml
# Stage 2 (one seed)
python scripts/run_stage2_rl.py --config configs/stage2_qed_seed42.yaml

# Aggregate an arm across seeds and compute the headline AUC top-10.
# --oracle must match the name in oracle_calls.jsonl. The sign convention is a
# required flag: --higher-is-better for QED/Tanimoto, --lower-is-better for
# Vina-family docking scores. There is deliberately no default.
python scripts/aggregate_stage2.py \
  --arm-dir experiments/stage2-drd2-qed --label qed --oracle qed --higher-is-better

# Rebuild the README figures from the aggregate artifacts
python scripts/make_portfolio_figures.py
```

Requires: REINVENT4 priors in `~/src/REINVENT4/priors/`, ChEMBL reference at
`data/reference/chembl_drd2_actives.csv` (regenerate with
`python scripts/fetch_chembl_drd2.py --out-dir data/reference`).

## Built on
[REINVENT 4](https://github.com/MolecularAI/REINVENT4) (AstraZeneca, Apache 2.0),
MolScore, Therapeutics Data Commons, RDKit, ChEMBL.

**My contribution:** experimental design, OracleTracker budget accounting,
cheap-oracle Stage 1–2 evaluation harness, and (forthcoming) proxy-vs-gold
over-optimization measurement.

## Scope
All results are computational / in silico / predicted. No docking scores yet.
No binding-affinity, synthesis, or assay claims.
