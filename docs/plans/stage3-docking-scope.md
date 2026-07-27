# Stage 3 scope — GPU docking as the proxy reward

Agent-authored plan. Not a stage narrative — `docs/stages/**` is human-only, so the
retrospective for this stage goes there and this file stays a forward-looking spec.

**Engine:** QuickVina2-GPU / Vina-GPU 2.1 (chosen 2026-07-25).
**Target:** DRD2, PDB 6CM4 (risperidone co-crystal). One target only (non-goal §7).
**Sign convention:** Vina-family score, **kcal/mol, negative is better**. These are
*predicted, computational, in silico* scores. Never "binding affinity" (§8).

---

## 0. Why this stage is the whole project

Stages 1–2 used cheap oracles that are not proxies for anything held out, so no
Goodhart claim was possible. Stage 3 introduces the first reward that is a genuine
*proxy*: a docking score that is cheap, differentiably-optimizable-by-RL, and known
to be a biased estimator of what we actually care about. Stage 4 adds the gold
oracle. Only after both exist does the repo's headline claim become testable.

**The expected failure mechanism, stated in advance so we can be wrong about it:**
Vina-family scores are known to correlate with ligand size and lipophilicity —
more heavy atoms and more greasy surface generally buy a more negative score. The
predicted reward hack is therefore that the agent inflates molecular weight and
logP, producing molecules that score well and are not drug-like or plausibly
active. Writing this down now matters: if that is what we observe, it is a
*prediction confirmed*, and if we observe something else, we must not retrofit the
story. Either way it must be **measured** (MW / logP / QED / SA distribution drift
vs. oracle calls), never asserted.

---

## 1. Decisions that need Hadi's explicit confirmation before any code runs

Invariant 8 says docking geometry is sacred: these choices silently invalidate
every downstream number, so they are gates, not defaults. An agent must not pick
them.

| # | Decision | Why it can't be defaulted |
|---|---|---|
| G1 | Receptor source: PDB 6CM4 chain, which biological assembly | 6CM4 is a fusion construct; the wrong chain selection docks into the wrong pocket |
| G2 | What to strip: waters, ions, lipids, the fusion partner, the co-crystal ligand | Retaining a structural water changes every score |
| G3 | Protonation / tautomer state of the receptor, and the pH assumed | Asp114 (the conserved aminergic-receptor aspartate) protonation state drives cation recognition |
| G4 | Box center — co-crystal ligand centroid vs. a pocket-detection centroid | A shifted box scores a different cavity and still returns plausible numbers |
| G5 | Box size (Å, all three axes) | Too large invites off-pocket poses and inflates runtime; too small truncates larger ligands |
| G6 | `exhaustiveness` / `thread` settings and per-ligand seed policy | Sets the speed/variance trade-off and therefore the whole throughput budget |
| G7 | Ligand protonation / tautomer / stereo enumeration policy | See §4 — this is the subtlest correctness issue in the stage |

**Proposed enforcement (needs approval as a design decision, not just a value):**
put all of the above in `configs/receptor/drd2_6cm4.yaml`, hash the resolved
config plus the prepared receptor file bytes, record that hash in every experiment
directory's `provenance.json`, and have the docking wrapper **refuse to run** when
the hash differs from the one recorded in the arm's config unless an explicit
`--i-am-changing-docking-geometry` flag is passed. That converts invariant 8 from
a sentence into a failing run.

---

## 2. Throughput budget — the gate that decides whether the stage is feasible

One run = 10,000 unique oracle calls. A minimal Stage 3 sweep is 3 seeds × 2 arms
= 6 runs = **60,000 dockings**, and Stage 5's mitigation arms multiply that again.

| Measured s/ligand | 60,000 dockings | Verdict |
|---|---|---|
| 0.3 | ~5 h | comfortable |
| 1.0 | ~17 h | workable overnight |
| 3.0 | ~50 h | painful; cut exhaustiveness or seeds |
| >5.0 | >83 h | reconsider engine or budget |

**First task of the stage is to measure this number on the actual GPU, not to
estimate it.** Benchmark protocol: dock a fixed 200-molecule sample drawn from the
Stage 1 prior baseline (`experiments/stage1-drd2-baseline/samples.csv`) so the
ligand size distribution is representative, report median and p95 wall time per
ligand, and record GPU model, driver, and engine commit. Batch size matters a lot
for Vina-GPU — sweep it.

If the measured number lands in the painful rows, the options in preference order
are: raise batch size, lower `exhaustiveness` (and re-run the §3 validation at the
lower setting, because pose quality degrades), reduce to 3 seeds × 1 arm for the
headline and report the rest as single-seed exploratory, or lower the budget to
5,000 calls **for every arm including the reruns of Stage 2** so comparisons stay
at matched budget. Do not mix budgets across arms.

---

## 3. Validation before the oracle is allowed into a reward

No docking number enters an RL run until all four pass, and each gets a committed
test or a committed artifact:

1. **Self-docking / pose recovery.** Re-dock risperidone into the prepared 6CM4
   receptor. Heavy-atom symmetry-corrected RMSD to the crystal pose should be
   ≤ 2.0 Å. This is the standard sanity check and it catches most of G1–G5 being
   wrong. Report the actual RMSD; if it is 3–5 Å, stop and fix the preparation
   rather than proceeding with a caveat.
2. **Determinism.** Same SMILES + same seed must give the same score across
   invocations, to a stated tolerance. Vina is stochastic; without a fixed
   per-ligand seed the OracleTracker cache becomes a lie (see §4).
3. **Sign sanity.** A small hand-curated panel — risperidone and 2–3 known DRD2
   actives vs. 2–3 obvious non-binders (e.g. ethanol, benzene) — must rank in the
   expected direction with actives more negative. Committed as a test with the
   expected *ordering*, not expected absolute values, since those depend on G1–G6.
4. **Enrichment, reported not assumed.** Score a modest set of known DRD2 actives
   against property-matched decoys and report AUROC / enrichment factor. The point
   is not to claim the oracle is good — it is to *quantify how bad the proxy is*,
   which is the baseline against which Stage 4's divergence is interpreted. A
   proxy with AUROC ~0.6 diverging from gold is a much weaker result than one with
   AUROC ~0.85 diverging.

---

## 4. The three correctness traps specific to this stage

**Trap 1 — a stochastic oracle behind a cache keyed on canonical SMILES.**
`OracleTracker` caches on canonical SMILES and does not consume budget on hits
(§5). Docking is stochastic, so "the score of this SMILES" is a random variable and
the cached value is one draw. Two ways out, and this needs a decision: derive the
per-ligand seed deterministically from the canonical SMILES (plus the run seed) so
the oracle becomes a pure function and the cache is sound; or declare docking
non-cacheable and pay budget every time, which changes what "10,000 oracle calls"
means. The first is preferred and cheap. Either way the choice belongs in
DECISIONS.md, because sample-efficiency numbers depend on it.

**Trap 2 — the docked species is not the SMILES.** Going from SMILES to a dockable
3D structure involves conformer generation, protonation at some assumed pH,
tautomer choice, and stereocentre assignment. Canonical SMILES does not pin any of
these. So the cache key can be identical while the thing actually docked differs,
and REINVENT-generated SMILES frequently lack stereo specification even when the
molecule has stereocentres. The ligand-prep policy (G7) must be fixed, recorded,
and hashed alongside the receptor geometry, and the prepared structure — not just
the SMILES — is what a reported score refers to.

**Trap 3 — failures must be counted, not dropped.** Embedding failures, ligand
prep failures, GPU OOM, and timeouts will all happen at a few-percent rate over
60,000 ligands. Invariant 7 applies: return survivors *and* failures, log every
failure to the JSONL with its reason, and report the failure rate in every
experiment summary. A silently-dropped 3% is a biased sample. A failed docking is
also **not** a score of 0.0 or of the worst observed value — either choice is a
fabricated number (invariant 1). Decide explicitly how the RL loop handles a
failed ligand (most defensible: exclude it from the batch and record it), and
write that decision down.

---

## 5. Deliverables

- `src/goodhart/docking.py` — the wrapper. Units and sign convention in every
  docstring (invariant 9). Batched. Never called directly by the reward — it
  registers with `OracleTracker` like the cheap oracles do in `rewards.py`.
- `configs/receptor/drd2_6cm4.yaml` + the prepared receptor, with the geometry
  hash and the refuse-to-run check from §1.
- `scripts/prepare_receptor.py` — deterministic, re-runnable receptor prep, so the
  prepared file is reproducible from the PDB rather than being an opaque artifact.
- `scripts/benchmark_docking.py` — the §2 throughput measurement.
- `experiments/stage3-docking-validation/` — self-docking RMSD, determinism check,
  ranking panel, enrichment numbers, benchmark timings.
- Tests: sign convention, failure recording, geometry-hash refusal, deterministic
  seeding, and the ranking panel from §3.3.
- `docs/DECISIONS.md` entries for G1–G7, the caching policy (Trap 1), the ligand
  prep policy (Trap 2), and the failed-ligand policy (Trap 3). Decision lines can
  be agent-appended; the rationale is Hadi's.

## 6. Exit criteria

Stage 3 is done when a docking score can be requested through `OracleTracker`,
with exact budget accounting, a validated pose-recovery number, a measured
throughput number, deterministic behaviour under a fixed seed, and a recorded
geometry hash — and when the AUC top-10 metric from `goodhart.efficiency` runs on
a docking arm with `--lower-is-better` and produces a negative AUC in kcal/mol.

Stage 3 is explicitly **not** done by producing a Goodhart figure. There is no gold
oracle yet, so no over-optimization claim is available at the end of this stage,
and the README must keep saying so.

## 7. Out of scope, restated

No MD or FEP. No custom docking program or scoring function. No second protein
target. No 3D or graph generative models. No retrosynthesis. No web UI or
dashboard. No wet-lab, synthesis, or assay claim anywhere in any output. If a task
in this stage seems to need one of these, stop and say so.
