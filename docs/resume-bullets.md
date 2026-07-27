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
