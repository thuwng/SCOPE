# SCOPE: Systematic Cross-layer Operating-Point Evaluation

A diagnostic protocol for locating **which layer of a system bounds its performance**
on antibody-specific B-cell epitope prediction, applied to the AsEP benchmark.

Every published method on AsEP drops sharply from the `epitope_ratio` split to
`epitope_group`, the split that requires generalising to epitope groups never seen
in training. Two years of work has proposed new architectures to lift that second
number. SCOPE asks the question that comes first: **what is the number bounded by?**

The answer, for the feature family examined here: not the objective, not the fusion
mechanism, not the training schedule, not class weighting. Across twelve
configurations spanning all four of those layers, test AUROC on `epitope_group`
stays within **0.676–0.709**. The bottleneck is representational.

> This repository is a fork of the LFRA codebase (see [Attribution](#attribution)).
> SCOPE is the contribution added on top of it.

---

## The protocol

SCOPE has three components.

**1. The divergence test.** A change in MCC can mean two different things, and they
imply opposite research strategies. Either the model ranks residues better — in which
case *every* threshold improves — or the ranking is unchanged and only the cut point
moved. MCC is measured at one threshold and cannot tell these apart. AUROC integrates
over all thresholds and can. With `ε` a noise floor estimated from seed variance:

| condition | conclusion |
| --- | --- |
| `\|ΔAUROC\| > ε` | the layer has headroom |
| `\|ΔMCC\| > ε` and `\|ΔAUROC\| ≤ ε` | operating-point shift only |
| both `≤ ε` | the intervention is inert |

**2. Layer stratification.** A handful of scattered failures proves nothing — maybe
the right thing simply wasn't tried. For a set of negative results to exclude
anything, it has to *cover* the space. SCOPE requires every layer to be touched by at
least **two independent mechanisms**.

**3. Control discipline.** A negative result is only worth reporting if it is not an
implementation bug. Every patch is written as a switch, defaults to off, and must be
verified bit-identical to upstream when off, *before* it is ever turned on.

SCOPE needs only two things from the system under test: probabilistic predictions and
a labelled test set. It assumes nothing about the architecture.

---

## Results

Diagnosis run on LFRA. Seed 42, Kaggle Tesla T4. Baseline is our own reproduction,
not the published number — every claim below is an internally controlled difference.

### Reproduction

| Split | Published (5 seeds) | σ | Reproduced (seed 42) | Δ |
| --- | --- | --- | --- | --- |
| `epitope_ratio` | 0.477 | 0.010 | **0.4564** | −0.0206 (−2.1σ) |
| `epitope_group` | 0.191 | 0.015 | **0.1842** | −0.0068 (−0.5σ) |

SE(3) invariance verified: independent rigid transforms of each partner change logits
by at most 1.20e−5, with **0.00% decision flips**.

### The twelve configurations — `epitope_group`

| Intervention | Layer | MCC | AUROC | ΔMCC |
| --- | --- | --- | --- | --- |
| **`pos_weight` = 53.18** | class weight | **0.1953** | 0.6827 | **+0.0111** |
| `pos_weight` 53.18 + wd 1e-4 | + regularisation | 0.1924 | 0.6761 | +0.0082 |
| *baseline (reproduction)* | — | *0.1842* | *0.6882* | — |
| `max_epochs` 40 | schedule | 0.1807 | 0.6880 | −0.0035 |
| bidirectional fusion | architecture | 0.1770 | 0.7016 | −0.0072 |
| adaptive `pos_weight`, β=0.5 | class weight | 0.1759 | 0.6824 | −0.0083 |
| adaptive `pos_weight`, β=1.0 | class weight | 0.1757 | 0.6787 | −0.0085 |
| `pos_weight` 53.18 + ep20 | + schedule | 0.1741 | 0.7031 | −0.0101 |
| `pos_weight` 90 + ep20 | + schedule | 0.1721 | 0.6949 | −0.0121 |
| `max_epochs` 15 | schedule | 0.1710 | 0.7093 | −0.0132 |
| count regulariser, λ=3.0 | objective | 0.1675 | **0.5763** | −0.0167 |
| `max_epochs` 25 | schedule | 0.1495 | 0.6870 | −0.0347 |

**Read the AUROC column.** It does not move. The one configuration that leaves the
band leaves it downward, and only because that intervention actively destroys ranking
information (see below). `L⁺ = ∅`: no layer in the swept set has headroom.

For reference, EpiFormer reaches **AUROC 0.8685** on this same split with a different
feature family. The 0.68 ceiling belongs to the representation, not to the data.

### Outcome of the diagnosis

Class weighting was the only layer where MCC moved upward at all. Recalibrating there:

| Split | baseline | `pos_weight` = 53.18 | Δ |
| --- | --- | --- | --- |
| `epitope_group` | 0.1842 | **0.1953** | +0.0111 |
| `epitope_ratio` | 0.4564 | **0.4709** | +0.0145 |

No architectural change. The value 53.18 is transferred from EpiFormer's
hyperparameter search, where it was the best setting for this split; LFRA uses its
auto-computed ≈14.6 for both splits.

This is presented as what it is — an operating-point shift, consistent with the
diagnosis rather than in tension with it. On `epitope_group` the gain is entirely
recall (0.1549 → 0.1761, coverage 49% → 57%) at flat precision. On `epitope_ratio`
precision *and* recall both improve, with fewer positive predictions.

---

## Two findings about the AsEP evaluation framework

These do not depend on which method you run, and apply to any work using this
benchmark.

### Validation does not represent test on `epitope_group`

| Split | Val@best MCC | Test@best MCC | gap |
| --- | --- | --- | --- |
| `epitope_ratio` | 0.4708 | 0.4564 | **0.0144** |
| `epitope_group` | 0.6232 | 0.1842 | **0.4390** |

A **thirty-fold** difference under identical architecture, data and procedure. On
`epitope_group`, validation MCC is *higher* than the test MCC of the easier split.

The cause is in the split definition: the group split removes test epitope groups
from train **and** validation, but does not stop validation from sharing groups with
train. So validation measures recall of groups already seen, while test measures
generalisation to unseen ones. Every method on this benchmark selects checkpoints by
validation AUPRC and tunes thresholds by validation MCC — on this split, both are
being done on the wrong distribution.

Three fixes, cheapest first: report metrics at a fixed threshold alongside the tuned
one (EpiFormer does this, at 0.3); select on a group-disjoint subset of validation;
or redefine the split so validation carries the same constraint as test.

### Metric pooling is not consistent across papers

AsEP and WALLE compute MCC **per complex and average**. Other work concatenates
probabilities across all 170 test complexes and computes **one** MCC over ~45,000
residues. With antigen sizes spanning nearly two orders of magnitude, these are
different quantities: pooling weights large antigens by residue count, averaging
weights every complex equally.

Recommendation: report both. It costs nothing — both come from the same prediction
array — and it removes a source of cross-paper incomparability.

---

## Why the failures failed

Mechanisms, measured rather than guessed. Three of these are interventions anyone who
reads EpiFormer and then looks at LFRA would reach for.

**Count regulariser → ranking destroyed.** `|Σpᵢ − Σyᵢ|` constrains the *total* and
nothing else. It is satisfied perfectly by any distribution with the right sum,
including a uniform one, so it carries **zero bits** about *which* residue is an
epitope. At λ=3.0 that is 12% of the objective turned into pure noise for a ranking
problem, and AUROC measures exactly that: 0.6882 → 0.5763. EpiFormer's original form,
`‖ŷ−y‖₁`, is per-residue and does carry ranking information — our "improvement" over
their formula is the source of the defect.

**Adaptive class weight → behaves like baseline.** The hypothesis was that one global
weight under-weights large antigens, where epitopes are rarer (14% of residues on
small antigens, 2% on the largest). Per-complex weights were measured at 6.1 / 14.2 /
44.0 / 77.9 across the size range — but they *average* to 14–15, essentially the
global value already in use. Recall came out at 0.1503 and 0.1545 versus the
baseline's 0.1549.

> This **refutes our own initial hypothesis.** When 53.18 later worked, the natural
> explanation was that it corrects miscalibration on large antigens. This experiment
> shows that explanation is wrong: a correct per-complex calibration reproduces the
> baseline. 53.18 does not calibrate anything; it simply pushes positive weight past
> balance.

**Bidirectional fusion → parameters added to an already-overfit model.** −0.0072 and
−0.0301 on the two splits. A matched-capacity control exists by construction: the
bidirectional mode has 3,617,793 parameters and upstream with `n_layers_cross=4` has
*exactly* 3,617,793, so mechanism separates from capacity. Note also that this is not
a faithful test of EpiFormer's mechanism — they interleave across *multiple* encoder
layers and LFRA has only *one* per partner, so there is nowhere to interleave.

**Early stopping → nothing to stop.** Test MCC sits at 0.17–0.18 from epoch 14 to 100
while train climbs to 0.99 and validation to 0.62. Overfitting here does not *destroy*
test performance; it simply does not *feed* it — consistent with the validation
finding above.

---

## Reproducing

### Locally, with a CUDA GPU

```bash
pip install -r requirements.txt
cp machine.local.json.example machine.local.json
# set data_root, cache_root, runs_root

bash scripts/run_local.sh train LFRA group 42 \
  --set hparams.max_epochs=100 --set hparams.pos_weight=53.18
```

### On Kaggle (Tesla T4, ~50 s/epoch, 45–90 min per run)

The AsEP data is published as a Kaggle Dataset to avoid the Google Drive bandwidth
cap that blocks the upstream download link after roughly 12 fetches of the 2.64 GB
archive. Three environment fixes are needed and none touches the model:

- point the data root at `/kaggle/input` instead of the Drive link
- resolve the doubly-nested directory Kaggle creates when it auto-extracts
  `tar.gz` — it passes every `isdir` check and only fails at training time
- set `PYTHONUNBUFFERED=1` so per-epoch metrics stream instead of appearing after
  80 silent minutes

### A syntax trap worth knowing

Override parsing goes through `yaml.safe_load`. YAML 1.1 requires scientific notation
to carry **both** a decimal point and an exponent, so `1e-4` parses as a *string* and
raises a type error inside AdamW at the first optimiser step. Write `1.0e-4` or
`0.0001`. This cost one full run.

---

## What this fork adds

| Path | Change |
| --- | --- |
| `baselines/se3bench/common.py` | `LFRA_FUSION` switch: `late` (upstream, default) or `mutual` (bidirectional fusion) |
| `baselines/se3bench/train.py` | `masked_count_loss`, `adaptive_pos_weight`; both inert unless enabled via hparams |

Every switch defaults to upstream behaviour. Verified when off:

| Patch | Check | Result |
| --- | --- | --- |
| bidirectional fusion | output logits | Δmax = 0.00e+00; 2,562,561 params, matches |
| count regulariser | loss value | 2.884507, matches to 6 digits |
| adaptive class weight | loss value | 2.884507, matches to 6 digits |

Everything else in `baselines/` is upstream.

---

## Still open

| ID | Ablation | Question it answers | Cost |
| --- | --- | --- | --- |
| A1 | `pos_weight` 53.18, seeds 43–44, both splits | does the gain clear seed variance? | 4 runs |
| A2 | baseline, seeds 43–44, both splits | matched-seed reference | 4 runs |
| A4 | `NoGeometry` on this setup | confirms the geometry-contribution reading by measurement | 2 runs |
| A6/A7 | `pos_weight` grid at 25 / 40 / 70 | is 53.18 an extremum? | 6 runs |
| A9 | per-residue `‖ŷ−y‖₁` | EpiFormer's actual formula, never tested here | 2 runs |
| A10 | focal loss | already wired upstream (`focal_weight`), never tried | 2 runs |
| A3 | recompute MCC per complex | quantifies the pooling finding | **no GPU** |
| A5 | stratify by antigen size | is the gain uniform or size-dependent? | **no GPU** |
| A8 | Test@0.5 vs Test@best | quantifies the cost of threshold tuning | **no GPU** |

A3, A5 and A8 need no training: test predictions are already saved in each run's
`final_metrics.json`.

`NoGeometry` has its own config here, so A4 runs as
`bash scripts/run_local.sh train NoGeometry group 42` — not via `--set`.

### A falsifiable prediction

If the diagnosis is right, any further objective-level intervention on this feature
family will move MCC by less than ±0.02 on `epitope_group` and will not move AUROC
out of 0.676–0.709. Stated because one run can refute it.

---

## Attribution

The code in `baselines/`, `ablations/` and `scripts/` is derived from the LFRA
repository (Fan, Wu, Yu and Fu, *Local-Frame Rotary Attention for Antibody-specific
Epitope Prediction*, arXiv:2608.01092), licensed under **GPL-3.0**. This fork remains
GPL-3.0; see [LICENSE](LICENSE).

The AsEP dataset (Liu, Denzler, Chen, Martin and Paige, NeurIPS 2024 Datasets &
Benchmarks, arXiv:2407.18184) is distributed under CC BY 4.0. The AsEP *code* is MIT;
the *data* is CC BY 4.0 — these are different licences and the data terms are the ones
that apply to any redistribution of the dataset.

SCOPE — the protocol, the diagnosis, the patches listed above and the findings on this
page — is the contribution of this fork.

## Citation

Nguyễn Mai Thanh Thư. *SCOPE: Quy trình chẩn đoán tầng giới hạn cho dự đoán epitope
tế bào B đặc thù theo kháng thể.* Báo cáo dự án khoa học, Trường Đại học Công nghệ,
Đại học Quốc gia Hà Nội, 2026. Supervisor: TS. Phạm Thị Quỳnh Trang.