# Web Scale on a Budget: Tail-Aware Retrieval Evaluation

Code and per-query hardness for the AAAI-27 paper. A uniform 5% sample of the distractor pool,
a per-positive hardness estimate with a generalized-Pareto tail, and the closed-form map of Eq. 3
recover the 100M-distractor mAP of ILIAS and INSTRE, and the full-pool mAP@100 of GLDv2, to about
0.01.

## Layout

```
webscale_eval/   library: config, ILIAS/INSTRE/GLDv2 loaders, streaming pass, estimator, baselines, bootstrap
scripts/         one script per experiment (docstring names the table or figure it produces)
figures/         figure scripts
data/results/    outputs of the experiments as run for the paper (see "Released results")
```

The estimator (Algorithm 1 of the paper) is `webscale_eval/estimator.py`:
`per_pos_hardness` gives the sampled hardness of every positive, `ap_law` turns it into AP at any
gallery size. Constants: top-T = 4000 retained sampled scores per query, threshold at their 95th
percentile, GPD shape in [-0.5, 0], count when at least 5 sampled distractors outrank a positive or
fewer than 50 excesses exist, tail estimate floored at the count otherwise.

## Setup

```
pip install -r requirements.txt
export ILIAS_FEATURES=/path/to/ilias_features   # one folder per backbone, named as on the ILIAS server
export INSTRE_ROOT=/path/to/instre              # images + gnd_instre.mat
export GLDV2_ROOT=/path/to/gldv2                # index/, test/, meta/{index.csv,retrieval_solution_v2.1.csv}
export RESULTS=results                          # outputs (default)
```

Data:
- ILIAS features (queries, positives, 100 distractor shards per backbone, about 200 GB per
  backbone): `python scripts/download_ilias_features.py [backbone ...]`. Backbone keys:
  `dinov3_vitl16 dinov2_vitl14 siglip_384 siglip2_512 pe_core_336`. The ILIAS ground truth is read
  from the feature ids, so the ILIAS images are not needed.
- INSTRE: the images and `gnd_instre.mat` from the INSTRE release. Features are extracted in the
  ILIAS feature space: `python scripts/encode_instre.py --backbone dinov3_vitl16`; the other four
  backbones need the ILIAS feature-extraction code (`--ilias-repo /path/to/ILIAS/feature_extraction`).
- GLDv2: the index and test images plus the two metadata files, then
  `python scripts/encode_gldv2.py --backbone <key> --split index|query`.

A GPU with 24 GB is enough for every script. A full pass over the 100M pool took 17-33 minutes
per backbone from local SSD on one RTX A5000 (I/O-bound); a 5M sample takes about one minute.

## Reproducing the paper

| Paper | Command | Output |
|---|---|---|
| Table 1, per-query hardness | `scripts/run_ilias_full.py --backbone <key>` (5 backbones) | `results/ilias_full/<key>.npz` |
| Table 2 | official leaderboard values; estimates as Table 1 | |
| Table 3, Table 5 (GLDv2), Fig. 4 | `scripts/run_gldv2.py` then `figures/make_gldv2.py` | `results/gldv2/`, `gldv2.png` |
| Table 4 | `scripts/run_instre.py --backbone <key>` (5 backbones) | `results/instre/<key>.npz` |
| Fig. 1 | `figures/make_teaser_2d.py` (illustration, no measured data) | `teaser_2d.pdf` |
| Fig. 2 | `scripts/run_map_law.py --dataset ilias`, `scripts/run_hardness_100m.py --backbone dinov3_vitl16`, `scripts/run_ilias_full.py --backbone dinov3_vitl16`, `figures/make_law.py` | `law.png` |
| Fig. 3 | `scripts/run_map_law.py --dataset instre` then `figures/make_fig_cross.py` | `fig_cross.png` |
| Fig. 5, App. B (i) | `scripts/run_sensitivity.py` | `sensitivity.png` |
| Fig. 6, cost numbers | `figures/make_co2.py` | `co2.png` |
| App. B threshold table | `scripts/run_threshold_sweep.py` | |
| App. B regime statistics, Table 11 (App. E) | `scripts/run_examples.py` | `results/examples_dinov3.npz` |
| App. C, plug-in vs E[AP] | `scripts/run_exact_ap.py` | |
| Table 6 | `scripts/run_nested_ci.py` | `results/nested_ci.npz` |
| Table 7 | `scripts/run_equal_cost.py` | |
| App. C, twenty disjoint samples | `scripts/run_repeated_samples.py` | `results/repeated_samples.json` |
| Table 8 | `scripts/run_dup_stats.py --backbone <key>` | `results/dup/<key>_neardup.json` |
| Tables 9, 10 | `scripts/run_clustered_gallery.py --backbone <key> --sigma <sigma>` (sigma from Table 8; 0 for exact copies) then `scripts/summarize_dup.py` | `results/dup/` |
| Table 12 | `scripts/run_worst_queries.py` | |
| App. C, hard-mined pool | `scripts/run_hardmined.py --backbone <key> --mini-ids <file>` | `results/hardmined/<key>.json` |
| App. C, twenty-bin coverage | `scripts/run_coverage.py --backbone <key>` | `results/coverage/<key>.json` |
| App. C, Weibull ablation | `scripts/run_weibull_ablation.py --backbone <key>` | `results/weibull/<key>.json` |
| App. D, descriptor component | `scripts/run_giant_cluster.py --backbone <key>` | `results/giant/` |
| Summary of the four above | `scripts/summarize_appendix_c.py` | |

Scripts that read `results/ilias_full/<key>.npz` need `run_ilias_full.py` first. To start from the
released outputs instead, copy them into the results folder (`cp -r data/results results`); do not
point `RESULTS` at `data/results`, since the experiment scripts overwrite what they regenerate.

Notes on provenance:
- The paper's fixed sample is the start of the shard stream. Table 1 and the threshold sweep use the
  first 5% of the pool, int(0.05 M) = 4,957,215 rows; Tables 6, 7 and 11 and the App. B regime
  statistics use the first 5,000,000 rows. The two agree to three decimals.
- The five-backbone curves figure (`figures/make_teaser.py`, the former Fig. 1, not in the camera-ready) marks the estimate as the mean of three random 5M draws (`run_sample_size_draws.py`), as in
  the published figure; the fixed-sample values of Table 1 differ from them by at most 0.005.
- Fig. 4 and Table 3 use one 5% draw (seed 0). The published Fig. 4 used a second seed-0 draw
  (count 0.359, EVT 0.316 against 0.353 and 0.314 here); Table 3 is unchanged.
- GLDv2 (k = 100, pool of 759k) retains 2000 sampled scores per query; everything else retains 4000.
- `run_exact_ap.py` evaluates E[AP] under a Poisson(N x) count in closed form. The paper's Monte
  Carlo version gives the same 0.004-0.006 range.
- `run_repeated_samples.py` partitions the stream into contiguous, evenly spaced blocks; the paper's
  App. C coverage numbers (99/100, worst 0.015) come from the hash-binned partition of
  `run_coverage.py`, and the block partition gives a worst case of 0.013. The released
  `data/results/repeated_samples_paper_run.json` is the block-partition run, in the schema of the
  original script (`bb`, `cover_h`), not of this one.
- The released `.npz` files with per-query arrays are pickled by numpy 2 and need numpy >= 2 to load.
- The coverage and Weibull-ablation runs partition the pool by a hash of the distractor file name.
  The paper's runs used Python's per-process string hash, so their exact bins cannot be recreated;
  this release hashes with CRC-32, and the summary statistics are the reproducible target. The
  hard-mined run's uniform control is the first five shards (about 5M rows). `mini_ids.txt` is the
  mini-ILIAS distractor list (one file name per line), attached to this repository's v1.0 release as
  `mini_ids.txt.gz`.

## Released results

`data/results/` holds the outputs behind the paper's tables and figures, so the figure scripts and
the analysis scripts run without the features:
- `ilias_full/<key>.npz`: per query, the positive scores (`pos_sims`), the realized per-positive
  hardness at 100M (`xq_full`), true AP@1000 (`true_ap`) and the AP predicted from the fixed 5%
  sample (`evt_apq`); plus the dataset values, intervals and `M`. This is the per-query hardness
  release: with Eq. 3 it gives each backbone's mAP at any gallery size.
- `map_law/`, `hardness/`, `gldv2/`, `sample_size_draws/`, `sensitivity_dinov3.npz`,
  `examples_dinov3.npz`, `instre/`, `dup/`: inputs of the figures and of Tables 8-12.
- `hardmined/`, `coverage/`, `weibull/`, `giant/`: the App. C and App. D runs that
  `summarize_appendix_c.py` reports.

```
RESULTS=data/results python figures/make_law.py
RESULTS=data/results python scripts/run_exact_ap.py
```

## Citation

```
@inproceedings{meivar2027webscale,
  title     = {Web Scale on a Budget: Tail-Aware Retrieval Evaluation},
  author    = {Meivar, Boaz and Avidan, Shai},
  booktitle = {AAAI},
  year      = {2027}
}
```
