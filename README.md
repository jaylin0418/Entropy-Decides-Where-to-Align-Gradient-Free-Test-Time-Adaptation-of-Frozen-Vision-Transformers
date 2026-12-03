# Entropy Decides Where to Align: Gradient-Free Test-Time Adaptation of Frozen Vision Transformers

Code, scored results and report for [Entropy Decides Where to Align](paper/report/report.pdf) (Jie Lin, CPSC 532X course
project, University of British Columbia, 2026; 4 pages plus supplement). The repository regenerates every number, table and
figure of the report from the committed score files, and every score file from the commands in `reproduce_paper.sh`.

<p align="center"><img src="paper/figures/framework.png" width="720"></p>

A frozen vision transformer is corrected without labels or gradients by one closed-form whitening-and-recoloring map (CORAL
with a source prior), placed at the pixel patches (**TokAlign**) or after block *k* (**LayerAlign**), with NEO re-centering
the head input. The model's own prediction entropy decides where to align. A calibration on unlabeled dev images picks the
main block (the candidate with the lowest mean entropy) and two branch blocks, and at test time an image whose entropy is
above a threshold also runs the map at the two branch blocks, its three predictions averaged by confidence. On the ImageNet-C
test images this calibrated cascade adds +1.36 points to its main path and +6.26 to NEO for ViT-B/16, adds +1.20 on
ImageNet-C-bar with the blocks chosen on ImageNet-C, and leaves clean accuracy unchanged. On ImageNet-R and ImageNet-Sketch it
helps DeiT-B/16 but not the AugReg ViTs.

## Requirements

```
pip install -r requirements.txt
```

Python 3.12, PyTorch 2.9 and `timm==0.4.12`, pinned because its default `vit_base_patch16_224` and `vit_small_patch16_224`
weights are the AugReg checkpoints of the report (`deit_base_patch16_224` and `deit_small_patch16_224` are the DeiT
checkpoints, downloaded by timm on first use). FOA needs a second environment with `timm==1.0.15` and `cma`, passed to
`reproduce_paper.sh` as `PY_TIMM1`. The official FOA and PEA code is not redistributed: fetch it at the pinned commits given
in `third_party/foa/SOURCE.md` and `third_party/pea/SOURCE.md`. The official EATA/SAR code is in `third_party/sar` (BSD
3-Clause, unchanged). Nothing is trained, and all runs are FP32 with TF32 disabled.

## Data and splits

| variable | dataset | layout |
|---|---|---|
| `IMAGENET_VAL` | ImageNet-1k validation | `<wnid>/ILSVRC2012_val_*.JPEG` |
| `IMAGENET_C` | [ImageNet-C](https://github.com/hendrycks/robustness) | `<corruption>/<severity>/<wnid>/*.JPEG` |
| `IMAGENET_C_BAR` | [ImageNet-C-bar](https://github.com/facebookresearch/augmentation-corruption), the authors' archive extracted | the `cbar_download` directory, same layout |
| `IMAGENET_R`, `IMAGENET_SKETCH` | [ImageNet-R](https://github.com/hendrycks/imagenet-r), [ImageNet-Sketch](https://github.com/HaohanWang/ImageNet-Sketch) | class folders |

The splits are fixed permutations (seed 20261019, `tokalign/data.py`), and `data/splits/*.csv` lists the image IDs of every
split. ImageNet-C and ImageNet-C-bar corrupt the same validation originals, so they share the dev and test images (report
Table S1):

| split (name in the code) | images | used for |
|---|---|---|
| source (`source`) | 3,000 clean validation images | the source statistics of every placement |
| dev (`design`) | 2,000 originals per cell: 15 ImageNet-C corruptions and 10 ImageNet-C-bar corruptions at severities 3 and 5, and the clean cell | every setting and every calibration |
| test (`heldout4`) | 2,000 further originals per cell, the same cells | scored once by every main comparison |
| ImageNet-R, ImageNet-Sketch | three dev cells (`r-d1..3`) and three test cells (`r-h1..3`) of 2,000 images each | the natural-shift pairs |
| earlier held-out sets (`heldout`, `heldout2`, `heldout3`) | 2,000 originals per cell each | the stability check of Table S4 and Section E.4 only |
| PEA source (`pea_source`) | 20,000 clean validation images | PEA's own source statistics |

No image is in two of source, dev and test, which `tests/test_splits.py` and `scripts/analysis/check_splits.py` check by ID.
`--cache-dir cache` stores each decoded cell once as `.npy`.

## Reproducing the report

**From the committed scores (CPU, about a minute).** Every number, table and figure, then the PDF:

```
python scripts/make_paper_numbers.py      # results/scores/*.json -> results/paper_numbers.json
python paper/make_numbers.py              # -> paper/numbers.tex (the \pn{} macros of the report)
python paper/make_figures.py              # -> paper/figures/*.pdf (Figure S1 also needs the cached dev images, step P5)
python scripts/analysis/number_inventory.py
cd paper/report && pdflatex report && bibtex report && pdflatex report && pdflatex report
```

`paper/make_numbers.py` also asserts every claim the text makes about the numbers (which method is above which, on how many
pairs), so a changed score that breaks a sentence stops the build. `results/number_inventory.csv` lists every number printed
in the report with its macro, score file and the steps of `reproduce_paper.sh` behind it, and
[`docs/results_provenance.md`](docs/results_provenance.md) does the same per table and figure.

**Every run (GPU).** Set the data paths and run the whole pipeline in order (source statistics S, runs E/T/F/C on the GPU,
calibration and analyses A and scoring R on the CPU, the report P):

```
export IMAGENET_VAL=... IMAGENET_C=... IMAGENET_C_BAR=... IMAGENET_R=... IMAGENET_SKETCH=... PY_TIMM1=/path/to/timm1-env/bin/python
bash reproduce_paper.sh
```

**One result by hand: Table 1's cascade on ImageNet-C (ViT-B/16).** The calibration reads only the unlabeled dev
predictions; labels are read only to score.

```
D="--imagenet-val $IMAGENET_VAL --imagenet-c $IMAGENET_C --cache-dir cache --out-dir runs"
python scripts/compute_source_stats.py --model vitb --blocks --imagenet-val $IMAGENET_VAL --out stats/vitb_blocks.pt
# the 13 candidates on the dev cells: TokAlign alone, and TokAlign + LayerAlign after each block, with NEO at the head
python scripts/episodic/run_forward_only.py --split design --arms neo tok place_b6 tok+place_b6 --stats stats/vitb_blocks.pt --tag _two_site $D
python scripts/episodic/run_forward_only.py --split design --arms $(for k in 1 2 3 4 5 7 8 9 10 11 12; do printf 'tok+place_b%s ' $k; done) --stats stats/vitb_blocks.pt --tag _select $D
# the calibration (CPU): label_free.trunk_pick_by_entropy is the main block, label_free.second_opinion_pick_pair the branches
python scripts/analysis/site_choice.py --logits runs/logits --base forward_only_design_vitb_two_site --blocks forward_only_design_vitb_select --imagenet-val $IMAGENET_VAL --cells inc --out calib_vitb_inc.json
# the test cells: NEO, TokAlign, the gated main path and the cascade with main block 6 and branches 4 and 11 (theta 1.5 nat)
python scripts/episodic/run_forward_only.py --split heldout4 --arms neo tok pair_gated rule_t6_b4b11_gated --stats stats/vitb_blocks.pt --tag _table1 $D
python scripts/episodic/score_forward_only.py --runs runs/forward_only_heldout4_vitb_table1.json --imagenet-val $IMAGENET_VAL --out table1_inc.json
```

Arm names: `neo`, `tok` (TokAlign), `place_b<k>` (LayerAlign after block k), `tok+place_b<k>` (the main path without its
gate), `pair_gated` (the main path with main block 6 and its gate), `rule_t<b>_b<a1>b<a2>_gated` (the cascade with main block
b and branches a1 < a2), `eta`, `sar` and `tok+eta+place_b<k>`, `tok+eta+rule_t<b>_b<a1>b<a2>` (ETA with the main path or
the cascade inside, `run_gradient_host.py`). `--model vits|deitb|deits`, `--dataset r|sketch` and
`--cells clean <cells> --imagenet-c $IMAGENET_C_BAR` select the other models and shifts.

## Results

The calibrated cascade on the test images (report Table 1; top-1 %, unsure: the share of images that run the branches,
time: per batch relative to NEO on six of the test cells):

<!-- tab:exit -->
| ViT-B/16, top-1 % | ImageNet-C | ImageNet-C-bar | clean | unsure | time (× NEO) |
|---|---|---|---|---|---|
| NEO | 62.09 | 67.11 | 84.10 | 0% | 1.00 |
| + TokAlign | 64.11 | 67.95 | 84.10 | 0% | 1.39 |
| + LayerAlign after block 6 (the main path) | 67.00 | 69.04 | 84.10 | 0% | 1.90 |
| **+ branches after blocks 4 and 11 (the calibrated cascade)** | **68.36** | **70.23** | 84.10 | 35% | 2.94 |
| &emsp;branch 4 only | 67.71 | 69.59 | 84.10 | 35% | 2.52 |
| &emsp;branch 11 only | 67.80 | 70.01 | 84.10 | 35% | 2.30 |
| &emsp;branches on random images instead | 67.50 | 69.50 | 84.10 | 36% | 2.88 |

Each model-shift pair calibrated on its own unlabeled dev images (report Table 3; gains in top-1 points over NEO on the test
images; ρ: Spearman correlation of accuracy and negative mean entropy over the 13 candidates on the dev images; ETA columns
include NEO):

<!-- tab:across -->
| model | shift | blocks (main / branches) | ρ (dev) | main path | cascade | ETA | ETA + main path | ETA + cascade |
|---|---|---|---|---|---|---|---|---|
| ViT-B/16 | ImageNet-C | 6 / 4, 11 | +0.89 | +4.90 | +6.26 | +2.27 | +5.86 | +6.92 |
| ViT-S/16 | ImageNet-C | 6 / 4, 11 | +0.94 | +7.34 | +9.08 | +5.84 | +9.68 | +11.03 |
| DeiT-B/16 | ImageNet-C | 6 / 7, 8 | +0.97 | +8.25 | +8.52 | +1.88 | +9.24 | +9.31 |
| ViT-B/16 | ImageNet-C-bar | 7 / 5, 11 | +0.93 | +2.50 | +3.29 | +1.79 | +3.52 | +4.43 |
| ViT-S/16 | ImageNet-C-bar | 7 / 6, 11 | +0.95 | +4.65 | +4.95 | +3.92 | +6.44 | +7.11 |
| DeiT-B/16 | ImageNet-C-bar | 6 / 7, 8 | +0.88 | +2.27 | +2.56 | −0.90 | +2.58 | +3.26 |
| ViT-B/16 | ImageNet-Sketch | 11 / 1, 7 | +0.66 | +0.48 | +0.62 | +1.22 | +1.38 | +1.40 |
| ViT-S/16 | ImageNet-Sketch | 6 / 8, 11 | +0.38 | −3.45 | −0.48 | +3.87 | −1.00 | +1.08 |
| DeiT-B/16 | ImageNet-Sketch | 7 / 5, 8 | +0.33 | +2.68 | +3.30 | +1.77 | +4.08 | +4.37 |

ImageNet-R, DeiT-S/16, the per-corruption results, ablations and controls, the streams, the other methods (PEA, FOA, SAR) and
the bootstrap intervals are in the supplement of the report. `tests/test_report_tables.py` checks that these two tables equal
the report's.

## Repository layout

```
tokalign/          the method: aligner.py (the map at any placement, the gate, the cascade), runner.py (a stream of batches
                   through a host), stages.py, models.py, data.py (datasets and splits), hosts.py (ETA and SAR)
scripts/           compute_source_stats.py; episodic/ (run_*.py and score_*.py: forward-only, ETA, SAR, FOA and PEA runs, one
                   stream per cell); streams/ (continual streams); cost/ (timing); analysis/ (site_choice.py is the
                   calibration; review_checks.py the bootstrap intervals; check_splits.py the image IDs); block_alignment/;
                   make_paper_numbers.py (score files -> results/paper_numbers.json)
results/           scores/ (one JSON per scored run), paper_numbers.json, number_inventory.csv
paper/             make_numbers.py, make_figures.py, numbers.tex, figures/, report/ (report.tex, report.pdf)
data/splits/       the image IDs of every split
docs/              results_provenance.md, file_names.md (code names against report names), the held-out test records
tests/             CPU tests: the maps and the gate, the calibration rule, the splits, and that the committed scores rebuild
                   every number and table of the report
reproduce_paper.sh every run, score, number and figure of the report, in run order
```

Names in the code that differ from the report: `design` is the dev split and `heldout4` the test split, `trunk` the main
block, `second opinion` / `so` the extra branches, `routed` the unsure images, `rule_` arms the calibrated cascade and `exit_`
arms the cascade with the blocks of the earlier labeled search (5 and 9). [`docs/file_names.md`](docs/file_names.md) has the
full list.

## Tests

```
python -m pytest -q tests
```

CPU only, about a minute: the maps, the gate and the calibration rule against reference implementations, the splits'
disjointness, and that the committed score files rebuild `results/paper_numbers.json`, `paper/numbers.tex`, the number
inventory and the report's tables exactly.

## Citation

```bibtex
@misc{lin2026entropy,
  title  = {Entropy Decides Where to Align: Gradient-Free Test-Time Adaptation of Frozen Vision Transformers},
  author = {Lin, Jie},
  year   = {2026},
  note   = {Course project, CPSC 532X, University of British Columbia}
}
```

MIT license (`LICENSE`). `third_party/sar` keeps its BSD 3-Clause license. Built on NEO (Murphy et al.), ETA and SAR (Niu
et al.), CORAL (Sun et al.) and the timm checkpoints.
