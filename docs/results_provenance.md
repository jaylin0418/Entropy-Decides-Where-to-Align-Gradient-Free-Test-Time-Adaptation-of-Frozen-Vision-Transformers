# Results provenance

Which score files and which steps of `reproduce_paper.sh` stand behind every table and figure of the report. All score files
are in `results/scores/`. `scripts/make_paper_numbers.py` collects them into `results/paper_numbers.json`, `paper/make_numbers.py`
turns that into the macros of `paper/numbers.tex` and `paper/make_figures.py` into the figures. `results/number_inventory.csv`
goes one level further: one row per number printed in the report, with its macro, its path in `paper_numbers.json`, its score
file and its steps.

Split names in the file names: `design` is the dev split, `heldout4` the test split, and `heldout`, `heldout2`, `heldout3` the
three earlier held-out sets of the stability check. For ImageNet-R and ImageNet-Sketch, `heldout` names their three test cells.

| table or figure | score files | steps |
|---|---|---|
| Table 1, the calibrated cascade on the test images | `forward_only_heldout4_vitb_{exit,cbar_exit,rule,cbar_rule,rule_abl,cbar_rule_abl,rule_random,cbar_rule_random}`, `timing_heldout4_vitb_{tables,others}` | S5 E38 E39 E52–E55 E64 E65 C6 C7 → R39 R45 R46 R64 R65 |
| Table 2, how many images the calibration needs | `rule_sample_size_design_vitb{,_cbar}`, `forward_only_heldout4_vitb_{rule_small,cbar_rule_small,cbar_rule_p192}`, `forward_only_heldout4_vitb_fewshot{,_k10,_k1}_<cell>` | A9 A10 E56 E57 E69 E70 → R45 R46 R56 R57 |
| Table 3, across models and shifts | `forward_only_heldout4_vitb_{exit,rule,cbar_rule}`, `forward_only_heldout4_vits_{two_site,rule}`, `eta_heldout4_{vitb,vits}{,_stack}`, `forward_only_heldout4_<model>_{ca_inc,cbar_ca}`, `eta_heldout4_<model>_{ca_inc,cbar_ca}{,_stack}`, `forward_only_heldout_<model>_ca_sketch`, `eta_heldout_<model>_ca_sketch{,_stack}`, the calibrations below | E38 E52 E53 E67 E68 E72–E76 E83–E88 → R39 R45 R46 R54 R55 R59–R63 R73–R78 |
| Figure 1, where to align and the entropy | `forward_only_design_vitb_{two_site,sweep}`, `eta_design_vitb{,_sweep}`, `site_choice_design_vitb{,_cbar}` | S5 E10 E19 E24 E25 E34 E35 → R3 R22 R24 R25 A6 A7 |
| Figure 2, the method (its calibration panel) | `site_choice_design_vitb` | A6 |
| Table S1, the images of every split | `split_check` (also writes `data/splits/*.csv`) | A17 |
| Figure S1 and Algorithm S1, one batch through the cascade | the cached dev images and `forward_only_design_vitb_exit` | E36 → R39 → P5 |
| Figure S2, the depth sweep by corruption family; C.1 | `forward_only_design_vitb_{two_site,sweep}`, `forward_only_heldout4_vitb_exit` | E19 E24 E38 → R22 R24 R39 |
| Figure S3, the drift by depth; C.2 | `drift_by_depth_design_vitb`, `site_selection_design_vitb` | F9 → R26 R27 |
| Figure S4 and Table S2, entropy against accuracy across models and shifts; the natural shifts in full | `site_choice_design_<pair>{,_t6}`, `calib_<model>_<dataset>`, `forward_only_design_<model>_ca_<dataset>`, `forward_only_heldout_<model>_ca_{r,sketch}`, `eta_heldout_<model>_ca_{r,sketch}{,_stack}{,_clean4}` | S5 S6 S8 S9 E58 E66 E67 E68 E76 E92 → A11–A14 R47 R53 R54 R55 R63 R82 |
| C.4, one block per benchmark | `site_selection_design_vitb`, `site_choice_design_vitb`, `forward_only_design_vitb_sweep` | R27 A6 |
| D.1 and Figure S5, what the calibration picks and why | `site_choice_design_vitb{,_cbar,_cbar_t7}`, `forward_only_design_vitb_{select,cbar_select}` | E34 E35 → A6 A7 A8 |
| Figure S6 and D.3, the calibration from fewer images | `rule_sample_size_design_vitb{,_cbar}` and the Table 2 runs | A9 A10 |
| Table S3, the cascade per corruption | `forward_only_heldout4_vitb_{exit,cbar_exit,rule,cbar_rule}` | E38 E39 E52 E53 → R39 R45 R46 |
| Table S4 and E.2, over image sets and on streams | `forward_only_{heldout,heldout2,heldout3}_vitb_rule`, `forward_only_heldout3_vitb_cbar_rule`, `forward_only_design_vitb{,_cbar}_rule`, their references `forward_only_{heldout,heldout2}_vitb_two_site`, `forward_only_heldout3_vitb{,_cbar}`, `forward_only_design_vitb{_two_site,_cbar}`, and `streams_heldout4_vitb_{rule,eta}` | E19 E20 E28 E29 E30 E31 E60–E63 E81 E82 T6 T8 → R22 R33 R34 R35 R37 R49 R50 R51 R68 R71 R72 |
| Table S5, ablations and controls | `forward_only_heldout4_vitb_{rule_abl,cbar_rule_abl,rule_random,cbar_rule_random,rule_views,cbar_rule_views,rule_ctl,cbar_rule_ctl,exitctl,cbar_exitctl}` | E48 E49 E54 E55 E64 E65 E77–E80 → R43 R45 R46 R66 R67 R69 R70 |
| E.4, the main path inside ETA and SAR | `eta_heldout4_{vitb,vits}{,_stack}`, `eta_{heldout,heldout2}_vitb_two_site`, `eta_heldout3_vitb`, `sar_heldout4_vitb`, and the stack-inside-ETA files of Table 3 | E21 E32 E33 E85–E89 → R23 R36 R38 R75–R79 |
| Table S6, intervals of the test gains | `review_checks` (from the saved per-image predictions) | A15 |
| Table S7 and Figure S7, other TTA methods, compute and time | `forward_only_heldout4_vitb_{exit,rule,rule_random}`, `eta_heldout4_vitb`, `sar_heldout4_vitb`, `pea_heldout4_vitb_src20k`, `foa_heldout4_vitb`, `timing_heldout4_vitb_{tables,others}`, `paper/compute_cost.py` | E38 E52 E64 E85 E89 E90 E91 C6 C7 → R39 R45 R64 R65 R75 R79 R80 R81 |
| Section G, other maps | `block_alignment_design_vitb`, `forward_only_design_vitb_hier` | S7 E26 F8 → R20 R29 |
| Section H, the source-image sensitivity and PEA on the dev cells | `forward_only_design_vitb{,_src50,_src300,_ablations}`, `pea_design_vitb{,_src20k}` | S1 S3 S4 E1 E5 E6 E7 E17 E18 → R1 R7 R8 |

Every row ends with steps P1 (`make_paper_numbers.py`) and P2 (`make_numbers.py`, `make_figures.py`).
