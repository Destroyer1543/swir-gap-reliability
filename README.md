# Reliability of SWIR Reconstruction Under Gap-Severity Shifts

Code, split tables, scene index, trained weights and analysis records for the paper

> **Reliability of Shortwave-Infrared Reconstruction Under Gap-Severity Shifts: Diagnostics, Training, and Calibration**
> Adithya Annamalai J K and Rama Parvathy L, School of Computer Science and Engineering, Vellore Institute of Technology, Chennai.
> Submitted to *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing* (JSTARS).

The study fixes a SWIR reconstructor (a residual U-Net that fills missing Sentinel-2 B11/B12, Landsat-7 SWIR or Aqua MODIS band 6 from the remaining bands) and compares what different reliability information adds on top of it: learned decoder features, test-time-augmentation spread, local spectral diagnostics, and a **re-masking audit** that moves the scene's own gap pattern onto observed pixels and measures the reconstructor's errors there. Every score is calibrated with the same spatially clustered split conformal procedure and evaluated for error ranking (AURC, MAE@80), pixel/block coverage and interval score, under familiar masks, three gap-severity shifts, a geographic shift and two further sensors.

In the code the project is called **EviRest** (`evirest/`). Score names in the code map to the paper as follows:

| Code name | Paper name |
|---|---|
| `feat` | learned features (LF) |
| `feat_tta` | LF + TTA spread |
| `evid` | LF + spectral diagnostics (LF+SD) |
| `feat_rm` | LF + re-masking audit (LF+RA) |
| `evid_rm` | combined (LF+SD+RA) |
| `geom`, `const` | geometry-only / constant scale |
| `dis`, `rm`, `raw_*`, `raw_gbm` | untrained and fitted raw scores |
| `joint` | joint Gaussian mean–variance U-Net |
| `plong_s0` | the fixed Sentinel-2 predictor (seeds `plong_s1`, `plong_s2`) |
| `pmod_s0`, `pmod_b6`, `pmod_aq` | MODIS $R_T$, $R_{T6}$, $R_{Aq}$ |
| PRIMARY / STRESS / BROAD | narrow-gap / wide-gap / broad mask mixtures |

## Repository layout

```
evirest/            the package
  data/             group sampling and splits (manifest.py), STAC download (prepare*.py), gap masks (gaps.py), chip store (dataset.py)
  models/           residual U-Net (reconstructor.py), matched scale heads (scale.py), STS-CNN re-implementation (stscnn.py)
  evidence/         local spectral model + disjoint audit (local.py), re-masking audit (remask.py), gap geometry (geometry.py)
  baselines/        linear/harmonic interpolation, FastHyIn, HaLRTC, within-class local fitting (classical.py)
  evaluation/       selective risk, split conformal, bootstraps (metrics.py)
  pipeline.py       frozen inference step shared by every evaluation
  provenance.py     compute-version hash and lineage sidecars
scripts/            entry points: training, evaluation dumps, every analysis, figures; stage_*.sh are the exact job lists
tools/gpuq.py       the small GPU job queue the stage scripts submit to
tools/relocate.py   rewrites the hard-coded /root/sate path to this checkout
runs/<run>/         training arguments (args.json), training logs, checksums of the weights, and every analysis output
                    (JSON/MD/CSV) with its lineage sidecar (*.prov.json)
data/manifest/      groups, splits, chip tables, band statistics, global reference spectra
data/scene_index/   exact STAC item IDs, dates, tiles and pixel windows of every raw file used
figures/            final paper figures and the cached assets they are drawn from
paper/              tables_v3_generated.md (every table value in the paper), manifest_v3.json (its sources), build_v3_tables.py
docs/               Python environment record (environment.txt, pip_freeze.txt)
```

## Weights and baseline predictions

Weights are too large for git and are attached to the [GitHub release](https://github.com/Destroyer1543/swir-gap-reliability/releases/tag/v1.0):

| Asset | Contents |
|---|---|
| `checkpoints_v3.tar` (494 MB) | every model behind the paper's numbers: Sentinel-2 U-Nets `plong_s0/s1/s2`, `plong_broad`, `point_small`, STS-CNN `point_sts`, Landsat-7 `pl7_s0`, MODIS `pmod_s0/b6/aq`, joint networks `joint_s0/s1/broad` (`best.pt`); all reliability heads `fh3_*/head_*.pt`; boosted raw-score models `ev3_*_raw/gbm_*.joblib` |
| `baseline_predictions.tar` (271 MB) | FastHyIn, HaLRTC and within-class local fitting predictions on the test subset (`runs/baselines/*.npz`) |
| `SHA256SUMS.txt`, `checkpoints_SHA256SUMS.txt` | checksums |

Unpack both into the repository root (`tar xf checkpoints_v3.tar`); files land under `runs/`. The `runs/<run>/*.sha256` files in the repository give the size and SHA-256 recorded when each checkpoint was written.

The per-pixel evaluation dumps (`runs/<run>/dump_*.npz`, 16 GB as slim copies) are not in this repository. They are available from the authors on request; everything in `runs/` was computed from them.

## Environment

Python 3.12, PyTorch 2.5.1 (CUDA 12.1), NumPy 2.4, SciPy 1.17, scikit-learn 1.8, pandas 2.3. The experiments ran on NVIDIA H100 GPUs under Ubuntu 24.04; `docs/pip_freeze.txt` is the full environment.

```bash
pip install -r requirements.txt
python tools/relocate.py          # the scripts use absolute paths under /root/sate; this rewrites them to this checkout
export PYTHONPATH=$PWD
```

FastHyIn additionally needs `bm3d`/`bm4d` (`pip install bm3d bm4d`).

## What runs without the imagery

- **Tables.** `paper/tables_v3_generated.md` holds every number in the paper, generated by `paper/build_v3_tables.py` from the JSON in `runs/`. `paper/manifest_v3.json` lists the source file of each table and the lineage status of each source.
- **Natural Earth polygons** (split map and group sampling) are not committed because `aux` is a reserved folder name on Windows. Download them into `data/aux/`:
  `ne_50m_land.zip` from https://naciscdn.org/naturalearth/50m/physical/ne_50m_land.zip and `ne_50m_admin0.zip` from https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip (save under that name).
- **Figures.** `python scripts/figures_final.py` redraws Figs. 1 and 3–6 from the stored JSON and `figures/assets/*.npz`; `python scripts/fig_maps_final.py --plot_only` redraws the example-chip maps.
- **Inspecting a result.** Every analysis output in `runs/` has a `.prov.json` sidecar with the script, its hash, the arguments, the compute and analysis code versions, and content hashes of its inputs.

## Full reproduction

1. **Imagery.** `data/scene_index/raw_index_raw*.jsonl` lists every raw file (group, location, STAC item IDs, dates, tile, pixel window) for Sentinel-2 L2A, Landsat-7 C2 L2 and MODIS MOD09A1/MYD09A1 C6.1. Download from Microsoft Planetary Computer with `evirest/data/prepare.py`, `prepare_l7.py`, `prepare_modis.py` and `scripts/modis_aux_fetch.py`, then build the chip caches with `scripts/prep.py`. The `data/manifest/cache_*_df.csv` tables let you confirm that the rebuilt chip order is identical. The catalog can change over time; if an item ID differs, pin the items from the index.
2. **Training.** Each `runs/<run>/args.json` holds the exact arguments of that run:
   - point reconstructors: `scripts/train_point.py` (e.g. `plong_s0`: 60k iterations, batch 32, AdamW 2e-4, Huber δ = 0.1·std);
   - reliability heads (all arms jointly on identical batches): `scripts/train_scale.py`, job list in `scripts/stage_v3_heads.sh`;
   - joint mean–variance network: `scripts/train_joint.py`.
3. **Evaluation dumps.** `scripts/eval_dump.py` (one record per hidden SWIR entry) and `scripts/eval_joint.py`, with the exact commands in `scripts/stage_v3_eval.sh`, `stage_v3_final.sh`, `stage_v3_round3.sh` and `stage_v3_round4.sh`. The stage scripts submit jobs to `tools/gpuq.py` (`python tools/gpuq.py runner` in one shell; replace `$Q ... --` with a direct call to run them sequentially).
4. **Analyses.** The same stage scripts run every analysis on the dumps.

## Where each result comes from

| Paper item | Scripts | Outputs |
|---|---|---|
| Point accuracy (Sec. V-A), WCLF and STS-CNN comparators | `analyze.py`, `run_wclf.py`, `run_fasthyin.py`, `evirest/models/stscnn.py` | `runs/ev3/report_*.json`, `runs/ev3/wclf_*.json` |
| Table II: ranking, coverage, interval score on Sentinel-2 | `analyze.py`, `covdraws.py`, `reference_is.py`, `fit_raw_spec.py`, `raw_gbm.py`, `joint_compare2.py` | `runs/ev3*/` |
| AURC gain and robustness (group / macro-cell / 10° / leave-continent-out) | `spatial_boot.py`, `effect_size.py`, `did.py`, `binned_validate.py` | `runs/ev3/spatialboot_*.json`, `effect_*.json`, `did_*.json` |
| Table III and Fig. 4: training × calibration factorial | `factorial_contrasts.py`, `covdraws.py`, `coverage_ci.py` | `runs/ev3_tc_p`, `runs/ev3_tc_b`, `runs/ev3_broad` |
| Depth-resolved coverage (Fig. 5), Mondrian calibration | `coverage_mechanism.py`, `mondrian_depth.py`, `fig_maps_final.py` | `runs/ev3/mechanism.json`, `mondrian_*.json` |
| Re-masking audit representativeness and offsets | `remask_study.py` | `runs/ev3/remask_study_*.json` |
| Table IV and Fig. 6: Aqua band 6 | `modis_tileboot.py`, `raw_gbm.py`, `reference_is.py`, `modis_fill_provenance.py` | `runs/ev3_aq*`, `runs/ev3_mod*` |
| Terra transport check | `modis_deadcheck.py` | `runs/ev3_aq/deadcheck_*.json` |
| Dead-pixel decision example | `modis_terra_decision.py`, `terra_exact.py`, `modis_crosscheck.py` | `runs/ev3_aq/` |
| Guidance loss, downstream decisions, region means | `sweep_table.py`, `decision2.py`, `decision_region.py`, `downstream2.py`, `index_elig.py` | `runs/ev3/` |
| Inference cost | `timing_all.py` | `runs/ev3/timing_all_r{1,2,3}.json` |
| Leakage tests and re-run determinism | `integrity_checks.py`, `determinism_check.py` | `runs/fh3_*/integrity_*.json`, `runs/ev3_raw/determinism.json` |
| Fig. 2 split map; Figs. 1, 3–6 | `fig_splitmap.py`, `fig1_assets.py`, `figures_final.py` | `figures/` |

Docstrings and comments in the scripts cite sections of the authors' internal lab notebook (`RESEARCH.md §…`) and internal review rounds. The protocol entries that matter for the paper are summarized in Tables S1–S2 of the supplementary material.

## Code versions

- **Compute version `6e543dab1215`**: a hash over `evirest/data`, `models`, `evidence`, `pipeline`, `config` and `baselines` (`evirest/provenance.py`). Every reconstructor, head and dump in the paper was produced at this version, and this checkout reproduces both hashes.
- **Analysis-code version `ff69543bf7f2`**: a hash over `evirest/evaluation` and `evirest/provenance.py`. `tools/relocate.py` edits path strings in `evirest/evaluation/metrics.py`, so it changes this hash (not the compute version); `python tools/relocate.py --undo` restores the original bytes.

## Data licences

Sentinel-2 data: Copernicus (modified Copernicus Sentinel data 2022–2024). Landsat-7 and MODIS: USGS / NASA, public domain. All accessed through Microsoft Planetary Computer. Natural Earth: public domain. RESOLVE Ecoregions 2017 (used once to assign biome strata, stored in `data/manifest/group_biome.csv`) is not redistributed here; it is available from https://ecoregions.appspot.com/ and goes in `data/aux/eco/Ecoregions2017.zip`.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## Licence

Code: MIT (see `LICENSE`).
