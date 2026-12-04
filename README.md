# mwa_qa

Data quality analysis for the Murchison Widefield Array (MWA): metrics and
plots for pre-calibration visibilities, calibration solutions, visibilities
and images.

Originally written by Chuneeta Nunhokee
([Chuneeta/mwa_qa](https://github.com/Chuneeta/mwa_qa)).

## What it does

Each QA stage has a `run_*.py` script that reads data and writes a JSON file of
metrics, and a `plot_*.py` script that plots that JSON.

| Stage | Run | Plot | Input |
| --- | --- | --- | --- |
| Pre-calibration visibilities | `run_prepvisqa.py` | `plot_prepvisqa.py`, `plot_prepvis_groups.py` | uvfits + metafits |
| Calibration solutions | `run_calqa.py` | `plot_calqa.py`, `plot_caljson.py` | calibration solutions (fits) + metafits |
| Visibilities | `run_visqa.py` | `plot_visqa.py` | visibilities |
| Images | `run_imgqa.py` | `plot_imgqa.py` | images |

Prepvis QA can also score tiles within cable-flavour groups instead of against
the whole array (`run_prepvisqa.py --cable_flavor`), which avoids flagging an
entire flavour whose signal-path gain differs from the majority's.

Prepvis QA also looks for tiles that add lines at multiples of 781.25 ns
(1 / 1.28 MHz, the coarse channel) to every baseline they are on. In a power
spectrum these are horizontal ridges at multiples of 781 ns, flat in k_perp,
and the autocorrelations the rest of the scoring uses do not show them. The
check uses the cross-correlations of every time step that has data, which are
already in memory, and adds about ten seconds. It is on by default: the tiles
it finds go into `BAD_ANTS` and the flag table (reason `tile_comb`), and every
tile's score is in the metrics json under `TILE_COMB`. See
`mwa_qa/tile_comb.py` for the method.

![How the tile comb check works](docs/tile_comb_walkthrough.png)

The figure shows each step on synthetic data (`scripts/plot_tile_comb_walkthrough.py`
redraws it by calling the module's own functions): average the even and the odd
time steps and take out the smooth sky; multiply the two means' delay spectra
together, so only what repeats in both survives; add up the power at the comb
delays (coloured bands) and compare it with the same sum half way between them
(orange bands); take the median over a tile's baselines.

Helper scripts in `scripts/` convert results to CSV (`calqa_to_csv.py`,
`imgqa_to_csv.py`), merge them (`merge_csvfiles.py`, `gsheet_to_csv.py`), and
evaluate flagging thresholds (`eval_cutoff_threshold.py`,
`eval_threshold_ps.py`, `eval_threshold_img.py`). Run any script with `-h` for
its options.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

or use the Docker image:

```bash
docker build -t d3vnull0/mwa_qa:latest .
docker run -it -v /data:/data --entrypoint /bin/bash d3vnull0/mwa_qa:latest
```

## Usage

[manual_testing.md](manual_testing.md) has complete example commands for each
stage, including the plots. For example:

```bash
run_prepvisqa.py birli_${obsid}_2s_40kHz.uvfits ${obsid}.metafits \
    --out ${obsid}_prepvis_metrics.json
plot_prepvisqa.py ${obsid}_prepvis_metrics.json --save \
    --out ${obsid}_prepvis_metrics_modz.png
```

The tile comb check is on by default. To see what it found, or to switch it off
or change what counts as a comb tile:

```bash
jq '.TILE_COMB | {STATUS, N_STEPS, COMB_ANTS, MAX_TILE_Z}' ${obsid}_prepvis_metrics.json
run_prepvisqa.py ... --no_comb
run_prepvisqa.py ... --comb_z_threshold 3 --comb_min_frac 0.5
```

A tile is a comb tile if its score is above `--comb_z_threshold` and more than
`--comb_min_frac` of its baselines score above 2. Normal tiles score 0.2 to 0.5;
HexS25 to HexS28 (antennas 116 to 119) scored 20 to 33 on EoR1 2025-09-24, 03:22
to 04:38 AWST.

## Tests

```bash
pytest mwa_qa/tests -v
```

`mwa_qa/tests/test_manual_testing.py` runs the flows from `manual_testing.md`
against a small demo fixture, which `scripts/make_demo_fixture.py` can
regenerate. CI (`.github/workflows/ci.yml`) runs the tests, builds the Docker
image, runs the tests inside it, and publishes the image from `main` only.
