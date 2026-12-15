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

The plotting scripts also take a metrics json by http(s) url, such as the
presigned link `rclone link <remote>:<bucket>/<obsid>_prepvis_metrics.json`
prints. The plots are then written to the working directory.

## Tests

```bash
pytest mwa_qa/tests -v
```

`mwa_qa/tests/test_manual_testing.py` runs the flows from `manual_testing.md`
against a small demo fixture, which `scripts/make_demo_fixture.py` can
regenerate. CI (`.github/workflows/ci.yml`) runs the tests, builds the Docker
image, runs the tests inside it, and publishes the image from `main` only.
