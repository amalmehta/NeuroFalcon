# Setup, Run and Use

## Setup

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11. Python 3.11 is pinned because torch 2.2.2, the last Intel-Mac wheel the harness can use, needs numpy 1.x.

```bash
uv venv -p 3.11 .venv
uv pip install -p .venv/bin/python -e ".[dev]"
```

## Get the data (about 2 minutes, 21 MB)

```bash
.venv/bin/python -m neurofalcon.download
```

This streams all 20 M2 files from DANDI and keeps everything except the raw 30 kHz voltage, which the harness never reads. It skips files you already have, so it's safe to re-run. Use `--splits held-out-calib` to fetch one split only.

## Run the day-1 baseline (about 2 minutes)

```bash
.venv/bin/python -m neurofalcon.baseline
```

It fits the Wiener filter on the 7 held-in runs and scores it twice:

- **minival**: the harness's official local evaluation (`FalconEvaluator.evaluate`). Held-in days only, and each file is about 3 s, so the number is noisy.
- **zero-shot held-out**: the 6 labelled held-out calibration runs, streamed through the harness and scored with its R² metric. This is the local stand-in for the leaderboard's held-out number.

The output goes to `results/baseline.json` and `results/Zero-Shot Wiener by Day.png`. Use `--history N` to change the lag window.

## Test

```bash
.venv/bin/python -m pytest -q
```

The data tests skip until the download has run.

## Day 2: GRU decoder (about 5 minutes)

```bash
.venv/bin/python -m neurofalcon.gru
```

This pretrains 5 seeds on the held-in runs, saves them to `models/`, and scores each one the same way as the baseline. The output goes to `results/gru.json`. Saved models are reused; add `--retrain` to train again.

## Day 2: Recalibration curve (about 3 hours on a busy laptop CPU)

```bash
.venv/bin/python -m neurofalcon.recalibration
```

For each held-out day it adapts the pretrained GRUs on 2.5, 5, 10 and 20 s of that day's labelled data and scores R² on the half of each run it never adapted on. It checkpoints after every result, and re-running it only computes missing ones (`--fresh` recomputes everything). The output goes to `results/recalibration.json` and `results/Recalibration Curve.png`.

## Day 3: Ablation (seconds)

```bash
.venv/bin/python -m neurofalcon.ablation
```

This turns the recalibration results into a table of which part of the model has to change: nothing, input statistics only, input layer, readout, all weights, or no pretraining. The output goes to `results/Ablation.md`.

## Score any decoder

```python
from neurofalcon import scoring, sessions
scoring.score(my_decoder, sessions.files("held-out-calib"))   # zero-shot, harness metric
scoring.minival(my_decoder)                                     # official local evaluation
```

`my_decoder` is anything that implements the harness's `BCIDecoder` (see `wiener.WienerDecoder` and `gru.GRUDecoder`).

## Leaderboard submission

The decoder is five GRUs averaged, trained to expect a new day ([daynorm.py](../neurofalcon/daynorm.py)). It uses no labels from the new day, only the mean and spread of each channel.

**Build and check it here**

1. Train the five networks (about 5 minutes each), then build the model file:
   ```bash
   for s in 0 1 2 3 4; do .venv/bin/python -m neurofalcon.daynorm train --seed $s; done
   .venv/bin/python -m neurofalcon.daynorm build
   ```
2. Build the image. Docker must be running. It comes to 1.7 GB:
   ```bash
   docker build --platform linux/amd64 -f submission/Dockerfile.slim -t neurofalcon-m2 .
   ```
3. Run it on the practice files with the network off, as the benchmark does:
   ```bash
   docker run --rm --network none -v "$PWD/data:/dataset/evaluation_data:ro" -e EVALUATION_LOC=local -e PHASE=minival neurofalcon-m2
   ```

**Submit it, from your own account**

4. Make an account at [eval.ai](https://eval.ai), open the [FALCON challenge](https://eval.ai/web/challenges/challenge-page/2319/overview), create a team and join.
5. Install EvalAI's command line tool in its own environment, and give it the token from your EvalAI profile page:
   ```bash
   python3 -m venv ~/.evalai-venv && ~/.evalai-venv/bin/pip install evalai
   ~/.evalai-venv/bin/evalai set_token <your token>
   ```
6. Practice phase first (10 a day, 50 in all). `--private` keeps it off the leaderboard:
   ```bash
   ~/.evalai-venv/bin/evalai push neurofalcon-m2:latest --phase few-shot-minival-2319 --private
   ```
7. If that finishes with a score, send the real one (6 a day, 100 in all):
   ```bash
   ~/.evalai-venv/bin/evalai push neurofalcon-m2:latest --phase few-shot-test-2319 --private
   ```
   Make it public from "My submissions" when you like the number.

## Why the late days stay hard

```bash
.venv/bin/python -m neurofalcon.late_days --run     # results/late-days.json
```

Five possible causes, each with a prediction registered first; two of the five were right. Less movement explains 13% of the drop and lost channels 20%. Tuning and within-day signal don't differ between early and late days. Retraining the input layer with half a day of labels (25 to 53 s) recovers 60% of the late days' loss, but helps the early days too: R² goes from 0.41 to 0.49, and the gap from 0.18 to 0.12.
