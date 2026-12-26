<!-- ProjectForge explainer at 1d1f9f1 -->
# How Neuro_falcon was built

Neuro_falcon decodes a monkey's finger velocity from motor-cortex spike counts on the FALCON M2 benchmark, and measures how a decoder trained on early days holds up on later days. It is for someone studying brain-computer interface decoders who wants to know how much new-day data a decoder needs to recover. The key idea is to let the official FALCON harness do all loading, streaming and scoring, so local numbers mean the same thing as leaderboard numbers. Then compare, on equal terms, which parts of a pretrained GRU should change on a new day. The answer was that re-normalising the inputs with a few seconds of unlabelled spikes beat every labelled method tried.

## Build history

```mermaid
flowchart TD
    idea["Idea: 3-day FALCON plan, nothing built yet"]
    d1["Decisions: plumbing + stubs, start now, local git only, data into ./data"]
    m1["Day 1 plumbing, 2026-10-08"]
    d2["Decision: write GRU, recal, ablation, packaging, quieter output"]
    m2["Baseline refresh, 2026-10-10"]
    m3["GRU, recalibration, ablation, EvalAI packaging, 2026-10-10"]
    d3["Decision: writeup, renorm + readout, more seeds, Docker build"]
    m4["Renorm + readout, 5 seeds, writeup, 2026-10-10"]
    m5["Brief kept out of repo, 2026-10-20"]
    m6["Spec update + shared shortcuts, 2026-11-09"]
    idea --> d1 --> m1 --> d2 --> m2 --> m3 --> d3 --> m4 --> m5 --> m6
```

- **Day 1 plumbing, 2026-10-08** (2 commits): slim M2 download, harness-faithful scoring, zero-shot Wiener baseline, and stubs for the rest, as the "plumbing + stubs" scope decision asked. Also git-ignored the egg-info.
- **Baseline refresh, 2026-10-10**: the baseline was re-run. Only the latency changed; R² stayed the same.
- **GRU, recalibration, ablation, packaging, 2026-10-10**: the author asked for the GRU, the recalibration curve, the ablation, quieter output and leaderboard packaging, so all of Days 2 and 3 landed in one commit.
- **Renorm + readout, 5 seeds, writeup, 2026-10-10** (2 commits): the follow-up choices. A combined "renorm + readout" method was added, seeds went from 3 to 5, the docs were updated to the 5-seed numbers, and the one-page `docs/Writeup.md` was added. The Docker build was also chosen, but `docs/SYSTEM-DESIGN.md` records that the image was not built, because the disk was too full and Docker wasn't running.
- **Brief kept out of repo, 2026-10-20** (2 commits): the brief was removed from version control, and the doc links to it were dropped.
- **Spec update + shared shortcuts, 2026-11-09**: the spec was brought up to the current meta doc, and `Shortcuts.md` was added.

## Code map

```mermaid
flowchart TD
    dandi["DANDI archive"]
    dl["Slim downloader"]
    data["Slim NWB files"]
    ses["Run loader"]
    harn["FALCON harness"]
    wf["Wiener filter"]
    gru["GRU decoder"]
    models["Pretrained seeds"]
    sc["Scorer"]
    base["Baseline script"]
    rec["Recalibration curve"]
    abl["Ablation table"]
    sub["Submission builder"]
    run["Runfile and Docker image"]
    dandi --> dl --> data --> ses
    harn --> ses
    ses --> wf
    ses --> gru --> models
    wf --> base
    base --> sc
    gru --> sc
    sc --> harn
    models --> rec
    wf --> rec
    rec --> abl
    models --> sub --> run --> harn
```

| Part | File | What it does |
|---|---|---|
| Slim downloader | `neurofalcon/download.py` | Lists dandiset 000953, streams each file over HTTP, drops the raw voltage, and writes a self-contained copy. |
| Run loader | `neurofalcon/sessions.py` | Wraps the harness's `load_nwb` into `Run` objects (spikes, velocity, trial starts, eval mask) and finds files by split. |
| Wiener filter | `neurofalcon/wiener.py` | Ridge regression on 10 lagged bins, plus `WienerDecoder`, which streams one bin at a time through the harness. |
| GRU decoder | `neurofalcon/gru.py` | `GRUNet` (z-score → 96→32 → GRU 64 → 64→2), window training on any subset of weights, and the per-day `GRUDecoder`. |
| Pretrained seeds | `models/GRU held-in seed {0..4}.pt` | Saved held-in GRUs, so results reproduce without retraining. |
| Scorer | `neurofalcon/scoring.py` | `score()` runs the harness's `predict_files` and R² per day; `minival()` runs the harness's official local evaluation. |
| Baseline script | `neurofalcon/baseline.py` | Day 1 entry point: fits the Wiener filter, scores it, and writes `results/baseline.json` and a bar chart. |
| Recalibration curve | `neurofalcon/recalibration.py` | For each seed, held-out day, budget and method, adapts the GRU and scores the day's held-back half. |
| Ablation table | `neurofalcon/ablation.py` | Turns `results/recalibration.json` into `results/Ablation.md`. |
| Submission builder | `neurofalcon/submission.py` | Builds `submission/decoder.pt`: a default network plus one recalibrated network per held-out day. |
| Runfile and Docker image | `submission/decode.py`, `submission/Dockerfile` | Loads `decoder-daynorm.pt` and runs `FalconEvaluator.evaluate`, locally or inside the EvalAI image. |
| Tests | `tests/test_*.py` | 21 tests: data presence and shapes, lag causality, streaming matches batch, per-day network choice, budget and test-half separation. |

## Concepts

```mermaid
flowchart TD
    nwb["NWB on HDF5"]
    rr["Remote range reads"]
    bins["Spike-count bins"]
    z["Z-scoring"]
    lag["Lagged features"]
    ridge["Ridge regression"]
    wien["Wiener filter"]
    gru["Gated recurrent unit"]
    win["Window training with burn-in"]
    harn["FALCON harness interface"]
    stream["Causal streaming decoding"]
    r2["Variance-weighted R2 per day"]
    drift["Day-to-day drift"]
    recal["Recalibration by parameter subset"]
    renorm["Renorm"]
    nwb --> rr
    nwb --> bins --> z
    z --> lag --> wien
    ridge --> wien
    z --> gru --> win
    harn --> stream
    wien --> stream
    gru --> stream
    harn --> r2
    drift --> recal
    gru --> recal
    r2 --> recal
    z --> renorm
    recal --> renorm
```

**NWB on HDF5** — NWB (Neurodata Without Borders) is a standard schema for neuroscience recordings, stored inside HDF5, a binary file format that holds named arrays in a tree. Each M2 file holds sorted spike times, finger velocity, an evaluation mask, trials and the raw 30 kHz voltage (`acquisition/fullband`). The project needs this because the harness reads only some of those fields, and the voltage is about 96% of the bytes. The docstring in `neurofalcon/download.py` puts the slim set at ~100 MB, and `docs/SYSTEM-DESIGN.md` records 21 MB against 15.9 GB on DANDI. Lives in `neurofalcon/download.py`.

**Remote range reads** — `remfile.File(url)` gives h5py a file-like object that fetches only the byte ranges it is asked for over HTTP. So `slim_copy` can open a 2+ GB file, pop `fullband`, and export the rest without downloading the voltage. `link_data=False` makes the export copy the bytes instead of writing links back to the remote file. `tests/test_data.py::test_slim_files_are_self_contained` checks this. Lives in `neurofalcon/download.py`.

**Spike-count bins** — The harness turns spike times into counts per channel per 20 ms bin, giving a `(T, 96)` array next to a `(T, 2)` velocity array (index finger and middle-ring-small group). `eval_mask` marks which bins are scored. Every model in this repo works on these bins. Lives in `neurofalcon/sessions.py` (`Run`, `load`).

**Z-scoring** — Subtract each channel's mean count and divide by its standard deviation (std), so all 96 channels share one scale. A std of 0 is set to 1. The statistics come from held-in data, so "zero-shot" means none are recomputed on a new day. Lives in `WienerFilter.fit`/`_z` (`neurofalcon/wiener.py`) and `GRUNet.set_input_stats`/`forward` (`neurofalcon/gru.py`), where they are stored as buffers.

**Lagged features** — To let a linear model see the recent past, `lagged` stacks the last `history` bins side by side: column block $k$ holds $z_{t-k}$. Before the run starts the lags are zero, which equals the held-in mean after z-scoring. It is causal: no future bin enters. Lives in `neurofalcon/wiener.py::lagged`. Tests: `test_lagged_is_causal_and_zero_padded`, `test_prediction_ignores_future_bins`.

**Ridge regression** — Least squares with a penalty $\alpha\lVert W\rVert^2$ that shrinks the weights. With 960 inputs (10 lags × 96 channels) and only a few seconds of data during recalibration, it keeps the fit from blowing up. The data is centred first, so the intercept is not penalised:

$$W = (X_c^\top X_c + \alpha I)^{-1} X_c^\top (y - \bar y), \qquad b = \bar y - \bar x\, W$$

$\alpha$ is fixed at 100 on held-in data, where 1 to 1e4 changed R² by under 0.002. With `alpha=None` it is picked from 13 values between 1 and 1e6 on a time-ordered 80/20 split. Lives in `WienerFilter._ridge` and `_pick_alpha` (`neurofalcon/wiener.py`).

**Wiener filter** — The classical brain-computer interface decoder: a linear map from recent spike history to velocity, $v_t = b + \sum_{k=0}^{9} W_k s_{t-k}$. Here it is fit with ridge on the masked bins. It is the Day 1 baseline and the "Wiener refit" reference in the ablation. Lives in `neurofalcon/wiener.py::WienerFilter`.

**Gated recurrent unit** — A GRU is a recurrent network: it keeps a hidden state $h_t$ that it updates each bin, so it can integrate over time without a fixed lag window. PyTorch's `nn.GRU` computes, with input $u_t$:

$$r_t = \sigma(W_r u_t + U_r h_{t-1} + b_r),\quad g_t = \sigma(W_g u_t + U_g h_{t-1} + b_g)$$
$$n_t = \tanh(W_n u_t + b_n + r_t \odot (U_n h_{t-1} + b_{hn})),\quad h_t = (1-g_t)\odot n_t + g_t \odot h_{t-1}$$

Here $r$ is the reset gate, $g$ the update gate, and $\sigma$ the logistic function. In this repo $u_t = A z_t + a$ (96→32, called `inp`), $h_t$ has 64 units (`gru`), and velocity is $(B h_t + b)\cdot\text{vel\_std} + \text{vel\_mean}$ (`out`). The split into named parts is what lets recalibration choose what to update. Size and steps were picked on a held-in 80/20 split: 64 units with 600 steps scored 0.555, against 0.30 for the Wiener filter. Lives in `neurofalcon/gru.py::GRUNet`.

**Window training with burn-in** — Training draws 32 random 100-bin (2 s) windows per step, weighted by run length. Each window starts from a zero hidden state, which the real stream never does. So the first `burn_in` bins (25, or a quarter of the window if that is smaller) are left out of the loss. The loss is mean squared error in standardised velocity units on `eval_mask` bins. Optimiser: AdamW with weight decay 1e-4, cosine learning-rate decay, gradient clipping at 1.0. Lives in `neurofalcon/gru.py::_windows` and `train`.

**FALCON harness interface** — `falcon_challenge` (pinned to one commit in `pyproject.toml`) defines `BCIDecoder` with `reset`, `predict` (one bin in, one velocity out) and `on_done`, and `FalconEvaluator`, which loads files, streams them and scores them. Using it rather than re-implementing it is the core design choice. Lives in `neurofalcon/sessions.py`, `neurofalcon/scoring.py`, and the `WienerDecoder`/`GRUDecoder` classes.

**Causal streaming decoding** — On the leaderboard, a decoder sees one bin at a time and must answer before the next one arrives. `WienerDecoder.predict` keeps a rolling buffer of the last 10 z-scored bins. `GRUDecoder.predict` carries one hidden state per batch slot. Both ignore trial ends (`on_done` does nothing), because M2 is scored continuously. The offline `predict` methods used in recalibration must give the same output as streaming. `test_streaming_matches_batch` in `tests/test_wiener.py` and `tests/test_gru.py` checks this.

**Variance-weighted R² per day** — R² is the fraction of velocity variance the decoder explains. "Variance-weighted" pools the two outputs, so the output with more variance counts more:

$$R^2 = 1 - \frac{\sum_j \sum_t (y_{tj} - \hat y_{tj})^2}{\sum_j \sum_t (y_{tj} - \bar y_j)^2}$$

The harness computes it per recording day (runs pooled, masked bins only), then reports mean and std across days. It can go negative when a decoder is worse than predicting the mean. Lives in `neurofalcon/scoring.py::score` (via `compute_metrics_regression`, plus sklearn's `r2_score` for per-day values) and `neurofalcon/recalibration.py::day_r2`.

**Day-to-day drift** — Recorded neurons change between days: electrodes shift and firing rates change. A decoder fit on 19–28 Oct 2020 therefore loses accuracy later. Zero-shot, the Wiener filter falls to 0.01 and the GRU to 0.16 ± 0.02 (`docs/Writeup.md`, `results/baseline.json`). Measuring and undoing this drift is the project's question.

**Recalibration by parameter subset** — Adapt a pretrained decoder with a small budget of new-day data, and change only some of its weights. `adapt` clones the base GRU and trains `inp`, `out`, or all parameters for 300 steps at learning rate 1e-3. It also has two references: `scratch`, a fresh GRU trained on the budget alone, and `Wiener refit`. Budgets are 2.5, 5, 10 and 20 s. They come from the first half of each run, in time order, and scoring uses only the second halves (`take`, `pool`, `day_r2`). Lives in `neurofalcon/recalibration.py`. Tests in `tests/test_recalibration.py` check that the budget and test halves never overlap.

**Renorm** — The cheapest recalibration: recompute the z-score mean and std from the budget's spikes, and change no weights. It needs no labels. It was the best method at every budget: 0.28 at 2.5 s against 0.18 zero-shot on the same test halves (`docs/Writeup.md`). "Renorm + readout" does renorm, then fine-tunes `out`. Lives in `neurofalcon/recalibration.py::adapt` (`net.set_input_stats`) and `neurofalcon/submission.py::build`.

## One input, start to finish

The input is one held-out recording day, 30 Oct 2020 (harness keys like `Run1_20201030`), run through the renorm recalibration with GRU seed 0 and a 2.5 s budget.

1. **Download.** `neurofalcon/download.py::main` lists the dandiset's assets with `list_assets` and keeps the `held-out-calib` paths. `slim_copy` opens each file through `remfile`, pops `acquisition/fullband`, and exports it to `data/000953/sub-MonkeyN-held-out-calib/<file>.nwb`. That path comes from `local_path`.
2. **Load.** `neurofalcon/recalibration.py::main` calls `sessions.load_split("held-out-calib")`. `neurofalcon/sessions.py::files` finds the `.nwb` files and skips `.partial.nwb`. `load` calls the harness's `load_nwb(path, FalconTask.m2)` to get spikes `(T, 96)`, velocity `(T, 2)`, `trial_change` and `eval_mask`, and gets the key from `CONFIG.hash_dataset(path.stem)`.
3. **Get the pretrained model.** `neurofalcon/gru.py::pretrained` sees `models/GRU held-in seed 0.pt` and calls `load`, which rebuilds a `GRUNet` from the saved state dict. That includes the held-in `x_mean`/`x_std` buffers.
4. **Group by day.** `neurofalcon/recalibration.py::recalibration_curve` calls `by_day`, which groups runs by `Run.date` (the part of the key after `_`). This gives the runs for `20201030`.
5. **Zero-shot row.** `add(seed, "20201030", "zero-shot", 0.0, ...)` scores `base.predict` with `day_r2`. `GRUNet.predict` runs each whole run from a zero hidden state. `day_r2` keeps only second-half bins where `eval_mask` is true, and computes variance-weighted R² over all of the day's runs pooled.
6. **Build the budget.** `pool` cuts each run to its first half with `_slice`. `take(pool, 2.5)` takes the first `round(2.5 / 0.02) = 125` bins in time order, across runs if needed.
7. **Adapt.** `adapt("renorm", base, data, 0)` deep-copies the base with `gru.clone`, then calls `GRUNet.set_input_stats` on the 125 bins' spike counts. That replaces `x_mean` and `x_std`. Velocity is never read and no weight changes. It returns `net.predict`.
8. **Score.** `day_r2` runs the renormed net over each whole run, so the test half sees the same earlier context it would when streamed, and scores the second halves. The row `{seed: 0, day: "20201030", method: "renorm", budget_s: 2.5, r2: ...}` is added. `on_row` then calls `save`, which rewrites `results/recalibration.json` so an interrupted run can resume.
9. **Summarise.** `summarise` averages R² over the 4 days for each seed, then takes mean ± std over seeds for each (method, budget). `chart` draws `results/Recalibration Curve.png`.
10. **Tabulate.** `neurofalcon/ablation.py::run_ablation` reads that summary, and `main` writes `results/Ablation.md`. The writeup reports this day at 0.44 zero-shot and 0.45 after renorm.
11. **Ship (separate path).** `neurofalcon/submission.py::build` makes a network for `20201030` from all of that day's calibration runs and saves it next to `default` in `submission/decoder.pt`. In `submission/decode.py`, `GRUDecoder._net_for` maps each eval file's tag to its date and picks that network, falling back to `default`. Note: the code's `--method` default is `full`, while `docs/SYSTEM-DESIGN.md` says the submission uses renorm. Pass `--method renorm` to match the docs.

## Where this came from

Written from the spec, the author's decisions, the git history and the code as of commit 1d1f9f1.
