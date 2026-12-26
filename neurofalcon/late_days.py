"""Why do the last two held-out days stay hard?

    python -m neurofalcon.late_days --register   # writes the time and hash of this file, before any run
    python -m neurofalcon.late_days --run        # results/late-days.json

The decoder is the one in daynorm.py: five GRUs averaged, each day rescaled on
20 s of its own spikes, scored on the second half of every run. What was known
when this was written: only its R² per day, 0.45 (30 Oct), 0.54 (18 Nov), 0.37
(19 Nov) and 0.27 (24 Nov). Early = the first two, late = the last two, and the
gap is the early mean minus the late mean, about 0.18.

Each cause gets one test, one prediction and one bar, fixed here first.

M  Less movement. R² = 1 - error / variance, so a day with little movement scores
   low even if the errors are the same size. Test: score each late day with the
   early days' mean variance in place of its own.
   Supported if the gap shrinks by at least half. Prediction: no, under a quarter.

C  Lost channels. A channel is lost on a day if it fires at least 0.5 Hz in the
   training week and less than a quarter of that on the day (first halves only).
   Test: silence each late day's lost channels on both early days, too.
   Supported if that costs the early days at least half the gap. The control is the same
   number of channels at random, 20 draws. Prediction: no, under half the gap.

T  Changed tuning. A channel's tuning is its correlation with the two finger
   velocities 100 ms later, from counts smoothed over 5 bins. A day's similarity is the
   correlation of its 96 x 2 tuning table with the training week's.
   Supported if both late days are below both early days and the means differ by at
   least 0.1. Prediction: yes. This one is a correlation, not an intervention.

L  Labels bring it back. If tuning moved but the signal is still there, retraining the input
   layer on the whole first half of a day, with labels, after rescaling, should help the
   late days. 300 steps at learning rate 0.001, as in recalibration.py.
   Supported if the late days gain at least half the gap. Prediction: no, under half.

S  Less signal. A new ridge decoder per day, trained and tested inside that day (5 blocks
   in time, each predicted from the other four), with every day cut to the shortest day's length.
   Supported if the late days score at least 0.1 below the early days. Prediction: yes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from neurofalcon import daynorm, gru, sessions
from neurofalcon import recalibration as rc
from neurofalcon.wiener import WienerFilter, lagged

ROOT = Path(__file__).resolve().parent.parent
OUT, LOG = ROOT / "results" / "late-days.json", ROOT / "results" / "late-days-registered.txt"
EARLY, LATE = ("20201030", "20201118"), ("20201119", "20201124")


def predictions(nets, runs, silence=()):
    """Averaged prediction and truth on the scored second halves of one day."""
    m, s = daynorm.stats(rc.take(rc.pool(runs), 20.0))
    p, t = [], []
    for r in runs:
        z = (r.spikes - m) / s
        z[:, list(silence)] = 0.0  # its own average, so it says nothing
        half = len(z) // 2
        keep = r.eval_mask[half:]
        p.append(np.mean([n.predict(z) for n in nets], 0)[half:][keep])
        t.append(r.velocity[half:][keep])
    return np.concatenate(p), np.concatenate(t)


def error_and_variance(p, t):
    return float(((p - t) ** 2).sum(1).mean()), float(((t - t.mean(0)) ** 2).sum(1).mean())


def r2(p, t):
    e, v = error_and_variance(p, t)
    return 1 - e / v


def rates(runs):
    return np.concatenate([r.spikes for r in runs]).mean(0) / rc.BIN_S


def lost(week, day):
    return np.flatnonzero((week >= 0.5) & (day < 0.25 * week))


def tuning(runs, smooth=5, lag=5):
    """96 x 2 correlations between smoothed counts and velocity `lag` bins later."""
    X, V = [], []
    for r in runs:
        c = np.cumsum(np.vstack([np.zeros((1, 96)), r.spikes.astype(float)]), 0)
        x = (c[smooth:] - c[:-smooth])[:-lag]           # x[i] covers bins i .. i+smooth-1
        v, keep = r.velocity[smooth - 1 + lag:], r.eval_mask[smooth - 1 + lag:]
        X.append(x[keep]); V.append(v[keep])
    X, V = np.concatenate(X), np.concatenate(V)
    X, V = X - X.mean(0), V - V.mean(0)
    sx, sv = X.std(0), V.std(0)
    return (X.T @ V / len(X)) / (np.where(sx == 0, 1, sx)[:, None] * sv)


def similarity(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def within_day(runs, bins, blocks=5):
    """R² of a ridge decoder predicted block by block from the rest of the same day."""
    z = np.concatenate([r.spikes for r in runs]).astype(float)
    sd = z.std(0); sd[sd == 0] = 1.0
    mu = z.mean(0)
    X = np.concatenate([lagged((r.spikes - mu) / sd, 10)[r.eval_mask] for r in runs])[:bins]
    y = np.concatenate([r.velocity[r.eval_mask] for r in runs])[:bins]
    out = np.zeros_like(y)
    for idx in np.array_split(np.arange(len(y)), blocks):
        rest = np.setdiff1d(np.arange(len(y)), idx)
        w = WienerFilter(alpha=None)
        coef, b = w._ridge(X[rest], y[rest], w._pick_alpha(X[rest], y[rest]))
        out[idx] = X[idx] @ coef + b
    return r2(out, y)


def retrained(net, runs, seed):
    m, s = daynorm.stats(rc.take(rc.pool(runs), 20.0))
    data = [daynorm.replace(r, spikes=((r.spikes - m) / s).astype(np.float32)) for r in rc.pool(runs)]
    new = gru.clone(net)
    return gru.train(new, data, params=new.inp.parameters(), steps=rc.ADAPT_STEPS, lr=1e-3, seed=seed).eval()


def verdicts(d):
    mean = lambda x, days: float(np.mean([x[k] for k in days]))
    gap = mean(d["r2"], EARLY) - mean(d["r2"], LATE)
    share = {"M": (mean(d["r2_early_variance"], LATE) - mean(d["r2"], LATE)) / gap,
             "C": (mean(d["r2"], EARLY) - float(np.mean([v for day in LATE for v in d["silenced"][day].values()]))) / gap,
             "L": (mean(d["r2_retrained"], LATE) - mean(d["r2"], LATE)) / gap}
    out = {k: {"share_of_gap": v, "supported": v >= 0.5} for k, v in share.items()}
    sim, sig = d["tuning_similarity"], d["within_day"]
    out["T"] = {"difference": mean(sim, EARLY) - mean(sim, LATE),
                "supported": max(sim[k] for k in LATE) < min(sim[k] for k in EARLY) and mean(sim, EARLY) - mean(sim, LATE) >= 0.1}
    out["S"] = {"difference": mean(sig, EARLY) - mean(sig, LATE), "supported": mean(sig, EARLY) - mean(sig, LATE) >= 0.1}
    return {"gap": gap, **{k: out[k] for k in "MCTLS"}}


def run(seeds=5):
    nets, week = daynorm.pretrained(seeds), sessions.load_split("held-in-calib")
    days = rc.by_day(sessions.load_split("held-out-calib"))
    week_rate, week_tuning = rates(week), tuning(week)
    d = {k: {} for k in ("r2", "error", "variance", "r2_early_variance", "lost", "silenced", "silenced_random", "tuning_similarity", "r2_retrained", "within_day", "seconds")}
    for k, runs in days.items():
        p, t = predictions(nets, runs)
        d["r2"][k], (d["error"][k], d["variance"][k]) = r2(p, t), error_and_variance(p, t)
        d["lost"][k] = lost(week_rate, rates(rc.pool(runs))).tolist()
        d["tuning_similarity"][k] = similarity(tuning(runs), week_tuning)
        d["seconds"][k] = sum(int(r.eval_mask.sum()) for r in runs) * rc.BIN_S
        print(k, round(d["r2"][k], 3), "lost", len(d["lost"][k]), "tuning", round(d["tuning_similarity"][k], 3), flush=True)
    v = np.mean([d["variance"][k] for k in EARLY])
    d["r2_early_variance"] = {k: 1 - d["error"][k] / v for k in days}
    rng, bins = np.random.default_rng(0), int(round(min(d["seconds"].values()) / rc.BIN_S))
    for k in LATE:
        n = len(d["lost"][k])
        d["silenced"][k] = {e: r2(*predictions(nets, days[e], d["lost"][k])) for e in EARLY}
        d["silenced_random"][k] = {e: [r2(*predictions(nets, days[e], rng.choice(96, n, replace=False))) for _ in range(20)] for e in EARLY} if n else {}
        print("silenced", k, d["silenced"][k], flush=True)
    for k, runs in days.items():
        d["within_day"][k] = within_day(runs, bins)
        d["r2_retrained"][k] = r2(*_retrained_predictions(nets, runs))
        print(k, "within day", round(d["within_day"][k], 3), "retrained", round(d["r2_retrained"][k], 3), flush=True)
    d["verdicts"] = verdicts(d)
    OUT.write_text(json.dumps(d, indent=2))
    print(json.dumps(d["verdicts"], indent=2))


def _retrained_predictions(nets, runs):
    return predictions([retrained(n, runs, i) for i, n in enumerate(nets)], runs)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--register", action="store_true"); a.add_argument("--run", action="store_true")
    a = a.parse_args()
    torch.set_num_threads(2)
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if a.register:
        with LOG.open("a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {digest}  neurofalcon/late_days.py\n")
    if a.run:
        if not LOG.exists() or digest not in LOG.read_text():
            raise SystemExit("Register this version first: --register")
        run()
