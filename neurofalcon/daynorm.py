"""Leaderboard decoder: GRUs trained to expect a new day, averaged over five seeds.

    python -m neurofalcon.daynorm train --seed 0     # one network, about 5 minutes; repeat for seeds 0 to 4
    python -m neurofalcon.daynorm score              # held-out days, same protocol as recalibration.py
    python -m neurofalcon.daynorm build              # submission/decoder-daynorm.pt

Three changes to gru.py, picked on held-in days only: train on the first held-in
days, renormalise on 20 s of spikes from the last two (2020-10-27 and 28), score there.

    renormalise at test time only (gru.py)      0.344   seed 0
    + z-score each training day on its own      0.350   mean of seeds 0 and 1, as below
    + silence a random 20% of channels          0.386
    + 128 hidden units, 800 steps               0.414
    + 30% dropout before the readout            0.422   <- chosen

No labels from the new day are used. Its spikes set the input mean and std, nothing else.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from neurofalcon import gru
from neurofalcon.sessions import Run

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "submission" / "decoder-daynorm.pt"
SEEDS, HIDDEN, STEPS, CHANNEL_DROP, HEAD_DROP = 5, 128, 800, 0.2, 0.3


class DayNet(gru.GRUNet):
    def __init__(self, n_hidden: int = HIDDEN):
        super().__init__(n_hidden=n_hidden)

    def forward(self, spikes, h=None):
        z = (spikes - self.x_mean) / self.x_std
        if self.training:  # the same channels stay silent for a whole window, like a lost electrode
            z = z * (torch.rand(z.shape[0], 1, z.shape[2]) > CHANNEL_DROP) / (1 - CHANNEL_DROP)
        y, h = self.gru(self.inp(z), h)
        if self.training:
            y = nn.functional.dropout(y, HEAD_DROP)
        return self.out(y), h


def stats(runs: Sequence[Run]) -> tuple[np.ndarray, np.ndarray]:
    x = np.concatenate([r.spikes for r in runs]).astype(np.float64)
    std = x.std(0)
    std[std == 0] = 1.0
    return x.mean(0).astype(np.float32), std.astype(np.float32)


def by_day(runs: Sequence[Run]) -> dict[str, list[Run]]:
    days: dict[str, list[Run]] = {}
    for r in sorted(runs, key=lambda r: r.key):
        days.setdefault(r.date, []).append(r)
    return days


def fit(runs: Sequence[Run], seed: int, steps: int = STEPS, n_hidden: int = HIDDEN) -> DayNet:
    torch.manual_seed(seed)
    net, data = DayNet(n_hidden), []
    for day in by_day(runs).values():
        m, s = stats(day)
        data += [replace(r, spikes=((r.spikes - m) / s).astype(np.float32)) for r in day]
    net.set_output_stats(np.concatenate([r.velocity[r.eval_mask] for r in data]))
    return gru.train(net, data, seed=seed, steps=steps)


class DayDecoder(gru.BCIDecoder):
    """Streams the average of several networks, with each file's own day statistics."""

    def __init__(self, nets: Sequence[DayNet], days: dict[str, tuple], batch_size: int = 1):
        super().__init__(task_config=gru.CONFIG, batch_size=batch_size)
        self.nets, self.days = [n.eval() for n in nets], {k: tuple(map(torch.as_tensor, v)) for k, v in days.items()}
        self.reset()

    def reset(self, dataset_tags=None):
        self.active = [self._stats(t) for t in dataset_tags or [None] * self.batch_size]
        self.h = [[None] * len(self.nets) for _ in self.active]

    def _stats(self, tag):
        if tag is None:
            return self.days["default"]
        return self.days.get(gru.CONFIG.hash_dataset(tag).split("_")[1], self.days["default"])

    @torch.no_grad()
    def predict(self, neural_observations: np.ndarray) -> np.ndarray:
        x, out = torch.as_tensor(neural_observations, dtype=torch.float32), []
        for i in range(x.shape[0]):
            j = min(i, len(self.active) - 1)
            z, total = ((x[i] - self.active[j][0]) / self.active[j][1])[None, None], 0.0
            for k, net in enumerate(self.nets):
                y, self.h[j][k] = net(z, self.h[j][k])
                total = total + net.to_velocity(y)[0, 0]
            out.append(total / len(self.nets))
        return torch.stack(out).numpy()

    def on_done(self, dones):
        pass  # M2 is scored continuously; trial ends don't reset state


def save(nets: Sequence[DayNet], days: dict[str, tuple], path: Path) -> None:
    torch.save(dict(nets=[n.state_dict() for n in nets], days={k: tuple(map(torch.as_tensor, v)) for k, v in days.items()}), path)


def load(path, batch_size: int = 1) -> DayDecoder:
    d, nets = torch.load(path, map_location="cpu"), []
    for state in d["nets"]:
        nets.append(DayNet(state["out.weight"].shape[1]))
        nets[-1].load_state_dict(state)
    return DayDecoder(nets, d["days"], batch_size)


def model_path(seed: int) -> Path:
    return ROOT / "models" / f"DayNet held-in seed {seed}.pt"


def pretrained(seeds: int = SEEDS) -> list[DayNet]:
    nets = []
    for s in range(seeds):
        nets.append(DayNet())
        nets[-1].load_state_dict(torch.load(model_path(s), map_location="cpu"))
        nets[-1].eval()
    return nets


def held_out_scores(nets: Sequence[DayNet], runs: Sequence[Run], seconds: float = 20.0) -> dict[str, float]:
    """R² per held-out day: statistics from the first `seconds` of the first halves, scored on the second halves."""
    from neurofalcon import recalibration as rc
    out = {}
    for day, rs in rc.by_day(runs).items():
        m, s = stats(rc.take(rc.pool(rs), seconds))
        out[day] = rc.day_r2(lambda x: np.mean([n.predict((x - m) / s) for n in nets], 0), rs)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="The leaderboard decoder.")
    p.add_argument("what", choices=["train", "score", "build"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args(argv)
    torch.set_num_threads(args.threads)
    from neurofalcon import sessions
    if args.what == "train":
        net = fit(sessions.load_split("held-in-calib"), args.seed)
        torch.save(net.state_dict(), model_path(args.seed))
        print("saved", model_path(args.seed).name)
        return
    nets, held_out = pretrained(), sessions.load_split("held-out-calib")
    if args.what == "score":
        each = [held_out_scores([n], held_out) for n in nets]
        both = held_out_scores(nets, held_out)
        mean = [float(np.mean(list(e.values()))) for e in each]
        res = dict(protocol="as recalibration.json: 20 s of unlabelled spikes, scored on the second half of every run", per_seed=each,
                   single=dict(mean=float(np.mean(mean)), std_over_seeds=float(np.std(mean))), averaged=dict(mean=float(np.mean(list(both.values()))), per_day=both))
        (ROOT / "results" / "daynorm.json").write_text(json.dumps(res, indent=2))
        print(json.dumps({k: res[k] for k in ("single", "averaged")}, indent=2))
        return
    days = {d: stats(rs) for d, rs in by_day(sessions.load_split("held-in-calib") + held_out).items()}
    days["default"] = tuple(np.mean([v[i] for v in days.values()], 0) for i in (0, 1))  # only for a date we have never seen
    save(nets, days, OUT)
    print("saved", OUT.name, "with days", ", ".join(sorted(days)))


if __name__ == "__main__":
    main()
