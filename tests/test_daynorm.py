from pathlib import Path

import numpy as np
import torch

from neurofalcon import daynorm
from tests.test_wiener import synthetic_run

DAY = Path("sub-MonkeyN-held-out-calib_ses-2020-10-30-Run1_behavior+ecephys.nwb")


def nets(run, n=2):
    out = []
    for s in range(n):
        torch.manual_seed(s)
        out.append(daynorm.DayNet(16).eval())
        out[-1].set_output_stats(run.velocity)
    return out


def test_streaming_matches_the_average_of_whole_runs():
    run = synthetic_run(T=120)
    ns, (m, s) = nets(run), daynorm.stats([run])
    dec = daynorm.DayDecoder(ns, {"default": (m, s)})
    dec.reset()
    stream = np.stack([dec.predict(x[None])[0] for x in run.spikes])
    assert np.allclose(stream, np.mean([n.predict((run.spikes - m) / s) for n in ns], 0), atol=1e-4)


def test_saved_decoder_uses_the_day_of_the_file(tmp_path):
    run = synthetic_run(T=30)
    m, s = daynorm.stats([run])
    daynorm.save(nets(run), {"default": (m, s), "20201030": (m + 1, s)}, tmp_path / "d.pt")
    dec = daynorm.load(tmp_path / "d.pt")
    first = dec.predict(run.spikes[:1])
    dec.reset([DAY])
    assert torch.allclose(dec.active[0][0], torch.as_tensor(m + 1))
    assert not np.allclose(dec.predict(run.spikes[:1]), first)
    dec.reset()
    assert np.allclose(dec.predict(run.spikes[:1]), first)


def test_dropout_is_off_after_training():
    run = synthetic_run(T=200)
    net = daynorm.fit([run], seed=0, steps=2, n_hidden=16)
    assert np.allclose(net.predict(run.spikes), net.predict(run.spikes))
