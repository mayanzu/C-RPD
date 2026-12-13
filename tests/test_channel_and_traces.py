"""Unit tests for 3GPP TR 38.901 InF channels, traces, and MobileNetV3 split profiles."""

import numpy as np

from crpd.channel_3gpp_inf import CorrelatedChannelModel, inf_los_probability, inf_path_loss_db
from crpd.config import ChannelConfig, PhysicalConfig
from crpd.traces import get_split_profile, load_arrival_trace, load_topology


def test_inf_los_probability_monotonic():
    p_near = inf_los_probability(2.0, clutter_density=0.4, clutter_size_m=2.0)
    p_far = inf_los_probability(20.0, clutter_density=0.4, clutter_size_m=2.0)
    assert 0.0 < p_far < p_near < 1.0


def test_inf_dl_nlos_exceeds_sl_los():
    d = np.array([5.0, 15.0, 30.0])
    pl_sl_los = inf_path_loss_db(d, 5.8, "3gpp_inf_sl", is_los=True)
    pl_dl_nlos = inf_path_loss_db(d, 5.8, "3gpp_inf_dl", is_los=False)
    assert np.all(pl_dl_nlos > pl_sl_los)


def test_correlated_channel_shapes_and_positivity():
    phys = PhysicalConfig()
    chan = ChannelConfig(model="3gpp_inf_sl", ar1_rho=0.9)
    _, _, dists = load_topology("grid", cells=4, users=16, cell_spacing_m=12.0, mean_distance_m=3.5, rng=1)
    model = CorrelatedChannelModel(phys, chan, dists, rng=2)
    ul1, dl1 = model.step_fading()
    ul2, dl2 = model.step_fading()
    assert ul1.shape == (16, 4)
    assert dl2.shape == (16, 4)
    assert np.all(ul1 > 0.0) and np.all(dl1 > 0.0)
    assert np.corrcoef(ul1.ravel(), ul2.ravel())[0, 1] > 0.3


def test_traces_and_mobilenetv3_profile():
    rng = np.random.default_rng(10)
    arr_p = load_arrival_trace("poisson", 20, 50, rng, arrival_rate=0.5)
    arr_b = load_arrival_trace("bursty_synthetic", 20, 50, rng, arrival_rate=0.5)
    assert arr_p.shape == (50, 20)
    assert arr_b.shape == (50, 20)

    small = get_split_profile("mobilenetv3_small")
    large = get_split_profile("mobilenetv3_large")
    assert small[-1].local_madds == 56.0e6
    assert large[-1].local_madds == 219.0e6
    assert small[-1].utility_acc == 0.674
    assert large[-1].utility_acc == 0.752
