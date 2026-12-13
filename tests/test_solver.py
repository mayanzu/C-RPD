"""Unit tests for single-user RF-breakpoint solver, discrete DVFS, multi-user solver, and SafeProjectionLayer."""

import numpy as np
import torch

from crpd.config import PhysicalConfig
from crpd.solver import SafeProjectionLayer, service_limits, solve_cell_coupled, solve_single_user, uplink_rate


def test_single_user_zero_violation_and_discrete_dvfs():
    for dvfs in (None, (375e6, 750e6, 1.125e9, 1.5e9)):
        cfg = PhysicalConfig(static_power_w=0.002, discrete_dvfs_hz=dvfs)
        rng = np.random.default_rng(123)
        bits = rng.uniform(1500.0, 6000.0, 40)
        true_b = rng.uniform(20e-6, 150e-6, 40)
        est_b = true_b + rng.uniform(-5e-6, 5e-6, 40)
        ch = rng.uniform(1e-7, 2e-6, 40)
        tx = np.full(40, 0.025)

        alloc = solve_single_user(cfg, bits, est_b, tx, ch, margin_j=5e-6, objective="weighted", weight=20.0)
        r = uplink_rate(cfg.bandwidth_hz, tx, ch, cfg.noise_w)
        e_dev = (
            cfg.capacitance * cfg.cycles_per_bit * alloc.local_bits * (alloc.frequency_hz**2)
            + (tx / r) * alloc.remote_bits
            + np.where(alloc.admitted_bits > 0, cfg.static_power_w * cfg.deadline_s, 0.0)
        )
        t_loc = np.where(alloc.local_bits > 0, cfg.cycles_per_bit * alloc.local_bits / np.maximum(alloc.frequency_hz, 1.0), 0.0)
        t_rem = np.where(alloc.remote_bits > 0, alloc.remote_bits / r + cfg.cycles_per_bit * alloc.remote_bits / cfg.server_hz, 0.0)

        assert np.all(e_dev <= true_b + 1e-12)
        assert np.all(np.maximum(t_loc, t_rem) <= cfg.deadline_s + 1e-10)
        if dvfs is not None:
            allowed = set(dvfs) | {0.0}
            assert all(float(f) in allowed for f in alloc.frequency_hz)


def test_multiuser_coupled_resource_caps_and_zero_violation():
    cfg = PhysicalConfig(static_power_w=0.001)
    bits = np.array([3000.0, 4500.0, 2000.0, 5000.0])
    true_b = np.array([70e-6, 95e-6, 45e-6, 120e-6])
    est_b = true_b + np.array([3e-6, -2e-6, 4e-6, -1e-6])
    ch = np.array([5e-7, 8e-7, 3e-7, 1e-6])
    tx = np.full(4, 0.025)
    weights = np.array([50.0, 10.0, 150.0, 5.0])

    alloc = solve_cell_coupled(cfg, bits, est_b, tx, ch, margin_j=np.full(4, 5e-6), weights=weights)
    assert alloc.bandwidth_hz.sum() <= cfg.bandwidth_hz + 1e-6
    assert alloc.server_hz.sum() <= cfg.server_hz + 1e-3

    r = uplink_rate(alloc.bandwidth_hz, tx, ch, cfg.noise_w, bandwidth_total_hz=cfg.bandwidth_hz)
    e_dev = (
        cfg.capacitance * cfg.cycles_per_bit * alloc.local_bits * (alloc.frequency_hz**2)
        + (tx / r) * alloc.remote_bits
        + cfg.static_power_w * cfg.deadline_s
    )
    assert np.all(e_dev <= true_b + 1e-12)


def test_safe_projection_layer_backward():
    cfg = PhysicalConfig()
    layer = SafeProjectionLayer(cfg)
    w = torch.tensor([10.0, 25.0], dtype=torch.float32, requires_grad=True)
    bw_l = torch.tensor([0.2, -0.2], dtype=torch.float32, requires_grad=True)
    cpu_l = torch.tensor([0.0, 0.0], dtype=torch.float32, requires_grad=True)
    p_tx = torch.tensor([0.025, 0.025], dtype=torch.float32, requires_grad=True)

    x, y, f = layer(
        w, bw_l, cpu_l, p_tx,
        np.array([4000.0, 4000.0]),
        np.array([80e-6, 80e-6]),
        np.array([6e-7, 6e-7]),
        np.array([5e-6, 5e-6]),
        np.array([1.0, 1.0]),
    )
    loss = -(x + y).sum()
    loss.backward()
    assert w.grad is not None and torch.all(torch.isfinite(w.grad))
    assert bw_l.grad is not None and torch.all(torch.isfinite(bw_l.grad))
    assert f.shape == (2,)
