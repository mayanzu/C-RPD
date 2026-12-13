"""3GPP TR 38.901 Indoor Factory (InF) and correlated fading channel models."""

from __future__ import annotations

import numpy as np

from crpd.config import ChannelConfig, PhysicalConfig

_INF_SHADOW_STD = {
    "3gpp_inf_sl": (4.3, 5.7),
    "3gpp_inf_dl": (4.3, 7.2),
    "3gpp_inf_sh": (5.9, 5.9),
    "3gpp_inf_dh": (4.0, 4.0),
}


def inf_los_probability(
    d_2d_m: np.ndarray | float,
    clutter_density: float = 0.4,
    clutter_size_m: float = 2.0,
) -> np.ndarray:
    """3GPP TR 38.901 Table 7.2-4 LoS probability for Indoor Factory (InF)."""
    d = np.maximum(np.asarray(d_2d_m, dtype=np.float64), 0.0)
    r = float(np.clip(clutter_density, 1e-4, 0.9999))
    k_s = -float(clutter_size_m) / np.log(1.0 - r)
    return np.exp(-d / max(k_s, 1e-6))


def inf_path_loss_db(
    d_3d_m: np.ndarray | float,
    fc_ghz: float,
    subscenario: str = "3gpp_inf_sl",
    is_los: np.ndarray | bool = True,
) -> np.ndarray:
    """3GPP TR 38.901 Table 7.4.1-1 Indoor Factory (InF) path loss in dB."""
    d = np.clip(np.asarray(d_3d_m, dtype=np.float64), 1.0, 600.0)
    fc = max(float(fc_ghz), 0.5)
    log_d = np.log10(d)
    log_f = np.log10(fc)

    pl_los_sl = 31.84 + 21.50 * log_d + 19.00 * log_f
    pl_nlos_sl = np.maximum(33.0 + 25.50 * log_d + 20.0 * log_f, pl_los_sl)

    if subscenario == "3gpp_inf_sl":
        pl_los, pl_nlos = pl_los_sl, pl_nlos_sl
    elif subscenario == "3gpp_inf_dl":
        pl_los = pl_los_sl
        pl_nlos_raw = 18.6 + 35.70 * log_d + 20.0 * log_f
        pl_nlos = np.maximum(pl_nlos_raw, np.maximum(pl_los, pl_nlos_sl))
    elif subscenario == "3gpp_inf_sh":
        pl_los = 32.4 + 23.00 * log_d + 20.0 * log_f
        pl_nlos = np.maximum(pl_nlos_sl, pl_los)
    elif subscenario == "3gpp_inf_dh":
        pl_los = 33.63 + 21.90 * log_d + 20.0 * log_f
        pl_nlos = np.maximum(pl_nlos_sl, pl_los)
    else:
        raise ValueError(f"Unknown 3GPP InF subscenario: {subscenario}")

    return np.where(np.asarray(is_los, dtype=bool), pl_los, pl_nlos)


class CorrelatedChannelModel:
    """Temporally correlated multi-cell UL/DL channel generator."""

    def __init__(
        self,
        phys_cfg: PhysicalConfig,
        chan_cfg: ChannelConfig,
        distances_2d_m: np.ndarray,
        rng: np.random.Generator | int = 0,
    ) -> None:
        self.phys_cfg = phys_cfg
        self.chan_cfg = chan_cfg
        self.distances_2d = np.maximum(np.asarray(distances_2d_m, dtype=np.float64), 1.0)
        self.shape = self.distances_2d.shape
        self.rng = np.random.default_rng(rng)

        dz = float(chan_cfg.bs_height_m - chan_cfg.ue_height_m)
        self.distances_3d = np.sqrt(self.distances_2d**2 + dz**2)

        if chan_cfg.model == "power_law":
            self.base_ul = phys_cfg.channel_gain * (self.distances_2d ** (-phys_cfg.ul_path_loss_exponent))
            self.base_dl = phys_cfg.antenna_gain * (self.distances_2d ** (-phys_cfg.path_loss_exponent))
            self.is_los = np.ones(self.shape, dtype=bool)
        else:
            p_los = inf_los_probability(
                self.distances_2d, chan_cfg.clutter_density, chan_cfg.clutter_size_m
            )
            self.is_los = self.rng.random(self.shape) < p_los
            pl_ul_db = inf_path_loss_db(
                self.distances_3d, chan_cfg.carrier_ul_ghz, chan_cfg.model, self.is_los
            ) - 3.0
            pl_dl_db = inf_path_loss_db(
                self.distances_3d, chan_cfg.carrier_dl_ghz, chan_cfg.model, self.is_los
            ) - 6.0
            if chan_cfg.shadow_fading:
                std_los, std_nlos = _INF_SHADOW_STD[chan_cfg.model]
                sf_std = np.where(self.is_los, std_los, std_nlos)
                sf_db = self.rng.normal(0.0, sf_std)
            else:
                sf_db = 0.0
            self.base_ul = 10.0 ** (-(pl_ul_db + sf_db) / 10.0)
            self.base_dl = 10.0 ** (-(pl_dl_db + 0.5 * sf_db) / 10.0)

        # Complex circular Gaussian state for AR(1) Rayleigh fading (unit mean power).
        self._g = (
            self.rng.normal(0.0, np.sqrt(0.5), self.shape)
            + 1j * self.rng.normal(0.0, np.sqrt(0.5), self.shape)
        )

    def step_fading(self) -> tuple[np.ndarray, np.ndarray]:
        """Advance one slot and return (ul_gain_matrix, dl_gain_matrix)."""
        if self.chan_cfg.rayleigh_fading:
            rho = float(np.clip(self.chan_cfg.ar1_rho, 0.0, 0.9999))
            innov_std = np.sqrt(0.5 * (1.0 - rho**2))
            w = self.rng.normal(0.0, innov_std, self.shape) + 1j * self.rng.normal(0.0, innov_std, self.shape)
            self._g = rho * self._g + w
            fading = np.abs(self._g) ** 2
        else:
            fading = np.ones(self.shape, dtype=np.float64)
        return self.base_ul * fading, self.base_dl * fading
