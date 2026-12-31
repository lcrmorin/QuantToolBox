"""Explicit DICE-2013R course calibration and forward climate scenarios.

This is the carbon/temperature subsystem with exogenous output and abatement,
not a welfare optimizer. The calibration reproduces the HSF five-year lesson.
It is separate from the historical fixed-convention functions in climate.py.
"""

from dataclasses import dataclass

import numpy as np

DICE2013_COLUMNS = (
    "year",
    "output",
    "abatement",
    "emissions",
    "atmosphere_carbon",
    "upper_carbon",
    "lower_carbon",
    "forcing",
    "atmosphere_temperature",
    "ocean_temperature",
)
"""Column names for the matrix returned by simulate_dice2013, in simulation order."""


@dataclass(frozen=True)
class Dice2013Calibration:
    """Course constants: years, GtC reservoirs, GtCO2 emissions, degrees C.

    sigma0 converts the caller's economic output units to GtCO2/year. Initial
    states refer to the caller's initial year; changing the year alone does
    not recalibrate them. Growth is updated before intensity each period.
    """

    equilibrium: tuple[float, float, float] = (588.0, 1350.0, 10000.0)
    initial_carbon: tuple[float, float, float] = (830.4, 1527.0, 10010.0)
    initial_temperature: tuple[float, float] = (0.8, 0.0068)
    b12: float = 0.088
    b23: float = 0.0025
    c1: float = 0.098
    c3: float = 0.088
    c4: float = 0.025
    forcing_doubling: float = 3.8
    equilibrium_sensitivity: float = 2.9
    sigma0: float = 0.5491
    intensity_growth: float = -0.01
    growth_change: float = -0.001
    land_emissions: float = 3.3
    land_decline: float = 0.2
    forcing_initial: float = 0.25
    forcing_final: float = 0.70
    forcing_ramp_years: float = 85.0

    def __post_init__(self):
        for name in ("equilibrium", "initial_carbon", "initial_temperature"):
            value = np.asarray(getattr(self, name), dtype=float)
            if (
                value.shape != ((2,) if name == "initial_temperature" else (3,))
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"invalid {name}")
        values = [value for value in self.__dict__.values() if np.isscalar(value)]
        if not np.isfinite(values).all():
            raise ValueError("calibration scalars must be finite")
        if any(
            np.any(np.asarray(getattr(self, name)) <= 0)
            for name in ("equilibrium", "initial_carbon")
        ):
            raise ValueError("carbon reservoirs must be positive")
        if min(self.b12, self.b23, self.c1, self.c3, self.c4, self.sigma0, self.land_emissions) < 0:
            raise ValueError("transfer rates, intensity and land emissions must be nonnegative")
        if min(self.forcing_doubling, self.equilibrium_sensitivity, self.forcing_ramp_years) <= 0:
            raise ValueError("sensitivity and forcing scales must be positive")
        if self.growth_change <= -1 or not 0 <= self.land_decline <= 1:
            raise ValueError("invalid annual growth change or five-year land decline")


def dice2013_matrices(delta_t=5.0, *, emissions_unit="GtCO2", calibration=None):
    """Return carbon/input/temperature/forcing matrices and calibration details.

    Supports 0 < delta_t <= 5 years using an Euler step from five-year
    transfer coefficients. Temperature exchange c3 is a physical coefficient,
    not scaled a second time with the step. Carbon emissions are annual
    rates: the input vector includes delta_t and, for GtCO2, divides by 44/12.
    Carbon columns sum to one. Details include reference five-year matrices.
    """
    p = Dice2013Calibration() if calibration is None else calibration
    if not np.isfinite(delta_t) or not 0 < delta_t <= 5:
        raise ValueError("delta_t must lie in (0, 5] years")
    if emissions_unit not in ("GtCO2", "GtC"):
        raise ValueError("emissions_unit must be 'GtCO2' or 'GtC'")
    eq = np.asarray(p.equilibrium)
    b12, b23 = p.b12 * delta_t / 5, p.b23 * delta_t / 5
    b21, b32 = b12 * eq[0] / eq[1], b23 * eq[1] / eq[2]
    carbon = np.array([[1 - b12, b21, 0], [b12, 1 - b21 - b23, b32], [0, b23, 1 - b32]])
    carbon_input = np.array([delta_t / (44 / 12) if emissions_unit == "GtCO2" else delta_t, 0, 0])
    feedback = p.forcing_doubling / p.equilibrium_sensitivity

    def temperature(step):
        c1, c4 = p.c1 * step / 5, p.c4 * step / 5
        return np.array([[1 - c1 * (feedback + p.c3), c1 * p.c3], [c4, 1 - c4]]), np.array([c1, 0])

    heat, forcing = temperature(delta_t)
    heat5, forcing5 = temperature(5)
    if np.any(carbon < 0) or np.any(heat < 0):
        raise ValueError("calibration produces negative transition weights at this step")
    details = dict(
        c_AT=p.c1 * delta_t / 5,
        c_LO=p.c4 * delta_t / 5,
        beta=p.c3,
        xi2=feedback,
        Xi_T_5=heat5,
        B_T_5=forcing5,
    )
    details["lambda"] = feedback
    return carbon, carbon_input, heat, forcing, details


def simulate_dice2013(t0, t_end, delta_t, output, abatement, *, calibration=None):
    """Forward simulation under exogenous output and abatement callables.

    Use DataFrame(result, columns=DICE2013_COLUMNS) for named access.
    Columns: year, output, abatement, emissions (GtCO2/year), atmospheric,
    upper and lower carbon (GtC), forcing, atmospheric and ocean temperature.
    At each date, emissions/forcing are recorded with the current state,
    then states advance. Land decay and forcing ramp use elapsed years.
    Abatement lies in [0,1]; output is finite and nonnegative. The interval
    must contain an integer number of steps. Shorter Euler steps need not
    give exactly the same trajectory as the five-year discretization.
    """
    p = Dice2013Calibration() if calibration is None else calibration
    carbon, carbon_input, heat, forcing_input, _ = dice2013_matrices(delta_t, calibration=p)
    if not np.isfinite([t0, t_end]).all() or t_end < t0:
        raise ValueError("time interval must be finite and increasing")
    steps = (t_end - t0) / delta_t
    if not np.isclose(steps, round(steps), atol=1e-10, rtol=0):
        raise ValueError("time interval must contain an integer number of steps")
    state = np.array(p.initial_carbon, dtype=float)
    temp = np.array(p.initial_temperature, dtype=float)
    sigma, growth = p.sigma0, p.intensity_growth
    result = np.empty((round(steps) + 1, len(DICE2013_COLUMNS)))
    for i in range(len(result)):
        t = t0 + i * delta_t
        y, mu = float(output(t)), float(abatement(t))
        if not np.isfinite([y, mu]).all() or y < 0 or not 0 <= mu <= 1:
            raise ValueError("output must be nonnegative and abatement in [0,1]")
        emissions = (1 - mu) * sigma * y + p.land_emissions * (1 - p.land_decline) ** ((t - t0) / 5)
        forcing = (
            p.forcing_doubling / np.log(2) * np.log(state[0] / p.equilibrium[0])
            + p.forcing_initial
            + (p.forcing_final - p.forcing_initial) * min((t - t0) / p.forcing_ramp_years, 1)
        )
        result[i] = [t, y, mu, emissions, *state, forcing, *temp]
        state = carbon @ state + carbon_input * emissions
        temp = heat @ temp + forcing_input * forcing
        growth *= (1 + p.growth_change) ** delta_t
        sigma *= np.exp(growth * delta_t)
    return result
