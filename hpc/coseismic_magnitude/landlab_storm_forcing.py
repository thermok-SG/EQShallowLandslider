"""Reproducible Landlab uniform-storm forcing for trigger-sequence experiments."""

from __future__ import annotations

import csv
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from landlab.components import PrecipitationDistribution


@dataclass(frozen=True)
class RainfallInterval:
    """One constant-rainfall interval in an immutable event catalogue."""

    event: str
    interval_number: int
    start_seconds: float
    duration_seconds: float
    rainfall_rate_m_per_s: float

    @property
    def is_storm(self) -> bool:
        return self.rainfall_rate_m_per_s > 0.0

    @property
    def rainfall_depth_m(self) -> float:
        return self.duration_seconds * self.rainfall_rate_m_per_s


def generate_uniform_event_catalog(
    event_names: tuple[str, ...],
    *,
    window_days: float,
    mean_storm_duration_hours: float,
    mean_interstorm_duration_hours: float,
    mean_storm_depth_mm: float,
    maximum_interval_hours: float,
    random_seed: int,
) -> dict[str, tuple[RainfallInterval, ...]]:
    """Generate one reproducible Landlab storm sequence per named event.

    Landlab's generator seeds module-level Python and NumPy random generators.
    Their states are restored before returning so catalogue construction cannot
    change stochastic landslide selection in the model branches.
    """
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        catalog = {}
        for event_index, event_name in enumerate(event_names):
            generator = PrecipitationDistribution(
                mean_storm_duration=mean_storm_duration_hours * 3600.0,
                mean_interstorm_duration=mean_interstorm_duration_hours * 3600.0,
                mean_storm_depth=mean_storm_depth_mm / 1000.0,
                total_t=window_days * 86_400.0,
                delta_t=maximum_interval_hours * 3600.0,
                random_seed=random_seed + event_index,
            )
            elapsed = 0.0
            intervals = []
            generated = generator.yield_storm_interstorm_duration_intensity(
                subdivide_interstorms=True
            )
            for interval_number, (duration, rate) in enumerate(generated, start=1):
                duration = float(duration)
                if duration <= 0.0:
                    continue
                intervals.append(
                    RainfallInterval(
                        event=event_name,
                        interval_number=interval_number,
                        start_seconds=elapsed,
                        duration_seconds=duration,
                        rainfall_rate_m_per_s=float(rate),
                    )
                )
                elapsed += duration
            catalog[event_name] = tuple(intervals)
        return catalog
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def write_rainfall_catalog(
    path: Path, catalog: dict[str, tuple[RainfallInterval, ...]]
) -> None:
    """Write a generated catalogue, including dry intervals and water depth."""
    rows = []
    for intervals in catalog.values():
        for interval in intervals:
            row = asdict(interval)
            row["is_storm"] = interval.is_storm
            row["rainfall_depth_m"] = interval.rainfall_depth_m
            rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
