#!/usr/bin/env python3
"""Run the finite 2014--2018 Gorkha trigger sequence in Nepal.

Each hydrology branch follows one persistent landscape and water state through
the recorded triggers. Runout changes soil depth and topography after every
trigger, and SPACE evolves the inherited landscape in both inter-trigger gaps.
Each monsoon is represented by a prescribed triggering storm, not by a
calibrated seasonal rainfall record. The earthquake uses Newmark displacement
as its node-wise runout distance; monsoon-triggered failures use an explicit,
group-level Claessens et al. (2007) distance because Newmark mobility is not
meaningful without shaking.

The initial regolith is the inverse-linear elevation field used by the Nepal
experiments: 1.5 m at the lowest core elevation and zero at the highest. The
stability defaults reproduce the Gorkha parameter set used by Ghoshal et al.
(2026). Rainfall recharge remains an explicit experiment assumption rather
than a calibrated Nepal hindcast.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from landlab.components import (
    DepthDependentTaylorDiffuser,
    ExponentialWeatherer,
    PriorityFloodFlowRouter,
    SpaceLargeScaleEroder,
)
from matplotlib.colors import LightSource, ListedColormap, TwoSlopeNorm

EXPERIMENT_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = Path(
    os.environ.get("SHALLOW_LANDSLIDER_ROOT", Path(__file__).resolve().parents[2])
).resolve()
if not (REPOSITORY_ROOT / "components").is_dir():
    raise FileNotFoundError(
        "Could not locate EQShallowLandslider components. Set "
        "SHALLOW_LANDSLIDER_ROOT to the component repository."
    )
for path in (REPOSITORY_ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from components.hydrology import create_wetness_coupler
from components.shallow_landslider import ShallowLandslider, ShallowLandslideRunout
from examples.plot_nepal_hydrologic_foundation import (
    DEFAULT_DEM,
    DEFAULT_INVENTORY,
    DEFAULT_ZONAL_STATS,
    _central_crop,
)
from landlab_storm_forcing import (
    RainfallInterval,
    generate_uniform_event_catalog,
    write_rainfall_catalog,
)
from plot_nepal_mixed_trigger_sequences import (
    _advance_hydrology,
    _initial_iverson_water_table_depth,
    _reconcile_hydrology_after_runout,
)
from plot_nepal_twin_storms import _split_config, activated_candidate_sources
from utils.utilities import apply_soil_depth, get_topo

if not DEFAULT_DEM.is_absolute():
    DEFAULT_DEM = REPOSITORY_ROOT / DEFAULT_DEM
if not DEFAULT_INVENTORY.is_absolute():
    DEFAULT_INVENTORY = REPOSITORY_ROOT / DEFAULT_INVENTORY
if not DEFAULT_ZONAL_STATS.is_absolute():
    DEFAULT_ZONAL_STATS = REPOSITORY_ROOT / DEFAULT_ZONAL_STATS

SECONDS_PER_HOUR = 3_600.0
SECONDS_PER_DAY = 86_400.0
DAYS_PER_YEAR = 365.25
_PROGRESS_START = time.monotonic()


@dataclass(frozen=True)
class TriggerForcing:
    """One trigger and the SPACE/hydrologic gap immediately before it."""

    name: str
    label: str
    event_type: str
    trigger_number: int
    space_gap_years: float = 0.0
    hydrology_gap_days: float = 0.0
    duration_seconds: float = 0.0
    recharge_rate: float = 0.0
    horizontal_pga: float = 0.0
    vertical_pga: float = 0.0
    observation: str = ""
    observation_year: int | None = None


def three_trigger_schedule(args: argparse.Namespace) -> tuple[TriggerForcing, ...]:
    """Return earthquake and two successive monsoon triggers in fixed order."""
    gap_1_days = (
        args.hydrology_gap_1_days
        if args.hydrology_gap_1_days is not None
        else args.space_gap_1_years * DAYS_PER_YEAR
    )
    gap_2_days = (
        args.hydrology_gap_2_days
        if args.hydrology_gap_2_days is not None
        else args.space_gap_2_years * DAYS_PER_YEAR
    )
    return (
        TriggerForcing(
            "earthquake", "Trigger 1 — earthquake", "earthquake", 1,
            horizontal_pga=args.horizontal_pga,
            vertical_pga=args.vertical_pga,
        ),
        TriggerForcing(
            "monsoon_1", "Trigger 2 — monsoon 1 storm", "storm", 2,
            space_gap_years=args.space_gap_1_years,
            hydrology_gap_days=gap_1_days,
            duration_seconds=args.storm_1_hours * SECONDS_PER_HOUR,
            recharge_rate=args.storm_1_recharge,
        ),
        TriggerForcing(
            "monsoon_2", "Trigger 3 — monsoon 2 storm", "storm", 3,
            space_gap_years=args.space_gap_2_years,
            hydrology_gap_days=gap_2_days,
            duration_seconds=args.storm_2_hours * SECONDS_PER_HOUR,
            recharge_rate=args.storm_2_recharge,
        ),
    )


def pre_post_event_schedule(args: argparse.Namespace) -> tuple[TriggerForcing, ...]:
    """Return the observed-order 2014--2018 Gorkha trigger sequence.

    Roback et al. (2018) pools mainshock and aftershock-period failures,
    whereas Jones et al. (2021) supplies annual monsoon inventories. This
    experiment models only the mainshock and records that inventory mismatch.
    """
    pre_gap_days = (
        args.pre_earthquake_hydrology_gap_days
        if args.pre_earthquake_hydrology_gap_days is not None
        else args.pre_earthquake_space_gap_years * DAYS_PER_YEAR
    )
    first_post_gap_days = (
        args.hydrology_gap_1_days
        if args.hydrology_gap_1_days is not None
        else args.space_gap_1_years * DAYS_PER_YEAR
    )
    later_gaps = []
    for index in (2, 3, 4):
        days = getattr(args, f"hydrology_gap_{index}_days")
        years = getattr(args, f"space_gap_{index}_years")
        later_gaps.append(days if days is not None else years * DAYS_PER_YEAR)

    events = []
    if args.include_pre_earthquake_monsoon:
        events.append(
            TriggerForcing(
                "monsoon_2014", "2014 monsoon", "storm", 1,
                duration_seconds=args.pre_earthquake_storm_hours * SECONDS_PER_HOUR,
                recharge_rate=args.pre_earthquake_storm_recharge,
                observation="Jones et al. (2021)", observation_year=2014,
            )
        )
    events.append(
        TriggerForcing(
            "gorkha_mainshock", "25 Apr 2015 mainshock", "earthquake", 0,
            space_gap_years=args.pre_earthquake_space_gap_years,
            hydrology_gap_days=pre_gap_days,
            horizontal_pga=args.horizontal_pga,
            vertical_pga=args.vertical_pga,
            observation="Roback et al. (2018), mainshock + aftershock-period inventory",
            observation_year=2015,
        )
    )
    storm_specs = (
        (2015, args.storm_1_recharge, args.storm_1_hours,
         args.space_gap_1_years, first_post_gap_days),
        (2016, args.storm_2_recharge, args.storm_2_hours,
         args.space_gap_2_years, later_gaps[0]),
        (2017, args.storm_3_recharge, args.storm_3_hours,
         args.space_gap_3_years, later_gaps[1]),
        (2018, args.storm_4_recharge, args.storm_4_hours,
         args.space_gap_4_years, later_gaps[2]),
    )[: args.post_monsoons]
    for year, recharge, hours, space_years, hydro_days in storm_specs:
        events.append(
            TriggerForcing(
                f"monsoon_{year}", f"{year} monsoon", "storm", 0,
                space_gap_years=space_years, hydrology_gap_days=hydro_days,
                duration_seconds=hours * SECONDS_PER_HOUR,
                recharge_rate=recharge,
                observation="Jones et al. (2021)", observation_year=year,
            )
        )
    return tuple(
        TriggerForcing(**{**event.__dict__, "trigger_number": index})
        for index, event in enumerate(events, start=1)
    )
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dem", type=Path, default=DEFAULT_DEM)
    parser.add_argument("--rows", type=int, help="Central-crop rows; omit for full DEM")
    parser.add_argument(
        "--cols", type=int, help="Central-crop columns; omit for full DEM"
    )
    parser.add_argument("--max-soil-depth", type=float, default=1.5)
    parser.add_argument(
        "--soil-depth-distribution",
        choices=("elevation", "curvature"),
        default="elevation",
    )
    parser.add_argument(
        "--hydrology-model",
        choices=("gdp", "iverson", "both"),
        default="both",
        help="Run one hydrology or the matched GDP/Iverson comparison",
    )
    parser.add_argument("--initial-wetness", type=float, default=0.10)
    parser.add_argument(
        "--spinup-infiltration",
        type=float,
        default=1.0e-8,
        help=(
            "Prescribed antecedent infiltration/recharge applied before the "
            "initial stability baseline (m/s)"
        ),
    )
    parser.add_argument(
        "--spinup-days",
        type=float,
        default=30.0,
        help="Duration of the antecedent hydrologic spin-up",
    )
    parser.add_argument(
        "--spinup-recession-days",
        type=float,
        default=0.0,
        help=(
            "Optional zero-input recession after spin-up and before the "
            "pre-earthquake monsoon"
        ),
    )
    parser.add_argument("--horizontal-pga", type=float, default=0.50)
    parser.add_argument("--vertical-pga", type=float, default=0.20)
    parser.add_argument("--shaking-seconds", type=float, default=10.0)
    parser.add_argument("--displacement-threshold", type=float, default=0.0)
    parser.add_argument("--storm-1-recharge", type=float, default=5.0e-7)
    parser.add_argument("--storm-1-hours", type=float, default=24.0)
    parser.add_argument("--storm-2-recharge", type=float, default=5.0e-7)
    parser.add_argument("--storm-2-hours", type=float, default=24.0)
    parser.add_argument("--storm-3-recharge", type=float, default=5.0e-7)
    parser.add_argument("--storm-3-hours", type=float, default=24.0)
    parser.add_argument("--storm-4-recharge", type=float, default=5.0e-7)
    parser.add_argument("--storm-4-hours", type=float, default=24.0)
    parser.add_argument(
        "--storm-forcing",
        choices=("prescribed", "landlab_uniform"),
        default="prescribed",
        help=(
            "Use the established single prescribed pulse per monsoon or a "
            "reproducible Landlab uniform storm/interstorm catalogue"
        ),
    )
    parser.add_argument("--generated-monsoon-days", type=float, default=90.0)
    parser.add_argument(
        "--generated-mean-storm-duration-hours", type=float, default=24.0
    )
    parser.add_argument(
        "--generated-mean-interstorm-duration-hours", type=float, default=72.0
    )
    parser.add_argument("--generated-mean-storm-depth-mm", type=float, default=43.2)
    parser.add_argument(
        "--generated-maximum-interval-hours",
        type=float,
        default=24.0,
        help="Maximum storm or interstorm interval between stability evaluations",
    )
    parser.add_argument("--storm-generator-seed", type=int, default=6500)
    parser.add_argument(
        "--rainfall-infiltration-fraction",
        type=float,
        default=1.0,
        help="Fraction of generated rainfall supplied to Iverson infiltration",
    )
    parser.add_argument(
        "--rainfall-recharge-fraction",
        type=float,
        default=1.0,
        help="Fraction of generated rainfall supplied to GDP recharge",
    )
    parser.add_argument("--post-monsoons", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument(
        "--include-pre-earthquake-monsoon",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--pre-earthquake-storm-recharge", type=float, default=5.0e-7)
    parser.add_argument("--pre-earthquake-storm-hours", type=float, default=24.0)
    parser.add_argument("--pre-earthquake-space-gap-years", type=float, default=0.75)
    parser.add_argument("--pre-earthquake-hydrology-gap-days", type=float)
    parser.add_argument("--claessens-fraction", type=float, default=0.40)
    parser.add_argument("--claessens-minimum-movement-slope", type=float, default=10.0)
    parser.add_argument(
        "--runout-deposition-model",
        choices=("endpoint", "bedrock"),
        default="endpoint",
        help=(
            "Deposit only at routed endpoints or progressively along paths "
            "with the BedrockLandslider-shaped nonlinear rule"
        ),
    )
    parser.add_argument(
        "--runout-deposition-critical-slope",
        type=float,
        default=None,
        help=(
            "Critical slope in degrees for nonlinear deposition; defaults "
            "to --friction-angle and is ignored for endpoint deposition"
        ),
    )
    parser.add_argument(
        "--space-gap-1-years",
        type=float,
        default=0.25,
        help="Post-earthquake SPACE interval before the first monsoon",
    )
    parser.add_argument("--space-gap-2-years", type=float, default=1.0)
    parser.add_argument("--space-gap-3-years", type=float, default=1.0)
    parser.add_argument("--space-gap-4-years", type=float, default=1.0)
    parser.add_argument(
        "--hydrology-gap-1-days",
        type=float,
        default=None,
        help=(
            "Zero-input hydrologic gap before monsoon 1; default derives days "
            "from --space-gap-1-years"
        ),
    )
    parser.add_argument(
        "--hydrology-gap-2-days",
        type=float,
        default=None,
        help=(
            "Zero-input hydrologic gap before monsoon 2; default derives days "
            "from --space-gap-2-years"
        ),
    )
    parser.add_argument("--hydrology-gap-3-days", type=float, default=None)
    parser.add_argument("--hydrology-gap-4-days", type=float, default=None)
    parser.add_argument("--space-dt-years", type=float, default=1.0)
    parser.add_argument("--geomorphic-runoff", type=float, default=1.0)
    parser.add_argument("--k-sed", type=float, default=1.0e-7)
    parser.add_argument("--k-bedrock", type=float, default=1.0e-8)
    parser.add_argument(
        "--regolith-recovery",
        choices=("space_only", "weathering_taylor"),
        default="space_only",
        help=(
            "SPACE-only fluvial evolution or SPACE plus explicit hillslope "
            "soil production and nonlinear transport"
        ),
    )
    parser.add_argument(
        "--soil-production-maximum-rate", type=float, default=1.0e-4
    )
    parser.add_argument("--soil-production-decay-depth", type=float, default=0.5)
    parser.add_argument("--soil-transport-velocity", type=float, default=0.02)
    parser.add_argument("--soil-transport-decay-depth", type=float, default=0.5)
    parser.add_argument("--critical-slope", type=float, default=1.0)
    parser.add_argument("--hydraulic-conductivity", type=float, default=1.0e-5)
    parser.add_argument("--hydraulic-diffusivity", type=float, default=1.0e-4)
    parser.add_argument("--porosity", type=float, default=0.25)
    parser.add_argument("--cohesion", type=float, default=15_000.0)
    parser.add_argument(
        "--failed-material-cohesion",
        type=float,
        default=None,
        help=(
            "Optional cohesion (Pa) of transported and redeposited material; "
            "must lie between zero and --cohesion"
        ),
    )
    parser.add_argument("--friction-angle", type=float, default=30.0)
    parser.add_argument(
        "--coseismic-selector",
        choices=("probabilistic", "newmark_logistic"),
        default="probabilistic",
        help="Candidate selector used only for earthquake triggers",
    )
    parser.add_argument("--newmark-logistic-intercept", type=float, default=-3.05)
    parser.add_argument("--newmark-logistic-slope", type=float, default=1.21)
    parser.add_argument(
        "--newmark-logistic-reference-displacement",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "--newmark-logistic-max-probability", type=float, default=0.335
    )
    parser.add_argument("--random-seed", type=int, default=5000)
    parser.add_argument(
        "--progress-interval-seconds",
        type=float,
        default=30.0,
        help="Heartbeat interval during long hydrology, SPACE, and runout calls",
    )
    parser.add_argument(
        "--jones-inventory",
        type=Path,
        default=REPOSITORY_ROOT / "input_data/nepal/Jones2021_LS_ASM_DEMZoneClip.csv",
    )
    parser.add_argument(
        "--roback-inventory",
        type=Path,
        default=REPOSITORY_ROOT / "input_data/nepal/Roback2017_ZonalStats_west.csv",
    )
    parser.add_argument(
        "--mapped-inventory",
        type=Path,
        default=REPOSITORY_ROOT / "input_data/nepal/measuredLandslides_all.csv",
        help="Inventory/source table paired with --mapped-zonal-stats",
    )
    parser.add_argument(
        "--mapped-zonal-stats",
        type=Path,
        default=REPOSITORY_ROOT / "input_data/nepal/measuredLandslides_all_ZonalStats.csv",
        help=(
            "Mapped Jones/Roback terrain attributes used for observed area, "
            "elevation, and slope distribution plots"
        ),
    )
    parser.add_argument(
        "--mapped-coseismic-name",
        default="Roback2017_Gorkha",
        help="Name value identifying coseismic rows in --mapped-inventory",
    )
    parser.add_argument(
        "--mapped-postseismic-name",
        default="Jones2021_ASM",
        help="Name value identifying postseismic rows in --mapped-inventory",
    )
    parser.add_argument(
        "--kde-bundle",
        type=Path,
        default=REPOSITORY_ROOT / "input_data/nepal/measured_data.pkl",
    )
    parser.add_argument("--kde-inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--kde-zonal-stats", type=Path, default=DEFAULT_ZONAL_STATS)
    parser.add_argument("--disable-kde", action="store_true")
    parser.add_argument(
        "--skip-observed-comparison",
        action="store_true",
        help="Do not compare this run with the western Jones/Roback tables",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory; by default uses output/<forcing-mode> "
            "so prescribed and generated experiments cannot collide"
        ),
    )
    parser.add_argument(
        "--overwrite-output",
        action="store_true",
        help="Explicitly allow replacing files in a non-empty output directory",
    )
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if (args.rows is None) != (args.cols is None):
        raise ValueError("--rows and --cols must be supplied together")
    if args.rows is not None and (args.rows < 3 or args.cols < 3):
        raise ValueError("--rows and --cols must both be at least 3")
    positive = (
        "max_soil_depth",
        "shaking_seconds",
        "storm_1_hours",
        "storm_2_hours",
        "storm_3_hours",
        "storm_4_hours",
        "pre_earthquake_storm_hours",
        "space_dt_years",
        "hydraulic_conductivity",
        "hydraulic_diffusivity",
        "porosity",
        "progress_interval_seconds",
        "soil_production_maximum_rate",
        "soil_production_decay_depth",
        "soil_transport_velocity",
        "soil_transport_decay_depth",
        "critical_slope",
        "generated_monsoon_days",
        "generated_mean_storm_duration_hours",
        "generated_mean_interstorm_duration_hours",
        "generated_mean_storm_depth_mm",
        "generated_maximum_interval_hours",
    )
    nonnegative = (
        "horizontal_pga",
        "vertical_pga",
        "displacement_threshold",
        "storm_1_recharge",
        "storm_2_recharge",
        "storm_3_recharge",
        "storm_4_recharge",
        "pre_earthquake_storm_recharge",
        "spinup_infiltration",
        "spinup_days",
        "spinup_recession_days",
        "pre_earthquake_space_gap_years",
        "claessens_fraction",
        "claessens_minimum_movement_slope",
        "space_gap_1_years",
        "space_gap_2_years",
        "space_gap_3_years",
        "space_gap_4_years",
        "geomorphic_runoff",
        "k_sed",
        "k_bedrock",
    )
    for name in positive:
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and > 0")
    for name in nonnegative:
        value = getattr(args, name)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and >= 0")
    for name in (
        "pre_earthquake_hydrology_gap_days",
        "hydrology_gap_1_days",
        "hydrology_gap_2_days",
        "hydrology_gap_3_days",
        "hydrology_gap_4_days",
    ):
        value = getattr(args, name)
        if value is not None and (not np.isfinite(value) or value < 0.0):
            raise ValueError(f"--{name.replace('_', '-')} must be finite and >= 0")
    if not 0.0 <= args.initial_wetness <= 1.0:
        raise ValueError("--initial-wetness must lie within [0, 1]")
    if not np.isfinite(args.cohesion) or args.cohesion < 0.0:
        raise ValueError("--cohesion must be finite and >= 0")
    if args.failed_material_cohesion is not None and (
        not np.isfinite(args.failed_material_cohesion)
        or args.failed_material_cohesion < 0.0
        or args.failed_material_cohesion > args.cohesion
    ):
        raise ValueError(
            "--failed-material-cohesion must be finite and lie within "
            "[0, --cohesion]"
        )
    if not np.isfinite(args.newmark_logistic_intercept):
        raise ValueError("--newmark-logistic-intercept must be finite")
    if not np.isfinite(args.newmark_logistic_slope) or args.newmark_logistic_slope <= 0.0:
        raise ValueError("--newmark-logistic-slope must be finite and > 0")
    if (
        not np.isfinite(args.newmark_logistic_reference_displacement)
        or args.newmark_logistic_reference_displacement <= 0.0
    ):
        raise ValueError(
            "--newmark-logistic-reference-displacement must be finite and > 0"
        )
    if (
        not np.isfinite(args.newmark_logistic_max_probability)
        or not 0.0 < args.newmark_logistic_max_probability <= 1.0
    ):
        raise ValueError(
            "--newmark-logistic-max-probability must lie within (0, 1]"
        )
    for name in ("rainfall_infiltration_fraction", "rainfall_recharge_fraction"):
        value = getattr(args, name)
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must lie within [0, 1]")
    if args.claessens_minimum_movement_slope >= 90.0:
        raise ValueError("--claessens-minimum-movement-slope must be below 90")
    if args.runout_deposition_critical_slope is not None and (
        not np.isfinite(args.runout_deposition_critical_slope)
        or not 0.0 < args.runout_deposition_critical_slope < 90.0
    ):
        raise ValueError(
            "--runout-deposition-critical-slope must be finite and lie in (0, 90)"
        )
    if (
        not args.disable_kde
        and hasattr(args, "kde_inventory")
        and not args.kde_bundle.exists()
    ):
        missing = [
            path
            for path in (args.kde_inventory, args.kde_zonal_stats)
            if not path.exists()
        ]
        if missing:
            raise FileNotFoundError(
                "The KDE bundle does not exist, so both source CSVs are required: "
                + ", ".join(str(path) for path in missing)
            )
    if hasattr(args, "skip_observed_comparison") and not args.skip_observed_comparison:
        comparison_paths = (
            args.jones_inventory,
            args.roback_inventory,
            args.mapped_inventory,
            args.mapped_zonal_stats,
        )
        missing = [path for path in comparison_paths if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Observed-comparison input not found: "
                + ", ".join(str(path) for path in missing)
            )


def _make_grid(args: argparse.Namespace):
    full_grid, _, _ = get_topo(
        buffer=0.0,
        dem_type="SRTMGL1",
        load_dem=str(args.dem),
        grid_spacing=30.0,
    )
    grid = (
        full_grid
        if args.rows is None
        else _central_crop(full_grid, args.rows, args.cols)
    )
    apply_soil_depth(
        grid,
        max_soil_depth=args.max_soil_depth,
        distribution=args.soil_depth_distribution,
        relationship="linear",
    )
    initial_soil = grid.at_node["soil__depth"].copy()
    if "bedrock__elevation" not in grid.at_node:
        grid.add_zeros("bedrock__elevation", at="node")
    grid.at_node["bedrock__elevation"][:] = (
        grid.at_node["topographic__elevation"] - initial_soil
    )
    if "water__unit_flux_in" not in grid.at_node:
        grid.add_zeros("water__unit_flux_in", at="node")
    return grid, initial_soil


def _candidate_properties(result: dict, source_nodes: np.ndarray):
    final_labels = (
        result["split_labels"]
        if result["split_labels"] is not None
        else result["aspect_labels"]
    )
    candidate_ids = np.unique(final_labels[final_labels > 0])
    properties = result["group_properties"].copy().reset_index(drop=True)
    if len(properties) != candidate_ids.size:
        raise RuntimeError("Candidate-property rows do not match candidate labels")
    active_ids = np.unique(result["selected_labels"][source_nodes])
    active_ids = active_ids[active_ids > 0]
    properties.insert(0, "candidate_label", candidate_ids)
    properties["selected"] = properties["candidate_label"].isin(active_ids)
    return properties


def _selected_newmark_sources(
    selected_labels: np.ndarray,
    displacement: np.ndarray,
    threshold: float,
    has_shaking: bool,
) -> np.ndarray:
    """Return mobile nodes only inside regions selected as coseismic failures."""
    if not has_shaking:
        return np.array([], dtype=int)
    selected_labels = np.asarray(selected_labels)
    displacement = np.asarray(displacement, dtype=float)
    if selected_labels.shape != displacement.shape:
        raise ValueError("selected labels and Newmark displacement must match")
    return np.flatnonzero(
        (selected_labels > 0)
        & np.isfinite(displacement)
        & (displacement > threshold)
    )


_SOURCE_AUDIT_KEYS = (
    "runout_audit_source_interval",
    "runout_audit_source_node",
    "runout_audit_source_label",
    "runout_audit_source_eroded_depth",
)
_DEPOSITION_AUDIT_KEYS = (
    "runout_audit_deposition_interval",
    "runout_audit_deposition_source_node",
    "runout_audit_deposition_source_label",
    "runout_audit_deposition_node",
    "runout_audit_deposited_depth",
)


def _source_deposition_audit(
    runout_result: dict,
    selected_labels: np.ndarray,
    interval_number: int,
) -> dict[str, np.ndarray]:
    """Return compact source-to-deposition associations for one runout call."""
    labels = np.asarray(selected_labels, dtype=int)
    source_nodes = np.asarray(runout_result["source_nodes"], dtype=int)
    source_eroded = runout_result["source_eroded_depths"]
    source_deposited = runout_result["source_deposited_depths"]
    path_details = runout_result["path_details"]

    audit: dict[str, list] = {key: [] for key in (*_SOURCE_AUDIT_KEYS, *_DEPOSITION_AUDIT_KEYS)}
    for source in source_nodes:
        source = int(source)
        label = int(labels[source])
        if label <= 0:
            raise RuntimeError("runout source is not associated with a selected region")
        eroded_depth = float(source_eroded.get(source, 0.0))
        deposited_depth = float(source_deposited.get(source, 0.0))
        audit["runout_audit_source_interval"].append(interval_number)
        audit["runout_audit_source_node"].append(source)
        audit["runout_audit_source_label"].append(label)
        audit["runout_audit_source_eroded_depth"].append(eroded_depth)

        endpoints = [
            (int(path[-1]), float(weight))
            for path, weight in path_details.get(source, [])
            if path and weight > 0.0
        ]
        total_weight = float(sum(weight for _, weight in endpoints))
        if deposited_depth > 0.0 and total_weight <= 0.0:
            raise RuntimeError("deposited source has no retained endpoint association")
        for endpoint, weight in endpoints:
            contribution = (
                deposited_depth * weight / total_weight if total_weight > 0.0 else 0.0
            )
            if contribution <= 0.0:
                continue
            audit["runout_audit_deposition_interval"].append(interval_number)
            audit["runout_audit_deposition_source_node"].append(source)
            audit["runout_audit_deposition_source_label"].append(label)
            audit["runout_audit_deposition_node"].append(endpoint)
            audit["runout_audit_deposited_depth"].append(contribution)

    result = {}
    for key, values in audit.items():
        dtype = float if key.endswith(("eroded_depth", "deposited_depth")) else int
        result[key] = np.asarray(values, dtype=dtype)
    return result


def _combine_source_deposition_audits(parts: list[dict[str, np.ndarray]]) -> dict:
    keys = (*_SOURCE_AUDIT_KEYS, *_DEPOSITION_AUDIT_KEYS)
    return {
        key: np.concatenate([part[key] for part in parts])
        if parts
        else np.asarray([], dtype=float if key.endswith("depth") else int)
        for key in keys
    }


def _evaluate(
    landslider: ShallowLandslider,
    label: str,
    random_seed: int | None = None,
) -> dict:
    # KDE width splitting samples from SciPy's global NumPy random state.
    # Re-seeding each evaluation keeps independently launched counterfactual
    # branches identical until their forcing actually diverges.
    if random_seed is not None:
        np.random.seed(random_seed)
    landslider.run_one_step()
    result = landslider.results
    return {
        "label": label,
        "wetness": result["relative_wetness"].copy(),
        "factor_of_safety": result["factor_of_safety"].copy(),
        "unstable": result["unstable_mask"].copy(),
        "selected_labels": result["selected_labels"].copy(),
        "newmark": None if result["newmark"] is None else result["newmark"].copy(),
        "component_result": result,
    }


def _record_progress(path: Path | None, stage: str, **details) -> None:
    """Emit an immediately visible progress record for long full-domain runs."""
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.monotonic() - _PROGRESS_START, 1),
        "stage": stage,
        **details,
    }
    line = json.dumps(record, allow_nan=True)
    print(line, flush=True)
    if path is not None:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
            stream.flush()


@contextmanager
def _progress_operation(
    path: Path | None,
    stage: str,
    *,
    interval_seconds: float,
    **details,
):
    """Bracket a blocking operation and emit elapsed-time heartbeats."""
    started = time.monotonic()
    _record_progress(path, f"{stage}_started", **details)
    stop = threading.Event()

    def heartbeat() -> None:
        while not stop.wait(interval_seconds):
            _record_progress(
                path,
                f"{stage}_heartbeat",
                operation_elapsed_seconds=round(time.monotonic() - started, 1),
                **details,
            )

    worker = threading.Thread(target=heartbeat, daemon=True)
    worker.start()
    failed = None
    try:
        yield
    except BaseException as error:
        failed = error
        _record_progress(
            path,
            f"{stage}_failed",
            operation_elapsed_seconds=round(time.monotonic() - started, 1),
            error_type=type(error).__name__,
            error=str(error),
            **details,
        )
        raise
    finally:
        stop.set()
        worker.join(timeout=1.0)
        if failed is None:
            _record_progress(
                path,
                f"{stage}_completed",
                operation_elapsed_seconds=round(time.monotonic() - started, 1),
                **details,
            )


def _run_sequence(
    args: argparse.Namespace,
    hydrology_model: str,
    progress_path: Path | None = None,
    rainfall_catalog: dict[str, tuple[RainfallInterval, ...]] | None = None,
) -> tuple[list[dict], tuple[int, int]]:
    _record_progress(progress_path, "loading_grid", hydrology_model=hydrology_model)
    grid, initial_soil = _make_grid(args)
    _record_progress(
        progress_path,
        "grid_loaded",
        hydrology_model=hydrology_model,
        rows=grid.shape[0],
        columns=grid.shape[1],
    )
    core = grid.core_nodes
    node_area = float(grid.dx * grid.dy)
    if hydrology_model == "gdp":
        hydrology = create_wetness_coupler(
            grid,
            "gdp",
            hydraulic_conductivity=args.hydraulic_conductivity,
            porosity=args.porosity,
            initial_relative_wetness=args.initial_wetness,
        )
    elif hydrology_model == "iverson":
        grid.add_field(
            "iverson__initial_water_table_depth",
            _initial_iverson_water_table_depth(grid, args.initial_wetness),
            at="node",
        )
        hydrology = create_wetness_coupler(
            grid,
            "iverson",
            hydraulic_diffusivity=args.hydraulic_diffusivity,
            vertical_hydraulic_conductivity=args.hydraulic_conductivity,
            initial_water_table_depth="iverson__initial_water_table_depth",
        )
    else:
        raise ValueError("hydrology_model must be 'gdp' or 'iverson'")
    router = PriorityFloodFlowRouter(
        grid,
        flow_metric="D8",
        separate_hill_flow=True,
        hill_flow_metric="Quinn",
        depression_handler="fill",
        update_hill_depressions=True,
        accumulate_flow=True,
        suppress_out=True,
    )
    hydrology.update_runoff_field()
    with _progress_operation(
        progress_path,
        "initial_routing",
        interval_seconds=args.progress_interval_seconds,
        hydrology_model=hydrology_model,
    ):
        router.run_one_step()
    _record_progress(
        progress_path, "routing_initialized", hydrology_model=hydrology_model
    )
    spinup_days = float(args.spinup_days)
    spinup_recession_days = float(args.spinup_recession_days)
    if spinup_days > 0.0:
        with _progress_operation(
            progress_path,
            "hydrology_spinup",
            interval_seconds=args.progress_interval_seconds,
            hydrology_model=hydrology_model,
            duration_days=spinup_days,
            infiltration_or_recharge_m_per_s=args.spinup_infiltration,
        ):
            _advance_hydrology(
                hydrology,
                hydrology_model,
                spinup_days * SECONDS_PER_DAY,
                args.spinup_infiltration,
            )
            hydrology.update_runoff_field()
            router.run_one_step()
    if spinup_recession_days > 0.0:
        with _progress_operation(
            progress_path,
            "spinup_recession",
            interval_seconds=args.progress_interval_seconds,
            hydrology_model=hydrology_model,
            duration_days=spinup_recession_days,
        ):
            _advance_hydrology(
                hydrology,
                hydrology_model,
                spinup_recession_days * SECONDS_PER_DAY,
                0.0,
            )
            hydrology.update_runoff_field()
            router.run_one_step()
    _record_progress(
        progress_path,
        "spinup_completed",
        hydrology_model=hydrology_model,
        elapsed_spinup_days=spinup_days + spinup_recession_days,
        mean_core_wetness=float(
            np.mean(grid.at_node["soil__relative_wetness"][core])
        ),
    )
    space = SpaceLargeScaleEroder(
        grid,
        K_sed=args.k_sed,
        K_br=args.k_bedrock,
        F_f=0.0,
        phi=0.0,
        H_star=1.0,
        v_s=1.0,
        v_s_lake=1.0,
        m_sp=0.5,
        n_sp=1.0,
        sp_crit_sed=0.0,
        sp_crit_br=0.0,
    )
    weatherer = None
    hillslope = None
    if args.regolith_recovery == "weathering_taylor":
        weatherer = ExponentialWeatherer(
            grid,
            soil_production_maximum_rate=args.soil_production_maximum_rate,
            soil_production_decay_depth=args.soil_production_decay_depth,
        )
        hillslope = DepthDependentTaylorDiffuser(
            grid,
            soil_transport_velocity=args.soil_transport_velocity,
            soil_transport_decay_depth=args.soil_transport_decay_depth,
            slope_crit=args.critical_slope,
            dynamic_dt=True,
            if_unstable="raise",
        )
    initial_failed_material_cohesion = args.failed_material_cohesion
    if (
        args.include_pre_earthquake_monsoon
        and args.failed_material_cohesion is not None
    ):
        # Track pre-earthquake deposits without allowing the cohesion sweep to
        # alter the shared pre-earthquake trajectory. The requested failed
        # cohesion becomes active immediately before the mainshock baseline.
        initial_failed_material_cohesion = args.cohesion
    landslider = ShallowLandslider(
        grid,
        cohesion_eff=args.cohesion,
        failed_material_cohesion=initial_failed_material_cohesion,
        angle_int_frict=args.friction_angle,
        wetness_source="field",
        selection_method="probabilistic",
        proportion_method="conservative",
        newmark_logistic_intercept=args.newmark_logistic_intercept,
        newmark_logistic_slope=args.newmark_logistic_slope,
        newmark_logistic_reference_displacement=(
            args.newmark_logistic_reference_displacement
        ),
        newmark_logistic_max_probability=args.newmark_logistic_max_probability,
        random_seed=args.random_seed,
        time_shaking=args.shaking_seconds,
        compute_displacement=True,
        displacement_threshold=args.displacement_threshold,
        runout_source_mode="selected",
        runout_distance_model="claessens",
        runout_claessens_parameters={
            "fraction": args.claessens_fraction,
            "minimum_movement_slope": args.claessens_minimum_movement_slope,
        },
        split_by_width_config=_split_config(args),
    )
    runout = ShallowLandslideRunout(grid)
    deposition_critical_slope_degrees = (
        args.friction_angle
        if args.runout_deposition_critical_slope is None
        else args.runout_deposition_critical_slope
    )
    deposition_critical_slope_gradient = float(
        np.tan(np.radians(deposition_critical_slope_degrees))
    )
    pga_h = grid.at_node["earthquake__horizontal_pga"]
    pga_v = grid.at_node["earthquake__vertical_pga"]
    pga_h[core] = 0.0
    pga_v[core] = 0.0
    with _progress_operation(
        progress_path,
        "baseline_stability",
        interval_seconds=args.progress_interval_seconds,
        hydrology_model=hydrology_model,
    ):
        baseline = _evaluate(landslider, "Initial state", args.random_seed)
    _record_progress(
        progress_path,
        "baseline_evaluated",
        hydrology_model=hydrology_model,
        unstable_nodes=int(np.count_nonzero(baseline["unstable"][core])),
    )
    previous_unstable = baseline["unstable"].copy()
    elapsed_hydrology_days = spinup_days + spinup_recession_days
    elapsed_space_years = 0.0
    snapshots: list[dict] = []

    def refresh_after_terrain_change(
        routing_seconds: float, event_name: str, reason: str
    ) -> bool:
        with _progress_operation(
            progress_path,
            "terrain_hydrology_reconciliation",
            interval_seconds=args.progress_interval_seconds,
            hydrology_model=hydrology_model,
            event=event_name,
            reason=reason,
        ):
            pressure_reset = _reconcile_hydrology_after_runout(
                hydrology,
                hydrology_model,
                max(float(routing_seconds), 1.0),
                args.initial_wetness,
            )
            router.run_one_step()
            landslider.acknowledge_external_state_updated()
        return pressure_reset

    def _space_budget_state() -> dict[str, float]:
        soil_depth = grid.at_node["soil__depth"]
        soil_volume = float(np.sum(soil_depth[core]) * node_area)
        failed_fraction = (
            grid.at_node["soil__failed_material_fraction"]
            if "soil__failed_material_fraction" in grid.at_node
            else None
        )
        failed_volume = (
            0.0
            if failed_fraction is None
            else float(
                np.sum(soil_depth[core] * failed_fraction[core]) * node_area
            )
        )
        return {
            "soil_volume_m3": soil_volume,
            "failed_material_volume_m3": failed_volume,
        }

    def _empty_space_budget() -> dict[str, float]:
        state = _space_budget_state()
        return {
            "space_sediment_erosion_volume_m3": 0.0,
            "space_sediment_deposition_volume_m3": 0.0,
            "space_bedrock_erosion_volume_m3": 0.0,
            "space_suspended_export_volume_m3": 0.0,
            "space_bedload_export_volume_m3": 0.0,
            "space_total_export_volume_m3": 0.0,
            "space_sediment_mass_balance_residual_m3": 0.0,
            "space_initial_soil_volume_m3": state["soil_volume_m3"],
            "space_final_soil_volume_m3": state["soil_volume_m3"],
            "space_net_soil_volume_change_m3": 0.0,
            "space_soil_budget_residual_m3": 0.0,
            "space_initial_failed_material_volume_m3": state[
                "failed_material_volume_m3"
            ],
            "space_final_failed_material_volume_m3": state[
                "failed_material_volume_m3"
            ],
            "space_net_failed_material_volume_change_m3": 0.0,
        }

    def advance_space(
        years: float, event_name: str
    ) -> tuple[bool, dict[str, float]]:
        budget = _empty_space_budget()
        remaining = float(years)
        total_steps = int(np.ceil(years / args.space_dt_years))
        step_number = 0
        while remaining > 0.0:
            step_number += 1
            dt = min(args.space_dt_years, remaining)
            with _progress_operation(
                progress_path,
                "space_step",
                interval_seconds=args.progress_interval_seconds,
                hydrology_model=hydrology_model,
                event=event_name,
                step=step_number,
                total_steps=total_steps,
                step_years=dt,
                completed_fraction=round((step_number - 1) / total_steps, 4),
            ):
                grid.at_node["water__unit_flux_in"][:] = args.geomorphic_runoff
                router.run_one_step()
                soil_depth_before_space = grid.at_node["soil__depth"].copy()
                suspended_export, bedload_export = space.run_one_step(dt)
                landslider.update_failed_material_after_transport(
                    soil_depth_before_space,
                    grid.at_node["sediment__erosion_flux"] * dt,
                    grid.at_node["sediment__deposition_flux"] * dt,
                    deposited_failed_fraction=0.0,
                )
                budget["space_sediment_erosion_volume_m3"] += float(
                    np.sum(grid.at_node["sediment__erosion_flux"][core])
                    * dt
                    * node_area
                )
                budget["space_sediment_deposition_volume_m3"] += float(
                    np.sum(grid.at_node["sediment__deposition_flux"][core])
                    * dt
                    * node_area
                )
                budget["space_bedrock_erosion_volume_m3"] += float(
                    np.sum(grid.at_node["bedrock__erosion_flux"][core])
                    * dt
                    * node_area
                )
                budget["space_suspended_export_volume_m3"] += float(
                    suspended_export
                )
                budget["space_bedload_export_volume_m3"] += float(
                    bedload_export
                )
                if weatherer is not None:
                    weatherer.run_one_step()
                    hillslope.run_one_step(dt)
            remaining -= dt
        final_state = _space_budget_state()
        budget["space_total_export_volume_m3"] = (
            budget["space_suspended_export_volume_m3"]
            + budget["space_bedload_export_volume_m3"]
        )
        budget["space_sediment_mass_balance_residual_m3"] = (
            budget["space_sediment_erosion_volume_m3"]
            + budget["space_bedrock_erosion_volume_m3"]
            - budget["space_sediment_deposition_volume_m3"]
            - budget["space_total_export_volume_m3"]
        )
        budget["space_final_soil_volume_m3"] = final_state["soil_volume_m3"]
        budget["space_net_soil_volume_change_m3"] = (
            budget["space_final_soil_volume_m3"]
            - budget["space_initial_soil_volume_m3"]
        )
        budget["space_soil_budget_residual_m3"] = (
            budget["space_net_soil_volume_change_m3"]
            - (
                budget["space_sediment_deposition_volume_m3"]
                - budget["space_sediment_erosion_volume_m3"]
            )
        )
        budget["space_final_failed_material_volume_m3"] = final_state[
            "failed_material_volume_m3"
        ]
        budget["space_net_failed_material_volume_change_m3"] = (
            budget["space_final_failed_material_volume_m3"]
            - budget["space_initial_failed_material_volume_m3"]
        )
        if years > 0.0:
            pressure_reset = refresh_after_terrain_change(
                SECONDS_PER_DAY, event_name, "space_gap"
            )
            return pressure_reset, budget
        return False, budget

    schedule = pre_post_event_schedule(args)
    for forcing in schedule:
        _record_progress(
            progress_path,
            "event_started",
            hydrology_model=hydrology_model,
            trigger_number=forcing.trigger_number,
            total_triggers=len(schedule),
            completed_fraction=round((forcing.trigger_number - 1) / len(schedule), 4),
            event=forcing.name,
            space_gap_years=forcing.space_gap_years,
            hydrology_gap_days=forcing.hydrology_gap_days,
        )
        pressure_history_reset_in_gap = False
        space_budget = _empty_space_budget()
        if forcing.space_gap_years > 0.0:
            pressure_history_reset_in_gap, space_budget = advance_space(
                forcing.space_gap_years, forcing.name
            )
            elapsed_space_years += forcing.space_gap_years
        if forcing.hydrology_gap_days > 0.0:
            with _progress_operation(
                progress_path,
                "zero_input_hydrology_gap",
                interval_seconds=args.progress_interval_seconds,
                hydrology_model=hydrology_model,
                event=forcing.name,
                duration_days=forcing.hydrology_gap_days,
            ):
                _advance_hydrology(
                    hydrology,
                    hydrology_model,
                    forcing.hydrology_gap_days * SECONDS_PER_DAY,
                    0.0,
                )
                elapsed_hydrology_days += forcing.hydrology_gap_days
                hydrology.update_runoff_field()
                router.run_one_step()

        if (
            forcing.event_type == "earthquake"
            and args.failed_material_cohesion is not None
            and landslider.failed_material_cohesion
            != args.failed_material_cohesion
        ):
            landslider.failed_material_cohesion = args.failed_material_cohesion
            landslider._update_effective_cohesion()

        # This is the physical pre-trigger baseline after both gap processes.
        pga_h[core] = 0.0
        pga_v[core] = 0.0
        landslider.selection_method = (
            args.coseismic_selector
            if forcing.event_type == "earthquake"
            else "hydrologic"
        )
        with _progress_operation(
            progress_path,
            "pre_event_stability",
            interval_seconds=args.progress_interval_seconds,
            hydrology_model=hydrology_model,
            event=forcing.name,
        ):
            pre_event = _evaluate(
                landslider, f"Before {forcing.name}", args.random_seed
            )
        previous_unstable = pre_event["unstable"].copy()

        pga_h[core] = forcing.horizontal_pga
        pga_v[core] = forcing.vertical_pga
        if forcing.event_type == "storm" and rainfall_catalog is not None:
            event_intervals = rainfall_catalog[forcing.name]
        else:
            event_intervals = (
                RainfallInterval(
                    event=forcing.name,
                    interval_number=1,
                    start_seconds=0.0,
                    duration_seconds=forcing.duration_seconds,
                    rainfall_rate_m_per_s=forcing.recharge_rate,
                ),
            )

        event_soil_start = grid.at_node["soil__depth"].copy()
        newly_unstable = np.zeros(grid.number_of_nodes, dtype=bool)
        erosion = np.zeros(grid.number_of_nodes, dtype=float)
        deposition = np.zeros(grid.number_of_nodes, dtype=float)
        property_parts = []
        source_parts = []
        source_deposition_audit_parts = []
        rainfall_interval_records = []
        pressure_history_reset_after_runout = False
        state = None
        mobility = np.zeros(grid.number_of_nodes, dtype=float)
        claessens_audit = {
            key: None
            for key in (
                "runout_deposition_start_found",
                "runout_deposition_start_node",
                "runout_deposition_start_elevation",
                "runout_erosional_path_distance",
                "runout_vertical_drop",
                "runout_deposition_reach",
            )
        }

        for interval in event_intervals:
            input_rate = interval.rainfall_rate_m_per_s
            if rainfall_catalog is not None and forcing.event_type == "storm":
                input_rate *= (
                    args.rainfall_infiltration_fraction
                    if hydrology_model == "iverson"
                    else args.rainfall_recharge_fraction
                )
            if interval.duration_seconds > 0.0:
                with _progress_operation(
                    progress_path,
                    "storm_hydrology",
                    interval_seconds=args.progress_interval_seconds,
                    hydrology_model=hydrology_model,
                    event=forcing.name,
                    rainfall_interval=interval.interval_number,
                    duration_hours=interval.duration_seconds / SECONDS_PER_HOUR,
                    rainfall_rate_m_per_s=interval.rainfall_rate_m_per_s,
                    infiltration_or_recharge_m_per_s=input_rate,
                ):
                    _advance_hydrology(
                        hydrology,
                        hydrology_model,
                        interval.duration_seconds,
                        input_rate,
                    )
                    elapsed_hydrology_days += (
                        interval.duration_seconds / SECONDS_PER_DAY
                    )
                    hydrology.update_runoff_field()
                    router.run_one_step()

            with _progress_operation(
                progress_path,
                "event_stability_and_selection",
                interval_seconds=args.progress_interval_seconds,
                hydrology_model=hydrology_model,
                event=forcing.name,
                rainfall_interval=interval.interval_number,
                selection_method=landslider.selection_method,
            ):
                state = _evaluate(landslider, forcing.label, args.random_seed)
            interval_newly_unstable = state["unstable"] & ~previous_unstable
            if forcing.event_type == "earthquake":
                distances = np.asarray(state["newmark"], dtype=float)
                source_nodes = _selected_newmark_sources(
                    state["selected_labels"],
                    distances,
                    args.displacement_threshold,
                    has_shaking=(
                        forcing.horizontal_pga != 0.0
                        or forcing.vertical_pga != 0.0
                    ),
                )
                mobility = distances
                mobility_rule = "newmark_displacement"
            else:
                interval_newly_unstable, source_nodes = activated_candidate_sources(
                    state["selected_labels"], state["unstable"], previous_unstable
                )
                with _progress_operation(
                    progress_path,
                    "claessens_distance",
                    interval_seconds=args.progress_interval_seconds,
                    hydrology_model=hydrology_model,
                    event=forcing.name,
                    rainfall_interval=interval.interval_number,
                    source_nodes=int(source_nodes.size),
                ):
                    mobility = landslider._resolve_claessens_runout_distance(
                        source_nodes
                    )
                mobility_rule = "claessens_group_distance"

            newly_unstable |= interval_newly_unstable
            properties_part = _candidate_properties(landslider.results, source_nodes)
            properties_part["rainfall_interval"] = interval.interval_number
            property_parts.append(properties_part)
            source_parts.append(source_nodes)
            claessens_audit = {
                key: (
                    None
                    if landslider.results[key] is None
                    else landslider.results[key].copy()
                )
                for key in claessens_audit
            }
            with _progress_operation(
                progress_path,
                "runout_transport",
                interval_seconds=args.progress_interval_seconds,
                hydrology_model=hydrology_model,
                event=forcing.name,
                rainfall_interval=interval.interval_number,
                source_nodes=int(source_nodes.size),
            ):
                soil_depth_before_runout = grid.at_node["soil__depth"].copy()
                runout.run_one_step(
                    source_nodes=source_nodes,
                    runout_distance=mobility,
                    deposition_model=args.runout_deposition_model,
                    deposition_critical_slope=(
                        deposition_critical_slope_gradient
                        if args.runout_deposition_model == "bedrock"
                        else None
                    ),
                )
            interval_erosion = runout.results["erosion"].copy()
            interval_deposition = runout.results["deposition"].copy()
            source_deposition_audit_parts.append(
                _source_deposition_audit(
                    runout.results,
                    state["selected_labels"],
                    interval.interval_number,
                )
            )
            landslider.update_failed_material_after_runout(
                soil_depth_before_runout,
                interval_erosion,
                interval_deposition,
            )
            np.testing.assert_allclose(
                interval_erosion.sum(), interval_deposition.sum()
            )
            erosion += interval_erosion
            deposition += interval_deposition
            grid.at_node["topographic__elevation"][:] = (
                grid.at_node["bedrock__elevation"] + grid.at_node["soil__depth"]
            )
            interval_soil_change = runout.results["soil_depth_change"].copy()
            if np.any(~np.isclose(interval_soil_change, 0.0)):
                interval_pressure_reset = refresh_after_terrain_change(
                    interval.duration_seconds
                    if interval.duration_seconds > 0.0
                    else args.shaking_seconds,
                    forcing.name,
                    "runout",
                )
                pressure_history_reset_after_runout |= interval_pressure_reset
            else:
                interval_pressure_reset = False
                hydrology.update_runoff_field()
                router.run_one_step()
                landslider.acknowledge_external_state_updated()
            rainfall_interval_records.append(
                {
                    "interval_number": interval.interval_number,
                    "start_seconds": interval.start_seconds,
                    "duration_seconds": interval.duration_seconds,
                    "rainfall_rate_m_per_s": interval.rainfall_rate_m_per_s,
                    "hydrology_input_rate_m_per_s": input_rate,
                    "rainfall_depth_m": interval.rainfall_depth_m,
                    "is_storm": interval.is_storm,
                    "mean_core_wetness": float(np.mean(state["wetness"][core])),
                    "unstable_core_nodes": int(
                        np.count_nonzero(state["unstable"][core])
                    ),
                    "newly_unstable_core_nodes": int(
                        np.count_nonzero(interval_newly_unstable[core])
                    ),
                    "activated_landslide_regions": int(
                        properties_part["selected"].sum()
                    ),
                    "runout_source_nodes": int(source_nodes.size),
                    "runout_affected_nodes": int(
                        np.count_nonzero(interval_soil_change)
                    ),
                    "pressure_history_reset_after_runout": interval_pressure_reset,
                }
            )
            previous_unstable = _evaluate(
                landslider, f"After {forcing.name}", args.random_seed
            )["unstable"]

        properties = pd.concat(property_parts, ignore_index=True)
        source_nodes = np.concatenate(source_parts).astype(int, copy=False)
        soil_change = grid.at_node["soil__depth"] - event_soil_start

        snapshots.append(
            {
                "name": forcing.name,
                "label": forcing.label,
                "event_type": forcing.event_type,
                "observation": forcing.observation,
                "observation_year": forcing.observation_year,
                "hydrology_model": hydrology_model,
                "trigger_number": forcing.trigger_number,
                "mobility_rule": mobility_rule,
                "runout_deposition_model": args.runout_deposition_model,
                "runout_deposition_critical_slope_degrees": (
                    None
                    if args.runout_deposition_model == "endpoint"
                    else deposition_critical_slope_degrees
                ),
                "space_gap_years": forcing.space_gap_years,
                "hydrology_gap_days": forcing.hydrology_gap_days,
                "elapsed_space_years": elapsed_space_years,
                "elapsed_hydrology_days": elapsed_hydrology_days,
                "pressure_history_reset_in_gap": pressure_history_reset_in_gap,
                "pressure_history_reset_after_runout": pressure_history_reset_after_runout,
                "space_budget": space_budget,
                "wetness": state["wetness"],
                "factor_of_safety": state["factor_of_safety"],
                "unstable": state["unstable"],
                "newly_unstable": newly_unstable,
                "selected_labels": state["selected_labels"],
                "newmark": state["newmark"],
                "source_nodes": source_nodes,
                "source_deposition_audit": _combine_source_deposition_audits(
                    source_deposition_audit_parts
                ),
                "properties": properties,
                "runout_distance": np.asarray(mobility, dtype=float).copy(),
                "claessens_audit": claessens_audit,
                "rainfall_intervals": rainfall_interval_records,
                "erosion": erosion,
                "deposition": deposition,
                "event_soil_change": soil_change,
                "cumulative_soil_change": grid.at_node["soil__depth"] - initial_soil,
                "topographic_elevation": grid.at_node["topographic__elevation"].copy(),
                "failed_material_fraction": (
                    None
                    if "soil__failed_material_fraction" not in grid.at_node
                    else grid.at_node["soil__failed_material_fraction"].copy()
                ),
                "effective_cohesion": (
                    None
                    if "soil__effective_cohesion" not in grid.at_node
                    else grid.at_node["soil__effective_cohesion"].copy()
                ),
                "core_nodes": core.copy(),
                "node_area_m2": node_area,
                "expected_selected_regions": (
                    state["component_result"]["selection_metadata"]
                    .get("selection", {})
                    .get("expected_groups_selected")
                ),
            }
        )
        _record_progress(
            progress_path,
            "event_completed",
            hydrology_model=hydrology_model,
            trigger_number=forcing.trigger_number,
            event=forcing.name,
            total_triggers=len(schedule),
            completed_fraction=round(forcing.trigger_number / len(schedule), 4),
            physically_unstable_nodes=int(np.count_nonzero(state["unstable"][core])),
            newly_unstable_nodes=int(np.count_nonzero(newly_unstable[core])),
            candidate_regions=int(len(properties)),
            selected_regions=int(properties["selected"].sum()),
            runout_source_nodes=int(source_nodes.size),
            affected_nodes=int(np.count_nonzero(soil_change)),
            space_total_export_volume_m3=space_budget[
                "space_total_export_volume_m3"
            ],
            space_net_soil_volume_change_m3=space_budget[
                "space_net_soil_volume_change_m3"
            ],
        )

        # Shaking is event-local. The next gap and trigger start from zero PGA.
        pga_h[core] = 0.0
        pga_v[core] = 0.0

    np.testing.assert_allclose(
        grid.at_node["topographic__elevation"],
        grid.at_node["bedrock__elevation"] + grid.at_node["soil__depth"],
    )
    _record_progress(
        progress_path, "branch_completed", hydrology_model=hydrology_model
    )
    return snapshots, grid.shape


def _write_summary(path: Path, branches: dict[str, list[dict]]) -> None:
    rows = []
    for snapshots in branches.values():
        for item in snapshots:
            core = item["core_nodes"]
            source_displacement = item["newmark"][item["source_nodes"]]
            positive_displacement = source_displacement[
                np.isfinite(source_displacement) & (source_displacement > 0.0)
            ]
            maximum_source_newmark = (
                float(np.max(positive_displacement))
                if item["event_type"] == "earthquake" and positive_displacement.size
                else 0.0
            )
            rows.append(
                {
                    "hydrology_model": item["hydrology_model"],
                    "trigger_number": item["trigger_number"],
                    "event": item["name"],
                    "event_type": item["event_type"],
                    "mobility_rule": item["mobility_rule"],
                    "space_gap_years": item["space_gap_years"],
                    "hydrology_gap_days": item["hydrology_gap_days"],
                    "elapsed_space_years": item["elapsed_space_years"],
                    "elapsed_hydrology_days": item["elapsed_hydrology_days"],
                    "pressure_history_reset_in_gap": item[
                        "pressure_history_reset_in_gap"
                    ],
                    "pressure_history_reset_after_runout": item[
                        "pressure_history_reset_after_runout"
                    ],
                    **item["space_budget"],
                    "mean_core_wetness": float(np.mean(item["wetness"][core])),
                    "mean_core_factor_of_safety": float(
                        np.nanmean(item["factor_of_safety"][core])
                    ),
                    "unstable_core_nodes": int(
                        np.count_nonzero(item["unstable"][core])
                    ),
                    "newly_unstable_core_nodes": int(
                        np.count_nonzero(item["newly_unstable"][core])
                    ),
                    "activated_landslide_regions": int(
                        item["properties"]["selected"].sum()
                    ),
                    "candidate_landslide_regions": int(len(item["properties"])),
                    "expected_selected_regions": item[
                        "expected_selected_regions"
                    ],
                    "runout_source_nodes": int(item["source_nodes"].size),
                    "maximum_source_newmark_m": maximum_source_newmark,
                    "runout_affected_nodes": int(
                        np.count_nonzero(item["event_soil_change"])
                    ),
                    "erosion_volume_m3": float(
                        item["erosion"].sum() * item["node_area_m2"]
                    ),
                    "deposition_volume_m3": float(
                        item["deposition"].sum() * item["node_area_m2"]
                    ),
                    "cumulative_changed_soil_nodes": int(
                        np.count_nonzero(
                            ~np.isclose(item["cumulative_soil_change"], 0.0)
                        )
                    ),
                    "failed_material_core_nodes": (
                        0
                        if item["failed_material_fraction"] is None
                        else int(
                            np.count_nonzero(
                                item["failed_material_fraction"][core] > 0.0
                            )
                        )
                    ),
                    "mean_core_failed_material_fraction": (
                        ""
                        if item["failed_material_fraction"] is None
                        else float(
                            np.mean(item["failed_material_fraction"][core])
                        )
                    ),
                    "mean_core_effective_cohesion_pa": (
                        ""
                        if item["effective_cohesion"] is None
                        else float(np.mean(item["effective_cohesion"][core]))
                    ),
                    "minimum_core_effective_cohesion_pa": (
                        ""
                        if item["effective_cohesion"] is None
                        else float(np.min(item["effective_cohesion"][core]))
                    ),
                    "runout_deposition_model": item["runout_deposition_model"],
                    "runout_deposition_critical_slope_degrees": (
                        ""
                        if item["runout_deposition_critical_slope_degrees"] is None
                        else item["runout_deposition_critical_slope_degrees"]
                    ),
                }
            )
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_rainfall_interval_summary(
    path: Path, branches: dict[str, list[dict]]
) -> None:
    """Write hydrologic and failure response at every generated interval."""
    rows = []
    for model, snapshots in branches.items():
        for item in snapshots:
            if item["event_type"] != "storm":
                continue
            for interval in item["rainfall_intervals"]:
                rows.append(
                    {
                        "hydrology_model": model,
                        "event": item["name"],
                        **interval,
                    }
                )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_snapshots(
    path: Path, branches: dict[str, list[dict]], shape: tuple[int, int]
) -> None:
    arrays = {"grid_shape": np.asarray(shape, dtype=int)}
    for model, snapshots in branches.items():
        for item in snapshots:
            for key in (
                "wetness",
                "factor_of_safety",
                "unstable",
                "newly_unstable",
                "selected_labels",
                "newmark",
                "erosion",
                "deposition",
                "event_soil_change",
                "cumulative_soil_change",
                "topographic_elevation",
            ):
                arrays[f"{model}__{item['name']}__{key}"] = np.asarray(item[key])
            for key in ("failed_material_fraction", "effective_cohesion"):
                if item[key] is not None:
                    arrays[f"{model}__{item['name']}__{key}"] = np.asarray(
                        item[key]
                    )
            arrays[f"{model}__{item['name']}__source_nodes"] = item["source_nodes"]
            arrays[f"{model}__{item['name']}__runout_distance"] = item[
                "runout_distance"
            ]
            for audit_name, values in item["source_deposition_audit"].items():
                arrays[f"{model}__{item['name']}__{audit_name}"] = np.asarray(values)
            for audit_name, values in item["claessens_audit"].items():
                if values is not None:
                    arrays[f"{model}__{item['name']}__{audit_name}"] = values
            arrays[f"{model}__{item['name']}__pressure_history_reset_in_gap"] = (
                np.asarray(item["pressure_history_reset_in_gap"])
            )
            arrays[f"{model}__{item['name']}__pressure_history_reset_after_runout"] = (
                np.asarray(item["pressure_history_reset_after_runout"])
            )
    np.savez_compressed(path, **arrays)


def _write_paper_map_bundle(
    path: Path,
    model: str,
    snapshots: list[dict],
    shape: tuple[int, int],
) -> None:
    """Write only the spatial fields needed by the paper sequence map."""
    mainshock_index = next(
        index
        for index, item in enumerate(snapshots)
        if item["event_type"] == "earthquake"
    )
    mainshock = snapshots[mainshock_index]
    postseismic = [
        item
        for item in snapshots[mainshock_index + 1 :]
        if item["event_type"] == "storm"
    ]
    if not postseismic:
        raise RuntimeError("Paper map bundle requires a postseismic storm")
    first_postseismic = postseismic[0]
    final_postseismic = postseismic[-1]

    elevation = np.asarray(
        mainshock["topographic_elevation"], dtype=np.float32
    ).reshape(shape)
    grid_spacing_m = float(np.sqrt(mainshock["node_area_m2"]))
    hillshade = LightSource(azdeg=315.0, altdeg=45.0).hillshade(
        elevation,
        vert_exag=1.0,
        dx=grid_spacing_m,
        dy=grid_spacing_m,
    )
    arrays = {
        "schema_version": np.asarray(1, dtype=np.int16),
        "hydrology_model": np.asarray(model),
        "grid_shape": np.asarray(shape, dtype=np.int32),
        "grid_spacing_m": np.asarray(grid_spacing_m, dtype=np.float32),
        "x_coordinates_m": np.arange(shape[1], dtype=np.float32)
        * grid_spacing_m,
        "y_coordinates_m": np.arange(shape[0], dtype=np.float32)
        * grid_spacing_m,
        "hillshade_uint8": np.round(
            np.clip(hillshade, 0.0, 1.0) * 255.0
        ).astype(np.uint8),
        "mainshock_event": np.asarray(mainshock["name"]),
        "mainshock_erosion_depth_m": np.asarray(
            mainshock["erosion"], dtype=np.float32
        ).reshape(shape),
        "mainshock_deposition_depth_m": np.asarray(
            mainshock["deposition"], dtype=np.float32
        ).reshape(shape),
        "first_postseismic_event": np.asarray(first_postseismic["name"]),
        "first_postseismic_selected_mask": np.asarray(
            first_postseismic["selected_labels"] > 0, dtype=np.uint8
        ).reshape(shape),
        "final_postseismic_event": np.asarray(final_postseismic["name"]),
        "final_postseismic_selected_mask": np.asarray(
            final_postseismic["selected_labels"] > 0, dtype=np.uint8
        ).reshape(shape),
    }
    np.savez_compressed(path, **arrays)


def _write_parameter_manifest(
    path: Path,
    args: argparse.Namespace,
    shape: tuple[int, int],
    models: tuple[str, ...],
) -> None:
    events = []
    for event in pre_post_event_schedule(args):
        runout = (
            {
                "rule": "nodewise_newmark_displacement",
                "minimum_source_displacement_m": args.displacement_threshold,
                "maximum_runout_displacement_m": None,
                "maximum_note": "No fixed cap; computed independently at each source node",
            }
            if event.event_type == "earthquake"
            else {
                "rule": "claessens_2007_group_distance",
                "deposition_reach_fraction": args.claessens_fraction,
                "minimum_movement_slope_degrees": (
                    args.claessens_minimum_movement_slope
                ),
            }
        )
        events.append(
            {
                **event.__dict__,
                "runout": runout,
                "selection_method": (
                    "probabilistic/conservative"
                    if event.event_type == "earthquake"
                    else "hydrologic critical-wetness weighting (uncalibrated)"
                ),
            }
        )
    manifest = {
        "sequence": " → ".join(event["label"] for event in events),
        "grid_shape": list(shape),
        "hydrology_models": list(models),
        "shared_stability_and_regolith": {
            "source": "Ghoshal et al. (2026), doi:10.1029/2026JF009250",
            "cohesion_pa": args.cohesion,
            "failed_material_cohesion_pa": args.failed_material_cohesion,
            "failed_material_cohesion_activation": (
                "immediately_before_mainshock"
                if args.include_pre_earthquake_monsoon
                and args.failed_material_cohesion is not None
                else "from_initialization"
            ),
            "failed_to_intact_cohesion_ratio": (
                None
                if args.failed_material_cohesion is None or args.cohesion == 0.0
                else args.failed_material_cohesion / args.cohesion
            ),
            "coseismic_selector": args.coseismic_selector,
            "newmark_logistic": {
                "intercept": args.newmark_logistic_intercept,
                "slope": args.newmark_logistic_slope,
                "reference_displacement_m": (
                    args.newmark_logistic_reference_displacement
                ),
                "maximum_probability": args.newmark_logistic_max_probability,
                "calibration": "Jibson-shaped external prior; not Nepal-calibrated",
            },
            "friction_angle_degrees": args.friction_angle,
            "initial_relative_wetness": args.initial_wetness,
            "soil_depth_distribution": args.soil_depth_distribution,
            "maximum_soil_depth_m": args.max_soil_depth,
            "random_seed": args.random_seed,
        },
        "kde_splitter": {
            "enabled": not args.disable_kde,
            "bundle": str(args.kde_bundle),
            "inventory_csv": str(
                getattr(args, "kde_inventory", DEFAULT_INVENTORY)
            ),
            "zonal_stats_csv": str(
                getattr(args, "kde_zonal_stats", DEFAULT_ZONAL_STATS)
            ),
            "empirical_shape_constraints": ["length_m", "width_m"],
            "excluded_as_independent_comparison_metrics": [
                "length_m", "width_m"
            ],
        },
        "runout_deposition": {
            "model": args.runout_deposition_model,
            "critical_slope_degrees": (
                args.friction_angle
                if args.runout_deposition_critical_slope is None
                else args.runout_deposition_critical_slope
            ),
            "critical_slope_gradient": (
                None
                if args.runout_deposition_model == "endpoint"
                else float(
                    np.tan(
                        np.radians(
                            args.friction_angle
                            if args.runout_deposition_critical_slope is None
                            else args.runout_deposition_critical_slope
                        )
                    )
                )
            ),
        },
        "hydrologic_spinup": {
            "duration_days": args.spinup_days,
            "infiltration_or_recharge_m_per_s": args.spinup_infiltration,
            "recession_days": args.spinup_recession_days,
            "note": (
                "Spin-up establishes antecedent hydrologic state before the "
                "pre-earthquake monsoon and is not counted as a landslide event."
            ),
        },
        "rainfall_forcing": {
            "mode": args.storm_forcing,
            "landlab_component": (
                "PrecipitationDistribution"
                if args.storm_forcing == "landlab_uniform"
                else None
            ),
            "generated_monsoon_window_days": args.generated_monsoon_days,
            "mean_storm_duration_hours": (
                args.generated_mean_storm_duration_hours
            ),
            "mean_interstorm_duration_hours": (
                args.generated_mean_interstorm_duration_hours
            ),
            "mean_storm_depth_mm": args.generated_mean_storm_depth_mm,
            "maximum_evaluation_interval_hours": (
                args.generated_maximum_interval_hours
            ),
            "generator_seed": args.storm_generator_seed,
            "iverson_infiltration_fraction": args.rainfall_infiltration_fraction,
            "gdp_recharge_fraction": args.rainfall_recharge_fraction,
            "catalog_file": (
                "landlab_rainfall_catalog.csv"
                if args.storm_forcing == "landlab_uniform"
                else None
            ),
            "calibration_status": "diagnostic; not calibrated to Nepal rainfall",
        },
        "geomorphic_recovery": {
            "model": args.regolith_recovery,
            "space_sediment_erodibility": args.k_sed,
            "space_bedrock_erodibility": args.k_bedrock,
            "soil_production_maximum_rate_m_per_year": (
                args.soil_production_maximum_rate
            ),
            "soil_production_decay_depth_m": args.soil_production_decay_depth,
            "soil_transport_velocity_m_per_year": args.soil_transport_velocity,
            "soil_transport_decay_depth_m": args.soil_transport_decay_depth,
            "critical_slope": args.critical_slope,
        },
        "pga": {
            "source": "Ghoshal et al. (2026) repository Nepal configuration",
            "mainshock_horizontal_g": args.horizontal_pga,
            "mainshock_vertical_g": args.vertical_pga,
            "distribution": "uniform",
        },
        "important_limits": [
            (
                "Landlab rainfall is stochastic and diagnostic, not reconstructed "
                "or calibrated Nepal rainfall."
                if args.storm_forcing == "landlab_uniform"
                else "Recharge pulses are prescribed, not reconstructed rainfall."
            ),
            "Rainfall-to-infiltration/recharge fractions are fixed loss adapters, not a surface-water balance.",
            "Roback inventory includes aftershock-period failures, but the model run includes only the mainshock.",
            "Hydrologic selection weights are not occurrence-calibrated.",
            "Iverson pressure history is reset after terrain-changing runout, including within a generated monsoon window.",
        ],
        "events": events,
    }
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def _inventory_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _inventory_float(row: dict[str, str], *column_names: str) -> float:
    """Read one numeric inventory field while accepting known GIS casing."""
    for name in column_names:
        value = row.get(name)
        if value not in (None, ""):
            return float(value)
    raise KeyError(
        f"none of {column_names!r} are present in inventory columns "
        f"{tuple(row)}"
    )


def _write_selected_region_tables(
    output_dir: Path, branches: dict[str, list[dict]]
) -> None:
    """Write one analysis-ready selected-landslide table for every event."""
    for model, snapshots in branches.items():
        for item in snapshots:
            selected = item["properties"].loc[item["properties"]["selected"]].copy()
            selected.insert(0, "event_type", item["event_type"])
            selected.insert(0, "trigger_number", item["trigger_number"])
            selected.insert(0, "event", item["name"])
            selected.insert(0, "hydrology_model", model)
            selected.to_csv(
                output_dir / f"{model}__{item['name']}__selected_regions.csv",
                index=False,
            )


def _linear_distribution_distances(model_values, observed_values) -> tuple[float, float]:
    """Return KS and joint-range-normalized Wasserstein distances."""
    model = np.asarray(model_values, dtype=float)
    observed = np.asarray(observed_values, dtype=float)
    model = model[np.isfinite(model)]
    observed = observed[np.isfinite(observed)]
    if not model.size or not observed.size:
        return np.nan, np.nan
    ks = float(ks_2samp(model, observed, method="auto").statistic)
    pooled_min = float(min(model.min(), observed.min()))
    pooled_range = float(max(model.max(), observed.max()) - pooled_min)
    if pooled_range == 0.0:
        return ks, 0.0
    wasserstein = float(
        wasserstein_distance(
            (model - pooled_min) / pooled_range,
            (observed - pooled_min) / pooled_range,
        )
    )
    return ks, wasserstein


def _mapped_observed_populations(args: argparse.Namespace) -> dict[str, list[dict]]:
    """Join mapped-inventory source labels to their zonal terrain statistics."""
    inventory = _inventory_rows(args.mapped_inventory)
    zonal = _inventory_rows(args.mapped_zonal_stats)
    source_by_oid = {
        int(float(row["OID"])): row["name"]
        for row in inventory
        if row.get("OID") and row.get("name")
    }
    aliases = {
        getattr(args, "mapped_postseismic_name", "Jones2021_ASM"): "postseismic",
        getattr(args, "mapped_coseismic_name", "Roback2017_Gorkha"): "coseismic",
    }
    populations = {"postseismic": [], "coseismic": []}
    for row in zonal:
        # The zonal table's OID_ is its own row id; FID links back to the
        # inventory OID (and avoids the one-row offset between those fields).
        oid = int(float(row.get("FID", row.get("OID", row.get("OID_")))))
        population = aliases.get(source_by_oid.get(oid))
        if population is None:
            continue
        populations[population].append(
            {
                "area": float(row["Area_m2"]),
                "median_elevation": float(row["Elevation_mean"]),
                "median_slope": float(row["Slope_deg_mean"]),
                "mean_aspect": float(row["Aspect_deg_median"]),
            }
        )
    return populations


def _write_inventory_comparisons(
    output_dir: Path, args: argparse.Namespace, branches: dict[str, list[dict]]
) -> None:
    jones = _inventory_rows(args.jones_inventory)
    roback = _inventory_rows(args.roback_inventory)
    jones_by_year = {
        year: [row for row in jones if int(float(row["Monsoon_Ye"])) == year]
        for year in range(2014, 2018)
    }
    comparison_rows = []
    for model, snapshots in branches.items():
        seismic = [item for item in snapshots if item["event_type"] == "earthquake"]
        seismic_selected = sum(int(item["properties"]["selected"].sum()) for item in seismic)
        seismic_areas = np.concatenate(
            [
                item["properties"].loc[item["properties"]["selected"], "area"].to_numpy()
                for item in seismic
            ]
        ) if seismic else np.asarray([])
        observed_seismic_areas = np.asarray(
            [float(item["Area_m2"]) for item in roback]
        )
        seismic_area_ks, seismic_area_wasserstein = _linear_distribution_distances(
            seismic_areas, observed_seismic_areas
        )
        seismic_elevations = np.concatenate(
            [
                item["properties"]
                .loc[item["properties"]["selected"], "median_elevation"]
                .to_numpy()
                for item in seismic
            ]
        ) if seismic else np.asarray([])
        seismic_slopes = np.concatenate(
            [
                item["properties"]
                .loc[item["properties"]["selected"], "median_slope"]
                .to_numpy()
                for item in seismic
            ]
        ) if seismic else np.asarray([])
        elevation_ks, elevation_wasserstein = _linear_distribution_distances(
            seismic_elevations,
            [_inventory_float(item, "mean_elev", "Mean_elev") for item in roback],
        )
        slope_ks, slope_wasserstein = _linear_distribution_distances(
            seismic_slopes,
            [_inventory_float(item, "Mean_slope", "mean_slope") for item in roback],
        )
        comparison_rows.append(
            {
                "hydrology_model": model,
                "comparison_population": "25 Apr 2015 mainshock model vs pooled observed seismic inventory",
                "comparison_status": "available",
                "observed_source": f"Roback et al. (2018), {args.roback_inventory.stem} (includes aftershock period)",
                "observed_regions": len(roback),
                "model_regions": seismic_selected,
                "observed_median_area_m2": float(np.median([float(x["Area_m2"]) for x in roback])),
                "model_median_area_m2": float(np.median(seismic_areas)) if seismic_areas.size else np.nan,
                "area_ks": seismic_area_ks,
                "area_wasserstein_normalized": seismic_area_wasserstein,
                "elevation_ks": elevation_ks,
                "elevation_wasserstein_normalized": elevation_wasserstein,
                "slope_ks": slope_ks,
                "slope_wasserstein_normalized": slope_wasserstein,
            }
        )
        for item in snapshots:
            if item["event_type"] != "storm":
                continue
            selected = item["properties"].loc[item["properties"]["selected"]]
            observation_year = item["observation_year"]
            observed = jones_by_year.get(observation_year)
            if observed is None:
                comparison_rows.append(
                    {
                        "hydrology_model": model,
                        "comparison_population": f"{observation_year} monsoon",
                        "comparison_status": "observed_year_unavailable",
                        "observed_source": (
                            "Jones et al. (2021); no inventory record for "
                            f"{observation_year}"
                        ),
                        "observed_regions": np.nan,
                        "model_regions": len(selected),
                        "observed_median_area_m2": np.nan,
                        "model_median_area_m2": (
                            float(selected["area"].median())
                            if len(selected)
                            else np.nan
                        ),
                        "area_ks": np.nan,
                        "area_wasserstein_normalized": np.nan,
                        "elevation_ks": np.nan,
                        "elevation_wasserstein_normalized": np.nan,
                        "slope_ks": np.nan,
                        "slope_wasserstein_normalized": np.nan,
                    }
                )
                continue
            observed_areas = np.asarray(
                [float(row["SHAPE_Area"]) for row in observed]
            )
            model_areas = selected["area"].to_numpy(float)
            area_ks, area_wasserstein = _linear_distribution_distances(
                model_areas, observed_areas
            )
            comparison_rows.append(
                {
                    "hydrology_model": model,
                    "comparison_population": f"{observation_year} monsoon",
                    "comparison_status": "available",
                    "observed_source": "Jones et al. (2021)",
                    "observed_regions": len(observed),
                    "model_regions": len(selected),
                    "observed_median_area_m2": float(np.median([float(x["SHAPE_Area"]) for x in observed])) if observed else np.nan,
                    "model_median_area_m2": float(selected["area"].median()) if len(selected) else np.nan,
                    "area_ks": area_ks,
                    "area_wasserstein_normalized": area_wasserstein,
                    "elevation_ks": "",
                    "elevation_wasserstein_normalized": "",
                    "slope_ks": "",
                    "slope_wasserstein_normalized": "",
                }
            )
    with (output_dir / "roback_jones_event_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows(comparison_rows)


def _postseismic_excess_rows(event, background, metric):
    """Retained helper for older notebooks and focused experiment tests."""
    rows = []
    for model, snapshots in event.items():
        controls = {item["name"]: item for item in background[model]}
        for item in snapshots:
            if item["event_type"] != "storm":
                continue
            control = controls[item["name"]]
            def value(snapshot):
                if metric == "activated_landslide_regions":
                    return float(snapshot["properties"]["selected"].sum())
                return float(snapshot[metric])
            event_value, background_value = value(item), value(control)
            rows.append({
                "hydrology_model": model,
                "event": item["name"],
                "postseismic_excess": event_value - background_value,
                "event_to_background_ratio": (
                    event_value / background_value if background_value else np.nan
                ),
            })
    return rows


def _plot_spatial(path: Path, snapshots: list[dict], shape: tuple[int, int]) -> None:
    columns = len(snapshots)
    has_strength_memory = any(
        item["effective_cohesion"] is not None for item in snapshots
    )
    rows = 8 if has_strength_memory else 6
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.5 * columns, 25 if has_strength_memory else 19),
        layout="constrained",
        squeeze=False,
    )
    binary = ListedColormap(["#f5f5f5", "#b2182b"])
    selected = ListedColormap(["#f5f5f5", "#6a3d9a"])
    change_limit = max(
        np.nanpercentile(
            np.abs(np.concatenate([x["cumulative_soil_change"] for x in snapshots])),
            99.5,
        ),
        1.0e-9,
    )
    erosion_limit = max(
        np.nanpercentile(np.concatenate([x["erosion"] for x in snapshots]), 99.5),
        1.0e-9,
    )
    deposition_limit = max(
        np.nanpercentile(np.concatenate([x["deposition"] for x in snapshots]), 99.5),
        1.0e-9,
    )
    row_images = []
    for col, item in enumerate(snapshots):
        panels = (
            (item["wetness"], "Relative wetness", "Blues", dict(vmin=0.0, vmax=1.0)),
            (
                item["newly_unstable"],
                "Newly unstable",
                binary,
                dict(vmin=0.0, vmax=1.0),
            ),
            (
                item["selected_labels"] > 0,
                "Selected region footprint",
                selected,
                dict(vmin=0.0, vmax=1.0),
            ),
            (
                item["erosion"],
                "Runout erosion (m)",
                "Reds",
                dict(vmin=0.0, vmax=erosion_limit),
            ),
            (
                item["deposition"],
                "Runout deposition (m)",
                "Blues",
                dict(vmin=0.0, vmax=deposition_limit),
            ),
            (
                item["cumulative_soil_change"],
                "Cumulative soil change (m)",
                "RdBu",
                dict(
                    norm=TwoSlopeNorm(
                        vmin=-change_limit, vcenter=0.0, vmax=change_limit
                    )
                ),
            ),
        )
        if has_strength_memory:
            panels += (
                (
                    item["failed_material_fraction"],
                    "Failed-material fraction",
                    "magma",
                    dict(vmin=0.0, vmax=1.0),
                ),
                (
                    np.asarray(item["effective_cohesion"], dtype=float) / 1000.0,
                    "Effective cohesion (kPa)",
                    "viridis",
                    dict(
                        vmin=min(
                            np.nanmin(
                                np.asarray(snapshot["effective_cohesion"], dtype=float)
                            )
                            for snapshot in snapshots
                        )
                        / 1000.0,
                        vmax=max(
                            np.nanmax(
                                np.asarray(snapshot["effective_cohesion"], dtype=float)
                            )
                            for snapshot in snapshots
                        )
                        / 1000.0,
                    ),
                ),
            )
        for row, (values, label, cmap, kwargs) in enumerate(panels):
            image = axes[row, col].imshow(
                np.asarray(values, dtype=float).reshape(shape),
                origin="lower",
                cmap=cmap,
                interpolation="nearest",
                **kwargs,
            )
            if col == 0:
                row_images.append(image)
                axes[row, col].set_ylabel(label)
            if row == 0:
                selected_region_count = np.unique(
                    item["selected_labels"][item["selected_labels"] > 0]
                ).size
                axes[row, col].set_title(
                    f"{item['label']}\n"
                    f"new={np.count_nonzero(item['newly_unstable'][item['core_nodes']]):,}; "
                    f"selected={selected_region_count:,}\n"
                    f"activated={int(item['properties']['selected'].sum()):,}; "
                    f"sources={item['source_nodes'].size:,}",
                    fontsize=10,
                )
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
    colorbar_rows = (0, 3, 4, 5, 6, 7) if has_strength_memory else (0, 3, 4, 5)
    for row in colorbar_rows:
        fig.colorbar(row_images[row], ax=axes[row, :], shrink=0.85)
    fig.suptitle(
        f"Nepal 2014–2017 Gorkha trigger sequence "
        f"({snapshots[0]['hydrology_model'].upper()})\n"
        "Newmark earthquake mobility; Claessens monsoon mobility; SPACE between events"
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_timeseries(path: Path, branches: dict[str, list[dict]]) -> None:
    first = next(iter(branches.values()))
    labels = [item["label"].replace("Trigger ", "T") for item in first]
    x = np.arange(len(first))
    has_strength_memory = any(
        item["effective_cohesion"] is not None
        for snapshots in branches.values()
        for item in snapshots
    )
    ncols = 4 if has_strength_memory else 3
    fig, axes = plt.subplots(
        2, ncols, figsize=(20 if has_strength_memory else 15, 8),
        layout="constrained",
    )
    extractors = (
        (
            lambda item, core: float(np.mean(item["wetness"][core])),
            "Mean relative wetness",
        ),
        (
            lambda item, core: float(np.nanmean(item["factor_of_safety"][core])),
            "Mean factor of safety",
        ),
        (
            lambda item, core: int(np.count_nonzero(item["newly_unstable"][core])),
            "Newly unstable core nodes",
        ),
        (lambda item, core: item["source_nodes"].size, "Runout source nodes"),
        (
            lambda item, core: int(np.count_nonzero(item["event_soil_change"])),
            "Runout-affected nodes",
        ),
        (
            lambda item, core: item["erosion"].sum() * item["node_area_m2"],
            "Runout erosion volume (m³)",
        ),
    )
    if has_strength_memory:
        extractors += (
            (
                lambda item, core: int(
                    np.count_nonzero(item["failed_material_fraction"][core] > 0.0)
                ),
                "Core nodes containing failed material",
            ),
            (
                lambda item, core: float(
                    np.mean(item["effective_cohesion"][core]) / 1000.0
                ),
                "Mean core effective cohesion (kPa)",
            ),
        )
    colors = {"gdp": "#2166ac", "iverson": "#b2182b"}
    for axis, (extract, title) in zip(axes.ravel(), extractors):
        for model, snapshots in branches.items():
            values = [extract(item, item["core_nodes"]) for item in snapshots]
            axis.plot(
                x, values, "o-", linewidth=2, color=colors[model], label=model.upper()
            )
            axis.set_xticks(x, labels, rotation=20, ha="right")
            axis.set_title(title)
            axis.grid(alpha=0.25)
            axis.legend()
    fig.suptitle("GDP–Iverson comparison through the 2014–2017 Gorkha triggers")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_method_differences(
    path: Path, branches: dict[str, list[dict]], shape: tuple[int, int]
) -> None:
    """Plot spatial Iverson-minus-GDP differences at each trigger."""
    gdp = branches["gdp"]
    iverson = branches["iverson"]
    columns = len(gdp)
    fig, axes = plt.subplots(
        3, columns, figsize=(4 * columns, 10), layout="constrained", squeeze=False
    )
    wetness_differences = [
        iv["wetness"] - gd["wetness"] for gd, iv in zip(gdp, iverson)
    ]
    soil_differences = [
        iv["cumulative_soil_change"] - gd["cumulative_soil_change"]
        for gd, iv in zip(gdp, iverson)
    ]
    wetness_limit = max(
        max(float(np.nanmax(np.abs(values))) for values in wetness_differences),
        1.0e-9,
    )
    soil_limit = max(
        max(float(np.nanmax(np.abs(values))) for values in soil_differences),
        1.0e-9,
    )
    images = []
    for column, (gdp_item, iverson_item) in enumerate(zip(gdp, iverson)):
        instability_difference = iverson_item["newly_unstable"].astype(int) - gdp_item[
            "newly_unstable"
        ].astype(int)
        panels = (
            (
                wetness_differences[column],
                "Relative wetness difference",
                TwoSlopeNorm(vmin=-wetness_limit, vcenter=0.0, vmax=wetness_limit),
            ),
            (
                instability_difference,
                "New-instability difference",
                TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0),
            ),
            (
                soil_differences[column],
                "Cumulative soil-change difference (m)",
                TwoSlopeNorm(vmin=-soil_limit, vcenter=0.0, vmax=soil_limit),
            ),
        )
        for row, (values, label, norm) in enumerate(panels):
            image = axes[row, column].imshow(
                np.asarray(values, dtype=float).reshape(shape),
                origin="lower",
                cmap="RdBu",
                norm=norm,
                interpolation="nearest",
            )
            if column == 0:
                images.append(image)
                axes[row, column].set_ylabel(label)
            if row == 0:
                axes[row, column].set_title(gdp_item["label"])
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
    for row, image in enumerate(images):
        label = "Iverson only (+1), GDP only (-1)" if row == 1 else "Iverson − GDP"
        fig.colorbar(image, ax=axes[row, :], shrink=0.85, label=label)
    fig.suptitle("Spatial effects of hydrology choice through successive monsoons")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_distributions(path: Path, branches: dict[str, list[dict]]) -> None:
    figure, axes = plt.subplots(
        len(branches), 1, figsize=(14, 4 * len(branches)),
        layout="constrained", squeeze=False,
    )
    for axis, (model, snapshots) in zip(axes[:, 0], branches.items()):
        values, labels = [], []
        for item in snapshots:
            selected = item["properties"].loc[item["properties"]["selected"], "area"]
            values.append(selected.to_numpy() if len(selected) else np.asarray([np.nan]))
            labels.append(item["label"])
        axis.boxplot(values, tick_labels=labels, showfliers=False)
        axis.set_yscale("log")
        axis.set_ylabel("Selected-region area (m²)")
        axis.set_title(f"{model.upper()} selected-region distributions")
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _ecdf(values) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    values = np.sort(values[np.isfinite(values)])
    if values.size == 0:
        return values, values
    return values, np.arange(1, values.size + 1, dtype=float) / values.size


def _plot_observed_distributions(
    output_dir: Path,
    args: argparse.Namespace,
    branches: dict[str, list[dict]],
) -> None:
    """Plot coseismic and rainfall observations as separate comparisons."""
    roback = _inventory_rows(args.roback_inventory)
    mapped_jones = _mapped_observed_populations(args)["postseismic"]
    coseismic_metrics = (
        ("area", ("Area_m2",), "Region area (m²)", True),
        ("median_elevation", ("mean_elev", "Mean_elev"), "Elevation (m)", False),
        ("median_slope", ("Mean_slope", "mean_slope"), "Slope (degrees)", False),
    )
    colors = {"gdp": "#2166ac", "iverson": "#b2182b"}
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    for axis, (model_column, observed_columns, label, logarithmic) in zip(
        axes, coseismic_metrics
    ):
        observed_x, observed_y = _ecdf(
            [_inventory_float(row, *observed_columns) for row in roback]
        )
        axis.step(
            observed_x, observed_y, where="post", color="black", linewidth=2.5,
            label=f"Roback observed (n={observed_x.size})",
        )
        for model, snapshots in branches.items():
            mainshock = next(
                item for item in snapshots if item["name"] == "gorkha_mainshock"
            )
            selected = mainshock["properties"].loc[
                mainshock["properties"]["selected"], model_column
            ]
            model_x, model_y = _ecdf(selected)
            axis.step(
                model_x, model_y, where="post", linewidth=2,
                color=colors[model], label=f"{model.upper()} model (n={model_x.size})",
            )
        if logarithmic:
            axis.set_xscale("log")
        axis.set_xlabel(label)
        axis.set_ylabel("Empirical cumulative proportion")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    figure.suptitle(
        f"Coseismic population: modeled mainshock versus {args.roback_inventory.stem}\n"
        "Observed inventory includes aftershock-period failures"
    )
    figure.savefig(
        output_dir / "gorkha_sequence_coseismic_observed_distributions.png", dpi=180
    )
    plt.close(figure)

    jones = _inventory_rows(args.jones_inventory)
    years = tuple(range(2014, 2018))
    rainfall_metrics = (
        ("area", "Region area (m²)", True),
        ("median_elevation", "Elevation (m)", False),
        ("median_slope", "Slope (degrees)", False),
    )
    figure, axes = plt.subplots(
        len(rainfall_metrics),
        len(years),
        figsize=(18, 12),
        layout="constrained",
        squeeze=False,
    )
    for row_index, (column, label, logarithmic) in enumerate(rainfall_metrics):
        for axis, year in zip(axes[row_index], years):
            if column == "area":
                observed = [
                    float(item["SHAPE_Area"])
                    for item in jones
                    if int(float(item["Monsoon_Ye"])) == year
                ]
                observed_label = f"Jones {year} mapped"
            else:
                observed = [item[column] for item in mapped_jones]
                observed_label = "Jones mapped (all years)"
            observed_x, observed_y = _ecdf(observed)
            axis.step(
                observed_x,
                observed_y,
                where="post",
                color="black",
                linewidth=2.5,
                label=f"{observed_label} (n={observed_x.size})",
            )
            for model, snapshots in branches.items():
                event = next(
                    (item for item in snapshots if item["name"] == f"monsoon_{year}"),
                    None,
                )
                if event is None:
                    continue
                selected = event["properties"].loc[
                    event["properties"]["selected"], column
                ]
                model_x, model_y = _ecdf(selected)
                axis.step(
                    model_x,
                    model_y,
                    where="post",
                    linewidth=2,
                    color=colors[model],
                    label=f"{model.upper()} model (n={model_x.size})",
                )
            if logarithmic:
                axis.set_xscale("log")
            if row_index == 0:
                axis.set_title(f"{year} monsoon")
            axis.set_xlabel(label)
            axis.set_ylabel("Empirical cumulative proportion")
            axis.grid(alpha=0.25)
            axis.legend(fontsize=7)
    figure.suptitle(
        "Rainfall-triggered populations: modeled monsoons versus Jones\n"
        "Year-resolved mapped data contain area only; elevation and slope use "
        "the full mapped Jones population"
    )
    figure.savefig(
        output_dir / "gorkha_sequence_rainfall_observed_distributions.png", dpi=180
    )
    plt.close(figure)

def main() -> None:
    args = _parse_args()
    _validate_args(args)
    if args.output_dir is None:
        args.output_dir = EXPERIMENT_ROOT / "output" / args.storm_forcing
    if not args.dem.exists():
        raise FileNotFoundError(f"Nepal DEM not found: {args.dem}")
    if not args.skip_observed_comparison:
        for inventory in (
            args.jones_inventory,
            args.roback_inventory,
            args.mapped_inventory,
            args.mapped_zonal_stats,
        ):
            if not inventory.exists():
                raise FileNotFoundError(
                    f"Observed inventory table not found: {inventory}"
                )
    models = (
        ("gdp", "iverson")
        if args.hydrology_model == "both"
        else (args.hydrology_model,)
    )
    if (
        args.output_dir.exists()
        and any(args.output_dir.iterdir())
        and not args.overwrite_output
    ):
        raise FileExistsError(
            f"Refusing to overwrite non-empty output directory: {args.output_dir}. "
            "Choose a new --output-dir or pass --overwrite-output explicitly."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rainfall_catalog = None
    if args.storm_forcing == "landlab_uniform":
        storm_names = tuple(
            event.name
            for event in pre_post_event_schedule(args)
            if event.event_type == "storm"
        )
        rainfall_catalog = generate_uniform_event_catalog(
            storm_names,
            window_days=args.generated_monsoon_days,
            mean_storm_duration_hours=args.generated_mean_storm_duration_hours,
            mean_interstorm_duration_hours=(
                args.generated_mean_interstorm_duration_hours
            ),
            mean_storm_depth_mm=args.generated_mean_storm_depth_mm,
            maximum_interval_hours=args.generated_maximum_interval_hours,
            random_seed=args.storm_generator_seed,
        )
        write_rainfall_catalog(
            args.output_dir / "landlab_rainfall_catalog.csv", rainfall_catalog
        )
    branches = {}
    shape = None
    for model in models:
        progress_path = args.output_dir / f"{model}_progress.jsonl"
        progress_path.write_text("", encoding="utf-8")
        snapshots, branch_shape = _run_sequence(
            args, model, progress_path, rainfall_catalog
        )
        branches[model] = snapshots
        if shape is None:
            shape = branch_shape
        elif branch_shape != shape:
            raise RuntimeError("Hydrology branches produced different grid shapes")
    _write_summary(args.output_dir / "gorkha_sequence_summary.csv", branches)
    _write_selected_region_tables(args.output_dir, branches)
    if rainfall_catalog is not None:
        _write_rainfall_interval_summary(
            args.output_dir / "gorkha_sequence_rainfall_interval_summary.csv",
            branches,
        )
    _write_snapshots(
        args.output_dir / "gorkha_sequence_snapshots.npz", branches, shape
    )
    for model, snapshots in branches.items():
        _write_paper_map_bundle(
            args.output_dir / f"gorkha_sequence_{model}_paper_map_bundle.npz",
            model,
            snapshots,
            shape,
        )
    _write_parameter_manifest(
        args.output_dir / "gorkha_sequence_parameters.json", args, shape, models
    )
    if not args.skip_observed_comparison:
        _write_inventory_comparisons(args.output_dir, args, branches)
    for model, snapshots in branches.items():
        _plot_spatial(
            args.output_dir / f"gorkha_sequence_{model}_spatial.png",
            snapshots,
            shape,
        )
    _plot_timeseries(
        args.output_dir / "gorkha_sequence_hydrology_comparison.png", branches
    )
    if set(branches) == {"gdp", "iverson"}:
        _plot_method_differences(
            args.output_dir / "gorkha_sequence_method_differences.png",
            branches,
            shape,
        )
    _plot_distributions(
        args.output_dir / "gorkha_sequence_distribution_changes.png", branches
    )
    if not args.skip_observed_comparison:
        _plot_observed_distributions(args.output_dir, args, branches)
    print(f"Grid: {shape[0]} rows x {shape[1]} columns")
    for snapshots in branches.values():
        for item in snapshots:
            core = item["core_nodes"]
            print(
                f"{item['hydrology_model'].upper()} {item['label']}: "
                f"mean wetness={np.mean(item['wetness'][core]):.4f}; "
                f"newly unstable={np.count_nonzero(item['newly_unstable'][core]):,}; "
                f"sources={item['source_nodes'].size:,}; mobility={item['mobility_rule']}"
            )
    print(f"Wrote comparison outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
