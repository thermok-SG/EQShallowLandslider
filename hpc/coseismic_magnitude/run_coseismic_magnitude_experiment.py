#!/usr/bin/env python3
"""Run and collate the coseismic-magnitude/failed-cohesion experiment.

The production Nepal trigger-sequence driver remains the sole implementation
of the physical model. This launcher crosses PGA multiplier with failed-material
cohesion, uses a zero-PGA control matched by cohesion, and writes tidy
cross-branch tables for the paper notebook.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


EXPERIMENT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEQUENCE_DRIVER = EXPERIMENT_ROOT / "plot_nepal_three_trigger_sequence.py"
SUMMARY_NAME = "gorkha_sequence_summary.csv"
PARAMETER_NAME = "gorkha_sequence_parameters.json"

DEFAULT_REGIONS: dict[str, dict[str, Any]] = {
    "western_gorkha": {
        "label": "Western Gorkha",
        "dem": "data/dem/SRTMGL1_28.169999999999998_85.03_28.3_85.21000000000001.asc",
        "soil_depth_distribution": "elevation",
        "horizontal_pga_g": 0.50,
        "vertical_pga_g": 0.20,
        "grid_spacing_m": 30.0,
        "observed_comparison": True,
    },
    "eastern_gorkha": {
        "label": "Eastern Gorkha",
        "dem": "data/dem/SRTMGL1_27.81_85.81_27.95_85.99.asc",
        "soil_depth_distribution": "curvature",
        "horizontal_pga_g": 0.50,
        "vertical_pga_g": 0.20,
        "grid_spacing_m": 30.0,
        "observed_comparison": False,
    },
}

DEFAULT_LEVELS: tuple[tuple[str, float], ...] = (
    ("control", 0.00),
    ("low", 0.75),
    ("reference", 1.00),
    ("high", 1.25),
)

DEFAULT_FAILED_COHESION_FRACTIONS: tuple[tuple[str, float], ...] = (
    ("zero", 0.00),
    ("quarter", 0.25),
    ("half", 0.50),
    ("intact", 1.00),
)

MAGNITUDE_METRICS = (
    "activated_landslide_regions",
    "runout_source_nodes",
    "runout_affected_nodes",
    "erosion_volume_m3",
    "deposition_volume_m3",
)

RESPONSE_METRICS = (
    "newly_unstable_core_nodes",
    "activated_landslide_regions",
    "runout_source_nodes",
    "runout_affected_nodes",
    "erosion_volume_m3",
    "deposition_volume_m3",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "hpc/workspace/runs/coseismic_magnitude/factorial",
    )
    parser.add_argument(
        "--region-config",
        type=Path,
        help="JSON mapping of region IDs to DEM, regolith, and reference PGA",
    )
    parser.add_argument(
        "--regions",
        nargs="+",
        help="Optional subset of configured region IDs",
    )
    parser.add_argument(
        "--pga-level",
        action="append",
        metavar="NAME=MULTIPLIER",
        help="Override the default control/low/reference/high matrix",
    )
    parser.add_argument(
        "--failed-cohesion-level",
        action="append",
        metavar="NAME=PA",
        help=(
            "Failed-material cohesion level in Pa. Repeat to override the "
            "default 0/25/50/100%% of intact cohesion sweep."
        ),
    )
    parser.add_argument("--post-monsoons", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--random-seed", type=int, default=5000)
    parser.add_argument("--cohesion", type=float, default=10_000.0)
    parser.add_argument("--initial-wetness", type=float, default=0.10)
    parser.add_argument("--spinup-infiltration", type=float, default=1.0e-8)
    parser.add_argument("--spinup-days", type=float, default=30.0)
    parser.add_argument("--progress-interval-seconds", type=float, default=30.0)
    parser.add_argument("--rows", type=int, help="Central-crop rows for a smoke run")
    parser.add_argument("--cols", type=int, help="Central-crop columns for a smoke run")
    parser.add_argument("--disable-kde", action="store_true")
    parser.add_argument(
        "--branch-index",
        type=int,
        help=(
            "Run one zero-based region/cohesion/PGA branch from the configured "
            "factorial matrix. Intended for SLURM arrays; does not collate."
        ),
    )
    parser.add_argument(
        "--collate-only",
        action="store_true",
        help="Require every configured branch to exist, then write tidy tables.",
    )
    parser.add_argument(
        "--print-branch-count",
        action="store_true",
        help="Print the configured factorial-matrix size and exit.",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _load_regions(path: Path | None) -> dict[str, dict[str, Any]]:
    raw = DEFAULT_REGIONS if path is None else json.loads(path.read_text())
    if not isinstance(raw, dict) or not raw:
        raise ValueError("region configuration must be a non-empty JSON object")
    required = {
        "label",
        "dem",
        "soil_depth_distribution",
        "horizontal_pga_g",
        "vertical_pga_g",
    }
    regions: dict[str, dict[str, Any]] = {}
    for region_id, supplied in raw.items():
        if not isinstance(supplied, dict):
            raise TypeError(f"{region_id}: region specification must be an object")
        missing = sorted(required - set(supplied))
        if missing:
            raise ValueError(f"{region_id}: missing keys {missing}")
        spec = dict(supplied)
        dem = Path(os.path.expandvars(str(spec["dem"])))
        if not dem.is_absolute():
            dem = PROJECT_ROOT / dem
        spec["dem"] = dem.resolve()
        spec["horizontal_pga_g"] = float(spec["horizontal_pga_g"])
        spec["vertical_pga_g"] = float(spec["vertical_pga_g"])
        spec["grid_spacing_m"] = float(spec.get("grid_spacing_m", 30.0))
        spec["observed_comparison"] = bool(spec.get("observed_comparison", False))
        inventory = dict(spec.get("inventory", {}))
        for key, value in inventory.items():
            if key.endswith("_name") or value is None:
                continue
            inventory_path = Path(os.path.expandvars(str(value)))
            if not inventory_path.is_absolute():
                inventory_path = PROJECT_ROOT / inventory_path
            inventory[key] = str(inventory_path.resolve())
        spec["inventory"] = inventory
        regions[str(region_id)] = spec
    return regions


def _parse_levels(values: list[str] | None) -> tuple[tuple[str, float], ...]:
    if not values:
        return DEFAULT_LEVELS
    levels: list[tuple[str, float]] = []
    names: set[str] = set()
    for value in values:
        if "=" not in value:
            raise ValueError(f"invalid --pga-level {value!r}; expected NAME=MULTIPLIER")
        name, raw_multiplier = value.split("=", 1)
        name = name.strip()
        multiplier = float(raw_multiplier)
        if not name or name in names:
            raise ValueError("PGA level names must be non-empty and unique")
        if multiplier < 0.0:
            raise ValueError("PGA multipliers must be non-negative")
        names.add(name)
        levels.append((name, multiplier))
    controls = [item for item in levels if item[1] == 0.0]
    if len(controls) != 1:
        raise ValueError("exactly one PGA level must have multiplier zero")
    return tuple(levels)


def _parse_failed_cohesion_levels(
    values: list[str] | None,
    intact_cohesion_pa: float,
) -> tuple[tuple[str, float], ...]:
    if not math.isfinite(intact_cohesion_pa) or intact_cohesion_pa < 0.0:
        raise ValueError("intact cohesion must be non-negative")
    if not values:
        return tuple(
            (name, fraction * intact_cohesion_pa)
            for name, fraction in DEFAULT_FAILED_COHESION_FRACTIONS
        )
    levels: list[tuple[str, float]] = []
    names: set[str] = set()
    for value in values:
        if "=" not in value:
            raise ValueError(
                f"invalid --failed-cohesion-level {value!r}; expected NAME=PA"
            )
        name, raw_cohesion = value.split("=", 1)
        name = name.strip()
        cohesion = float(raw_cohesion)
        if not name or name in names:
            raise ValueError(
                "failed-cohesion level names must be non-empty and unique"
            )
        if (
            not math.isfinite(cohesion)
            or cohesion < 0.0
            or cohesion > intact_cohesion_pa
        ):
            raise ValueError(
                "failed-material cohesion must lie within [0, intact cohesion]"
            )
        names.add(name)
        levels.append((name, cohesion))
    return tuple(levels)


def _branch_dir(
    output_root: Path,
    region_id: str,
    failed_cohesion_level: str,
    pga_level: str,
) -> Path:
    return output_root / region_id / failed_cohesion_level / pga_level


def _command(
    args: argparse.Namespace,
    spec: dict[str, Any],
    pga_level: str,
    multiplier: float,
    failed_cohesion_level: str,
    failed_cohesion_pa: float,
) -> list[str]:
    output_dir = _branch_dir(
        args.output_root,
        spec["region_id"],
        failed_cohesion_level,
        pga_level,
    )
    command = [
        sys.executable,
        str(SEQUENCE_DRIVER),
        "--hydrology-model",
        "iverson",
        "--dem",
        str(spec["dem"]),
        "--soil-depth-distribution",
        str(spec["soil_depth_distribution"]),
        "--output-dir",
        str(output_dir),
        "--initial-wetness",
        str(args.initial_wetness),
        "--spinup-infiltration",
        str(args.spinup_infiltration),
        "--spinup-days",
        str(args.spinup_days),
        "--horizontal-pga",
        str(spec["horizontal_pga_g"] * multiplier),
        "--vertical-pga",
        str(spec["vertical_pga_g"] * multiplier),
        "--cohesion",
        str(args.cohesion),
        "--failed-material-cohesion",
        str(failed_cohesion_pa),
        "--post-monsoons",
        str(args.post_monsoons),
        "--random-seed",
        str(args.random_seed),
        "--progress-interval-seconds",
        str(args.progress_interval_seconds),
        "--runout-deposition-model",
        "endpoint",
    ]
    inventory = spec.get("inventory", {})
    option_by_key = {
        "kde_bundle": "--kde-bundle",
        "kde_inventory": "--kde-inventory",
        "kde_zonal_stats": "--kde-zonal-stats",
        "coseismic_inventory": "--roback-inventory",
        "postseismic_inventory": "--jones-inventory",
        "mapped_inventory": "--mapped-inventory",
        "mapped_zonal_stats": "--mapped-zonal-stats",
        "mapped_coseismic_name": "--mapped-coseismic-name",
        "mapped_postseismic_name": "--mapped-postseismic-name",
    }
    for key, option in option_by_key.items():
        if inventory.get(key) is not None:
            command.extend((option, str(inventory[key])))
    if not spec["observed_comparison"]:
        command.append("--skip-observed-comparison")
    if args.force:
        command.append("--overwrite-output")
    if args.disable_kde:
        command.append("--disable-kde")
    if args.rows is not None or args.cols is not None:
        if args.rows is None or args.cols is None:
            raise ValueError("--rows and --cols must be supplied together")
        command.extend(("--rows", str(args.rows), "--cols", str(args.cols)))
    return command


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"no rows available for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _branch_analysis_complete(
    branch: Path,
    expected_post_monsoons: int | None = None,
    require_observed_comparison: bool = False,
) -> bool:
    """Return whether a branch contains the requested event horizon and files."""
    summary = branch / SUMMARY_NAME
    parameters = branch / PARAMETER_NAME
    if not summary.exists() or not parameters.exists():
        return False
    try:
        rows = _read_csv(summary)
        parameter_data = json.loads(parameters.read_text())
    except (OSError, csv.Error, json.JSONDecodeError):
        return False
    if expected_post_monsoons is not None:
        expected_last_event = f"monsoon_{2014 + expected_post_monsoons}"
        event_names = {row.get("event") for row in rows}
        parameter_events = {
            event.get("name") for event in parameter_data.get("events", [])
        }
        if expected_last_event not in event_names or expected_last_event not in parameter_events:
            return False
    if not (branch / "gorkha_sequence_iverson_paper_map_bundle.npz").exists():
        return False
    if require_observed_comparison and not (
        branch / "roback_jones_event_comparison.csv"
    ).exists():
        return False
    return bool(rows) and all(
        (
            branch
            / f"{row['hydrology_model']}__{row['event']}__selected_regions.csv"
        ).exists()
        for row in rows
    )


def _emit_launcher_progress(stage: str, **details: Any) -> None:
    """Emit a machine-readable branch event for notebook progress bars."""
    print(
        json.dumps(
            {
                "scope": "coseismic_magnitude_launcher",
                "stage": stage,
                **details,
            }
        ),
        flush=True,
    )


def _optional_float(row: dict[str, str], *names: str) -> float | str:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return float(value)
    return ""


def _observed_population_rows(
    regions: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return normalized observed landslide populations for notebook analysis."""
    rows: list[dict[str, Any]] = []
    defaults = {
        "coseismic_inventory": PROJECT_ROOT / "input_data/nepal/Roback2017_ZonalStats_west.csv",
        "postseismic_inventory": PROJECT_ROOT / "input_data/nepal/Jones2021_LS_ASM_DEMZoneClip.csv",
        "mapped_inventory": PROJECT_ROOT / "input_data/nepal/measuredLandslides_all.csv",
        "mapped_zonal_stats": PROJECT_ROOT / "input_data/nepal/measuredLandslides_all_ZonalStats.csv",
    }
    for region_id, spec in regions.items():
        if not spec.get("observed_comparison", False):
            continue
        inventory = spec.get("inventory", {})
        paths = {
            key: Path(inventory.get(key, default))
            for key, default in defaults.items()
        }
        coseismic_name = inventory.get(
            "mapped_coseismic_name", "Roback2017_Gorkha"
        )
        postseismic_name = inventory.get(
            "mapped_postseismic_name", "Jones2021_ASM"
        )

        for index, item in enumerate(_read_csv(paths["coseismic_inventory"]), 1):
            rows.append(
                {
                    "region_id": region_id,
                    "region_label": spec["label"],
                    "inventory": coseismic_name,
                    "record_role": "event_inventory",
                    "event": "gorkha_mainshock",
                    "event_type": "earthquake",
                    "observation_year": 2015,
                    "landslide_id": item.get("OID_", index),
                    "area_m2": _optional_float(item, "Area_m2"),
                    "elevation_m": _optional_float(item, "mean_elev"),
                    "slope_deg": _optional_float(item, "Mean_slope", "mean_slope"),
                    "aspect_deg": _optional_float(item, "Mean_aspect", "mean_aspect"),
                }
            )

        for index, item in enumerate(_read_csv(paths["postseismic_inventory"]), 1):
            year = int(float(item["Monsoon_Ye"]))
            rows.append(
                {
                    "region_id": region_id,
                    "region_label": spec["label"],
                    "inventory": postseismic_name,
                    "record_role": "event_inventory",
                    "event": f"monsoon_{year}",
                    "event_type": "storm",
                    "observation_year": year,
                    "landslide_id": item.get("OBJECTID", item.get("OID_", index)),
                    "area_m2": _optional_float(item, "SHAPE_Area"),
                    "elevation_m": "",
                    "slope_deg": "",
                    "aspect_deg": "",
                }
            )

        mapped = _read_csv(paths["mapped_inventory"])
        source_by_oid = {
            int(float(item["OID"])): item["name"]
            for item in mapped
            if item.get("OID") and item.get("name")
        }
        for index, item in enumerate(_read_csv(paths["mapped_zonal_stats"]), 1):
            oid = int(float(item.get("FID", item.get("OID", item.get("OID_")))))
            if source_by_oid.get(oid) != postseismic_name:
                continue
            rows.append(
                {
                    "region_id": region_id,
                    "region_label": spec["label"],
                    "inventory": postseismic_name,
                    "record_role": "terrain_inventory",
                    "event": "postseismic_all",
                    "event_type": "storm",
                    "observation_year": "",
                    "landslide_id": oid,
                    "area_m2": _optional_float(item, "Area_m2"),
                    "elevation_m": _optional_float(item, "Elevation_mean"),
                    "slope_deg": _optional_float(item, "Slope_deg_mean"),
                    "aspect_deg": _optional_float(item, "Aspect_deg_median"),
                }
            )
    return rows


def _collate(
    output_root: Path,
    regions: dict[str, dict[str, Any]],
    pga_levels: tuple[tuple[str, float], ...],
    failed_cohesion_levels: tuple[tuple[str, float], ...],
    intact_cohesion_pa: float,
) -> None:
    tidy_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    model_population_rows: list[dict[str, Any]] = []
    by_branch: dict[tuple[str, str, str], dict[str, dict[str, str]]] = {}
    mainshock_by_branch: dict[tuple[str, str, str], dict[str, str]] = {}

    for region_id, spec in regions.items():
        for failed_level, failed_pa in failed_cohesion_levels:
            for pga_level, multiplier in pga_levels:
                branch = _branch_dir(
                    output_root, region_id, failed_level, pga_level
                )
                summary_rows = _read_csv(branch / SUMMARY_NAME)
                event_rows = {row["event"]: row for row in summary_rows}
                earthquakes = [
                    row for row in summary_rows if row["event_type"] == "earthquake"
                ]
                if len(earthquakes) != 1:
                    raise ValueError(
                        f"{region_id}/{failed_level}/{pga_level}: "
                        "expected exactly one earthquake row"
                    )
                mainshock = earthquakes[0]
                key = (region_id, failed_level, pga_level)
                by_branch[key] = event_rows
                mainshock_by_branch[key] = mainshock
                branch_metadata = {
                    "region_id": region_id,
                    "region_label": spec["label"],
                    "soil_depth_distribution": spec["soil_depth_distribution"],
                    "failed_cohesion_level": failed_level,
                    "failed_material_cohesion_pa": failed_pa,
                    "failed_to_intact_cohesion_ratio": (
                        failed_pa / intact_cohesion_pa
                        if intact_cohesion_pa
                        else 1.0
                    ),
                    "pga_level": pga_level,
                    "pga_multiplier": multiplier,
                    "horizontal_pga_g": spec["horizontal_pga_g"] * multiplier,
                    "vertical_pga_g": spec["vertical_pga_g"] * multiplier,
                }
                for row in summary_rows:
                    tidy_rows.append(
                        {
                            **branch_metadata,
                            **{
                                f"coseismic_{metric}": float(mainshock[metric])
                                for metric in MAGNITUDE_METRICS
                            },
                            **row,
                        }
                    )
                    selected_path = (
                        branch
                        / f"{row['hydrology_model']}__{row['event']}__selected_regions.csv"
                    )
                    if not selected_path.exists():
                        raise FileNotFoundError(
                            f"Missing selected-landslide table: {selected_path}"
                        )
                    year_match = re.search(r"(\d{4})$", row["event"])
                    observation_year = (
                        int(year_match.group(1)) if year_match else 2015
                    )
                    for selected in _read_csv(selected_path):
                        model_population_rows.append(
                            {
                                **branch_metadata,
                                "hydrology_model": row["hydrology_model"],
                                "trigger_number": int(row["trigger_number"]),
                                "event": row["event"],
                                "event_type": row["event_type"],
                                "observation_year": observation_year,
                                "landslide_id": selected["candidate_label"],
                                "area_m2": float(selected["area"]),
                                "elevation_m": float(selected["median_elevation"]),
                                "slope_deg": float(selected["median_slope"]),
                                "aspect_deg": float(selected["mean_aspect"]),
                            }
                        )
                comparison_path = branch / "roback_jones_event_comparison.csv"
                if comparison_path.exists():
                    comparison_rows.extend(
                        {**branch_metadata, **row}
                        for row in _read_csv(comparison_path)
                    )

    _write_csv(output_root / "magnitude_experiment_summary.csv", tidy_rows)
    _write_csv(output_root / "model_landslide_population.csv", model_population_rows)
    observed_population_rows = _observed_population_rows(regions)
    if observed_population_rows:
        _write_csv(
            output_root / "observed_landslide_population.csv",
            observed_population_rows,
        )

    control_level = next(
        name for name, multiplier in pga_levels if multiplier == 0.0
    )
    response_rows: list[dict[str, Any]] = []
    for region_id, spec in regions.items():
        for failed_level, failed_pa in failed_cohesion_levels:
            controls = by_branch[(region_id, failed_level, control_level)]
            for pga_level, multiplier in pga_levels:
                key = (region_id, failed_level, pga_level)
                events = by_branch[key]
                if set(events) != set(controls):
                    raise ValueError(
                        f"{region_id}/{failed_level}/{pga_level}: "
                        "event set differs from cohesion-matched control"
                    )
                mainshock = mainshock_by_branch[key]
                for event, row in events.items():
                    control = controls[event]
                    output: dict[str, Any] = {
                        "region_id": region_id,
                        "region_label": spec["label"],
                        "failed_cohesion_level": failed_level,
                        "failed_material_cohesion_pa": failed_pa,
                        "failed_to_intact_cohesion_ratio": (
                            failed_pa / intact_cohesion_pa
                            if intact_cohesion_pa
                            else 1.0
                        ),
                        "pga_level": pga_level,
                        "pga_multiplier": multiplier,
                        "event": event,
                        "event_type": row["event_type"],
                        "elapsed_space_years": float(row["elapsed_space_years"]),
                        **{
                            f"coseismic_{metric}": float(mainshock[metric])
                            for metric in MAGNITUDE_METRICS
                        },
                    }
                    for metric in RESPONSE_METRICS:
                        value = float(row[metric])
                        baseline = float(control[metric])
                        output[f"value__{metric}"] = value
                        output[f"control__{metric}"] = baseline
                        output[f"excess__{metric}"] = value - baseline
                        output[f"ratio__{metric}"] = (
                            value / baseline if baseline else ""
                        )
                    response_rows.append(output)
    _write_csv(output_root / "coseismic_magnitude_response.csv", response_rows)
    if comparison_rows:
        _write_csv(
            output_root / "observed_inventory_comparison.csv", comparison_rows
        )


def main() -> None:
    args = _parse_args()
    regions = _load_regions(args.region_config)
    if args.regions:
        unknown = sorted(set(args.regions) - set(regions))
        if unknown:
            raise ValueError(f"unknown region IDs: {unknown}")
        regions = {name: regions[name] for name in args.regions}
    pga_levels = _parse_levels(args.pga_level)
    failed_cohesion_levels = _parse_failed_cohesion_levels(
        args.failed_cohesion_level, args.cohesion
    )
    matrix_size = len(regions) * len(failed_cohesion_levels) * len(pga_levels)
    if args.print_branch_count:
        print(matrix_size)
        return
    if args.branch_index is not None and args.collate_only:
        raise ValueError("--branch-index and --collate-only are mutually exclusive")
    args.output_root = args.output_root.resolve()

    if not SEQUENCE_DRIVER.exists():
        raise FileNotFoundError(SEQUENCE_DRIVER)
    for region_id, spec in regions.items():
        spec["region_id"] = region_id
        if not spec["dem"].exists():
            raise FileNotFoundError(f"{region_id}: DEM not found: {spec['dem']}")

    manifest = {
        "hypothesis": (
            "The magnitude and footprint of coseismic landsliding control the "
            "spatial pattern and persistence of post-earthquake landsliding."
        ),
        "driver": str(SEQUENCE_DRIVER),
        "output_root": str(args.output_root),
        "regions": {
            name: {**spec, "dem": str(spec["dem"])} for name, spec in regions.items()
        },
        "levels": [
            {"name": name, "pga_multiplier": value}
            for name, value in pga_levels
        ],
        "failed_cohesion_levels": [
            {"name": name, "failed_material_cohesion_pa": value}
            for name, value in failed_cohesion_levels
        ],
        "primary_coseismic_magnitude": "erosion_volume_m3",
        "primary_postseismic_responses": [
            "excess__erosion_volume_m3",
            "excess__activated_landslide_regions",
        ],
        "whole_regolith_column_failure": True,
        "failed_material_weakening": True,
        "post_monsoons": args.post_monsoons,
        "cohesion_pa": args.cohesion,
        "initial_wetness": args.initial_wetness,
        "random_seed": args.random_seed,
        "quick_crop": None if args.rows is None else [args.rows, args.cols],
        "analysis_outputs": {
            "event_summary": "magnitude_experiment_summary.csv",
            "matched_response": "coseismic_magnitude_response.csv",
            "model_population": "model_landslide_population.csv",
            "observed_population": "observed_landslide_population.csv",
            "observed_distances": "observed_inventory_comparison.csv",
            "snapshots": "<region>/<cohesion>/<pga>/gorkha_sequence_snapshots.npz",
            "paper_map_bundle": (
                "<region>/<cohesion>/<pga>/"
                "gorkha_sequence_iverson_paper_map_bundle.npz"
            ),
        },
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.branch_index is None:
        (args.output_root / "experiment_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )

    matrix = [
        (region_id, spec, failed_level, failed_pa, pga_level, multiplier)
        for region_id, spec in regions.items()
        for failed_level, failed_pa in failed_cohesion_levels
        for pga_level, multiplier in pga_levels
    ]
    if args.branch_index is not None:
        if not 0 <= args.branch_index < len(matrix):
            raise ValueError(
                f"--branch-index must lie in [0, {len(matrix) - 1}]"
            )
        matrix = [matrix[args.branch_index]]

    completed = True
    if not args.collate_only:
        for (
            region_id,
            spec,
            failed_level,
            failed_pa,
            pga_level,
            multiplier,
        ) in matrix:
            branch = _branch_dir(
                args.output_root, region_id, failed_level, pga_level
            )
            summary = branch / SUMMARY_NAME
            parameters = branch / PARAMETER_NAME
            command = _command(
                args,
                spec,
                pga_level,
                multiplier,
                failed_level,
                failed_pa,
            )
            progress_details = {
                "region_id": region_id,
                "failed_cohesion_level": failed_level,
                "failed_material_cohesion_pa": failed_pa,
                "pga_level": pga_level,
                "pga_multiplier": multiplier,
            }
            if _branch_analysis_complete(
                branch,
                args.post_monsoons,
                require_observed_comparison=spec["observed_comparison"],
            ) and not args.force:
                print(f"Reusing completed branch: {summary}", flush=True)
                _emit_launcher_progress("branch_reused", **progress_details)
                continue
            if branch.is_dir() and any(branch.iterdir()) and "--overwrite-output" not in command:
                # A partial branch or a branch with an older event horizon is
                # safe to regenerate in place. The sequence driver rewrites
                # every required output and still refuses unrelated paths.
                command.append("--overwrite-output")
            _emit_launcher_progress("branch_started", **progress_details)
            print(" ".join(command), flush=True)
            if args.dry_run:
                completed = False
                continue
            branch.mkdir(parents=True, exist_ok=True)
            subprocess.run(command, cwd=PROJECT_ROOT, check=True)
            print(f"Completed branch: {summary}", flush=True)
            _emit_launcher_progress("branch_completed", **progress_details)

    if args.dry_run:
        print("Dry run complete; no tidy tables were written.")
    elif args.branch_index is not None:
        print(
            f"Completed factorial branch {args.branch_index}: {args.output_root}",
            flush=True,
        )
    elif args.collate_only or completed or all(
        _branch_analysis_complete(
            _branch_dir(args.output_root, region, failed_level, pga_level),
            args.post_monsoons,
            require_observed_comparison=regions[region]["observed_comparison"],
        )
        for region in regions
        for failed_level, _ in failed_cohesion_levels
        for pga_level, _ in pga_levels
    ):
        missing = [
            _branch_dir(args.output_root, region, failed_level, pga_level)
            for region in regions
            for failed_level, _ in failed_cohesion_levels
            for pga_level, _ in pga_levels
            if not _branch_analysis_complete(
                _branch_dir(args.output_root, region, failed_level, pga_level),
                args.post_monsoons,
                require_observed_comparison=regions[region][
                    "observed_comparison"
                ],
            )
        ]
        if missing:
            raise FileNotFoundError(
                "Cannot collate an incomplete factorial matrix. Missing: "
                + ", ".join(str(path) for path in missing)
            )
        _collate(
            args.output_root,
            regions,
            pga_levels,
            failed_cohesion_levels,
            args.cohesion,
        )
        print(f"Completed magnitude experiment: {args.output_root}")


if __name__ == "__main__":
    main()
