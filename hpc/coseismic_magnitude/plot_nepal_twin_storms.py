#!/usr/bin/env python3
"""Run a five-phase twin-storm experiment on the Nepal DEM.

The experiment follows one persistent grid through:

1. the state before storm 1;
2. the end of storm 1;
3. the end of the inter-storm drainage interval;
4. the end of storm 2; and
5. the end of the post-storm drainage interval.

Groundwater recharge is prescribed, not calculated from rainfall. The example
therefore tests event sequencing, groundwater memory, slope-stability response,
and landscape inheritance; it is not a calibrated rainfall simulation.

Runout is applied at the two storm evaluations only. A candidate is activated
when at least one node in it crosses from stable to unstable since the preceding
physical-state evaluation. The whole currently unstable part of that candidate
is then supplied to the existing, unchanged multiflow runout component. This
prevents a persistently unstable cell from failing again simply because the
model was sampled at another time.

The default run uses the complete bundled Nepal subregion and writes a phase
figure, a CSV summary, and compressed raster snapshots beneath this
experiment's ignored ``output/twin_storms`` directory.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import os
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
import numpy as np
from landlab.components import PriorityFloodFlowRouter

EXPERIMENT_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = Path(
    os.environ.get("SHALLOW_LANDSLIDER_ROOT", Path(__file__).resolve().parents[2])
).resolve()
if not (REPOSITORY_ROOT / "components").is_dir():
    raise FileNotFoundError(
        "Could not locate EQShallowLandslider components. Set "
        "SHALLOW_LANDSLIDER_ROOT to the component repository."
    )
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from components.hydrology import GroundwaterWetnessCoupler
from components.shallow_landslider import ShallowLandslider, ShallowLandslideRunout
from examples.plot_nepal_hydrologic_foundation import (
    DEFAULT_DEM,
    DEFAULT_INVENTORY,
    DEFAULT_KDE_BUNDLE,
    DEFAULT_ZONAL_STATS,
    _central_crop,
)
from utils.utilities import apply_soil_depth, get_topo, pickle_or_not_to_pickle

if not DEFAULT_INVENTORY.is_absolute():
    DEFAULT_INVENTORY = REPOSITORY_ROOT / DEFAULT_INVENTORY
if not DEFAULT_ZONAL_STATS.is_absolute():
    DEFAULT_ZONAL_STATS = REPOSITORY_ROOT / DEFAULT_ZONAL_STATS

SECONDS_PER_HOUR = 3600.0
SECONDS_PER_DAY = 86400.0


@dataclass(frozen=True)
class PhaseForcing:
    """Forcing applied immediately before a recorded experiment phase."""

    name: str
    label: str
    duration_seconds: float
    recharge_rate: float
    permit_runout: bool = False


def twin_storm_schedule(args: argparse.Namespace) -> tuple[PhaseForcing, ...]:
    """Return the five ordered phases used by the experiment."""
    return (
        PhaseForcing("before_storm_1", "Before storm 1", 0.0, 0.0),
        PhaseForcing(
            "during_storm_1",
            "During storm 1",
            args.storm_1_hours * SECONDS_PER_HOUR,
            args.storm_1_recharge,
            True,
        ),
        PhaseForcing(
            "interstorm",
            "Inter-storm",
            args.interstorm_days * SECONDS_PER_DAY,
            0.0,
        ),
        PhaseForcing(
            "during_storm_2",
            "During storm 2",
            args.storm_2_hours * SECONDS_PER_HOUR,
            args.storm_2_recharge,
            True,
        ),
        PhaseForcing(
            "after_storm_2",
            "After storm 2",
            args.recovery_days * SECONDS_PER_DAY,
            0.0,
        ),
    )


def activated_candidate_sources(
    selected_labels: np.ndarray,
    current_unstable: np.ndarray,
    previous_unstable: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return newly unstable nodes and sources belonging to activated groups.

    Candidate activation is evaluated at group level. If one or more nodes in
    a selected candidate cross the physical threshold, all nodes that are both
    currently unstable and part of that candidate are returned as runout
    sources. Pre-existing unstable groups with no new crossing are not rerun.
    """
    labels = np.asarray(selected_labels)
    current = np.asarray(current_unstable, dtype=bool)
    previous = np.asarray(previous_unstable, dtype=bool)
    if labels.shape != current.shape or current.shape != previous.shape:
        raise ValueError("labels and instability masks must have the same shape")

    newly_unstable = current & ~previous
    activated_ids = np.unique(labels[newly_unstable & (labels > 0)])
    if activated_ids.size == 0:
        return newly_unstable, np.array([], dtype=int)
    source_mask = current & np.isin(labels, activated_ids)
    return newly_unstable, np.flatnonzero(source_mask)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dem", type=Path, default=DEFAULT_DEM)
    parser.add_argument(
        "--rows", type=int, help="Optional central-crop rows; omit for full DEM"
    )
    parser.add_argument(
        "--cols", type=int, help="Optional central-crop columns; omit for full DEM"
    )
    parser.add_argument("--max-soil-depth", type=float, default=1.5)
    parser.add_argument("--initial-wetness", type=float, default=0.10)
    parser.add_argument("--storm-1-recharge", type=float, default=5.0e-7)
    parser.add_argument("--storm-1-hours", type=float, default=24.0)
    parser.add_argument("--interstorm-days", type=float, default=3.0)
    parser.add_argument("--storm-2-recharge", type=float, default=5.0e-7)
    parser.add_argument("--storm-2-hours", type=float, default=24.0)
    parser.add_argument("--recovery-days", type=float, default=3.0)
    parser.add_argument("--hydraulic-conductivity", type=float, default=1.0e-5)
    parser.add_argument("--porosity", type=float, default=0.25)
    parser.add_argument("--cohesion", type=float, default=10_000.0)
    parser.add_argument("--friction-angle", type=float, default=30.0)
    parser.add_argument("--runout-distance", type=float, default=60.0)
    parser.add_argument("--kde-bundle", type=Path, default=DEFAULT_KDE_BUNDLE)
    parser.add_argument("--kde-inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--kde-zonal-stats", type=Path, default=DEFAULT_ZONAL_STATS)
    parser.add_argument(
        "--disable-kde",
        action="store_true",
        help="Retain aspect splitting but skip measured Nepal KDE width splitting",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EXPERIMENT_ROOT / "output/twin_storms",
    )
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if (args.rows is None) != (args.cols is None):
        raise ValueError("--rows and --cols must be supplied together")
    positive = (
        "max_soil_depth",
        "storm_1_hours",
        "storm_2_hours",
        "hydraulic_conductivity",
        "porosity",
    )
    for name in positive:
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and > 0")
    nonnegative = (
        "storm_1_recharge",
        "storm_2_recharge",
        "interstorm_days",
        "recovery_days",
        "runout_distance",
    )
    for name in nonnegative:
        if not np.isfinite(getattr(args, name)) or getattr(args, name) < 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and >= 0")
    if not 0.0 <= args.initial_wetness <= 1.0:
        raise ValueError("--initial-wetness must lie within [0, 1]")


def _split_config(args: argparse.Namespace):
    if args.disable_kde:
        return None
    kde_bundle = pickle_or_not_to_pickle(
        {
            "file1": str(getattr(args, "kde_inventory", DEFAULT_INVENTORY)),
            "file2": str(getattr(args, "kde_zonal_stats", DEFAULT_ZONAL_STATS)),
        },
        pickle_path=str(args.kde_bundle),
        min_area=900,
    )
    return {
        "kde_data": kde_bundle["kde_data"],
        "kde_transform": kde_bundle["kde_transform"],
        "width_threshold": 1.5,
        "max_iterations": 5,
        "min_region_size": 10,
        "convergence_threshold": 0.75,
    }


def _evaluate(landslider: ShallowLandslider) -> dict[str, np.ndarray]:
    landslider.run_one_step()
    return {
        "wetness": landslider.results["relative_wetness"].copy(),
        "factor_of_safety": landslider.results["factor_of_safety"].copy(),
        "unstable": landslider.results["unstable_mask"].copy(),
        "selected_labels": landslider.results["selected_labels"].copy(),
    }


def _apply_runout(
    grid,
    runout: ShallowLandslideRunout,
    source_nodes: np.ndarray,
    runout_distance: float,
) -> dict[str, np.ndarray | float | int]:
    runout.run_one_step(
        source_nodes=source_nodes.astype(int, copy=False),
        runout_distance=runout_distance,
    )
    result = runout.results
    erosion = result["erosion"].copy()
    deposition = result["deposition"].copy()
    erosion_total = float(np.sum(erosion))
    deposition_total = float(np.sum(deposition))
    if not np.isclose(erosion_total, deposition_total):
        raise RuntimeError(
            "Runout failed mass balance: "
            f"erosion={erosion_total}, deposition={deposition_total}"
        )
    grid.at_node["topographic__elevation"][:] = (
        grid.at_node["bedrock__elevation"] + grid.at_node["soil__depth"]
    )
    return {
        "source_count": int(source_nodes.size),
        "erosion": erosion,
        "deposition": deposition,
        "soil_depth_change": result["soil_depth_change"].copy(),
        "erosion_total": erosion_total,
        "deposition_total": deposition_total,
    }


def _write_summary(path: Path, summaries: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


def _plot_phases(
    path: Path,
    snapshots: list[dict],
    shape: tuple[int, int],
    core_nodes: np.ndarray,
) -> None:
    fig, axes = plt.subplots(5, 5, figsize=(19, 15), layout="constrained")
    soil_changes = np.concatenate(
        [np.abs(snapshot["cumulative_soil_change"]) for snapshot in snapshots]
    )
    soil_limit = float(np.nanpercentile(soil_changes, 99.5))
    soil_limit = max(soil_limit, 1.0e-6)
    binary_cmap = ListedColormap(["#f4f4f4", "#b2182b"])
    row_specs = (
        ("wetness", "Relative wetness", "Blues", 0.0, 1.0, None),
        # The physically meaningful threshold is FS=1. A fixed range makes
        # changes near failure visible instead of letting very stable cells
        # stretch the scale into the tens.
        ("factor_of_safety", "Factor of safety", "RdYlGn", 0.5, 1.5, None),
        ("unstable", "Currently unstable", binary_cmap, 0.0, 1.0, None),
        ("newly_unstable", "Stable → unstable", binary_cmap, 0.0, 1.0, None),
        (
            "cumulative_soil_change",
            "Cumulative soil-depth change (m)",
            "RdBu",
            None,
            None,
            TwoSlopeNorm(vmin=-soil_limit, vcenter=0.0, vmax=soil_limit),
        ),
    )
    row_images = []
    for column, snapshot in enumerate(snapshots):
        for row, (key, row_label, cmap, vmin, vmax, norm) in enumerate(row_specs):
            # Convert masks to float before assigning NaN at boundaries;
            # assigning NaN to a boolean array coerces it to True and draws a
            # false red frame around the domain.
            values = np.asarray(snapshot[key], dtype=float).copy()
            if key in {"factor_of_safety", "unstable", "newly_unstable"}:
                boundary = np.ones(values.size, dtype=bool)
                boundary[core_nodes] = False
                values[boundary] = np.nan
            values = values.reshape(shape)
            image = axes[row, column].imshow(
                values,
                origin="lower",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                norm=norm,
                interpolation="nearest",
            )
            if column == 0:
                row_images.append(image)
            if row == 0:
                core_unstable = np.count_nonzero(snapshot["unstable"][core_nodes])
                core_new = np.count_nonzero(snapshot["newly_unstable"][core_nodes])
                axes[row, column].set_title(
                    f"{snapshot['label']}\n"
                    f"unstable={core_unstable:,}; new={core_new:,}",
                    fontsize=11,
                )
            if column == 0:
                axes[row, column].set_ylabel(row_label, fontsize=11)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])

    # One scale per continuous diagnostic. Binary panels use a legend, which
    # avoids implying that their 0/1 values are continuous probabilities.
    for row in (0, 1, 4):
        colorbar = fig.colorbar(row_images[row], ax=axes[row, :], shrink=0.85)
        if row == 1:
            colorbar.ax.axhline(1.0, color="black", linewidth=1.2)
            colorbar.set_label("FS (display clipped to 0.5–1.5)")
    fig.legend(
        handles=[Patch(facecolor="#b2182b", label="True")],
        loc="outside right center",
        frameon=False,
        title="Binary masks",
    )

    fig.suptitle(
        "Nepal twin-storm experiment — prescribed recharge, zero PGA\n"
        "Stability is sampled before runout; terrain change is cumulative after runout",
        fontsize=16,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    _validate_args(args)
    if not args.dem.exists():
        raise FileNotFoundError(f"Nepal DEM not found: {args.dem}")

    full_grid, _, _ = get_topo(
        buffer=0.0,
        dem_type="SRTMGL1",
        load_dem=str(args.dem),
        grid_spacing=30.0,
    )
    grid = full_grid
    if args.rows is not None:
        grid = _central_crop(full_grid, args.rows, args.cols)

    apply_soil_depth(
        grid,
        max_soil_depth=args.max_soil_depth,
        distribution="elevation",
        relationship="linear",
    )
    initial_soil = grid.at_node["soil__depth"].copy()
    bedrock = grid.add_zeros("bedrock__elevation", at="node")
    bedrock[:] = grid.at_node["topographic__elevation"] - initial_soil

    hydrology = GroundwaterWetnessCoupler(
        grid,
        hydraulic_conductivity=args.hydraulic_conductivity,
        porosity=args.porosity,
        initial_relative_wetness=args.initial_wetness,
    )
    router = PriorityFloodFlowRouter(
        grid,
        flow_metric="D8",
        separate_hill_flow=True,
        hill_flow_metric="Quinn",
        depression_handler="fill",
        update_hill_depressions=True,
        accumulate_flow=True,
    )
    hydrology.update_runoff_field()
    router.run_one_step()
    landslider = ShallowLandslider(
        grid,
        cohesion_eff=args.cohesion,
        angle_int_frict=args.friction_angle,
        wetness_source="field",
        selection_method="all",
        compute_displacement=False,
        split_by_width_config=_split_config(args),
    )
    runout = ShallowLandslideRunout(grid)

    snapshots: list[dict] = []
    summaries: list[dict] = []
    elapsed_seconds = 0.0
    previous_unstable = None
    core = grid.core_nodes

    for phase in twin_storm_schedule(args):
        if phase.duration_seconds > 0.0:
            hydrology.run_one_step(
                phase.duration_seconds, recharge_rate=phase.recharge_rate
            )
            elapsed_seconds += phase.duration_seconds
            hydrology.update_runoff_field()
            router.run_one_step()

        state = _evaluate(landslider)
        if previous_unstable is None:
            # The first evaluation defines the pre-storm reference. Its
            # instability is recorded but is not attributed to either storm.
            newly_unstable = np.zeros(grid.number_of_nodes, dtype=bool)
            source_nodes = np.array([], dtype=int)
        else:
            newly_unstable, source_nodes = activated_candidate_sources(
                state["selected_labels"], state["unstable"], previous_unstable
            )

        zero_runout = {
            "source_count": 0,
            "erosion": np.zeros(grid.number_of_nodes),
            "deposition": np.zeros(grid.number_of_nodes),
            "soil_depth_change": np.zeros(grid.number_of_nodes),
            "erosion_total": 0.0,
            "deposition_total": 0.0,
        }
        runout_result = zero_runout
        if phase.permit_runout:
            runout_result = _apply_runout(
                grid, runout, source_nodes, args.runout_distance
            )
            expelled = hydrology.reconcile_after_terrain_change()
            geomorphic_rate = expelled / phase.duration_seconds
            hydrology.update_runoff_field(geomorphic_rate)
            router.run_one_step()
            landslider.acknowledge_external_state_updated()

        cumulative_soil_change = grid.at_node["soil__depth"] - initial_soil
        snapshots.append(
            {
                "name": phase.name,
                "label": phase.label,
                **state,
                "newly_unstable": newly_unstable,
                "runout_sources": (
                    source_nodes.copy()
                    if phase.permit_runout
                    else np.array([], dtype=int)
                ),
                "event_erosion": runout_result["erosion"],
                "event_deposition": runout_result["deposition"],
                "event_soil_change": runout_result["soil_depth_change"],
                "cumulative_soil_change": cumulative_soil_change.copy(),
                "soil_depth": grid.at_node["soil__depth"].copy(),
            }
        )
        summaries.append(
            {
                "phase": phase.name,
                "elapsed_hours": elapsed_seconds / SECONDS_PER_HOUR,
                "duration_hours": phase.duration_seconds / SECONDS_PER_HOUR,
                "recharge_m_per_s": phase.recharge_rate,
                "mean_core_wetness": float(np.mean(state["wetness"][core])),
                "p95_core_wetness": float(np.percentile(state["wetness"][core], 95)),
                "minimum_core_factor_of_safety": float(
                    np.nanmin(state["factor_of_safety"][core])
                ),
                "unstable_core_nodes": int(np.count_nonzero(state["unstable"][core])),
                "newly_unstable_core_nodes": int(
                    np.count_nonzero(newly_unstable[core])
                ),
                "runout_source_nodes": int(runout_result["source_count"]),
                "event_erosion_node_m": runout_result["erosion_total"],
                "event_deposition_node_m": runout_result["deposition_total"],
                "cumulative_changed_soil_nodes": int(
                    np.count_nonzero(~np.isclose(cumulative_soil_change, 0.0))
                ),
            }
        )

        # Runout changes the threshold state. Establish that post-failure state
        # as the reference from which the next hydrologic transition is judged.
        if phase.permit_runout and source_nodes.size > 0:
            previous_unstable = _evaluate(landslider)["unstable"]
        else:
            previous_unstable = state["unstable"]

    np.testing.assert_allclose(
        grid.at_node["topographic__elevation"],
        grid.at_node["bedrock__elevation"] + grid.at_node["soil__depth"],
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_dir / "nepal_twin_storm_phases.png"
    summary_path = args.output_dir / "nepal_twin_storm_summary.csv"
    snapshot_path = args.output_dir / "nepal_twin_storm_snapshots.npz"
    _plot_phases(figure_path, snapshots, grid.shape, core)
    _write_summary(summary_path, summaries)
    arrays = {
        f"{snapshot['name']}__{key}": np.asarray(snapshot[key])
        for snapshot in snapshots
        for key in (
            "wetness",
            "factor_of_safety",
            "unstable",
            "newly_unstable",
            "event_erosion",
            "event_deposition",
            "event_soil_change",
            "cumulative_soil_change",
            "soil_depth",
        )
    }
    arrays["initial_soil_depth"] = initial_soil
    arrays["topographic_elevation_final"] = grid.at_node[
        "topographic__elevation"
    ].copy()
    arrays["grid_shape"] = np.asarray(grid.shape, dtype=int)
    np.savez_compressed(snapshot_path, **arrays)

    print(f"Grid: {grid.shape[0]} rows x {grid.shape[1]} columns")
    print("phase, mean wetness, unstable, newly unstable, runout sources")
    for summary in summaries:
        print(
            f"{summary['phase']}: "
            f"{summary['mean_core_wetness']:.4f}, "
            f"{summary['unstable_core_nodes']:,}, "
            f"{summary['newly_unstable_core_nodes']:,}, "
            f"{summary['runout_source_nodes']:,}"
        )
    print(f"Saved {figure_path}")
    print(f"Saved {summary_path}")
    print(f"Saved {snapshot_path}")


if __name__ == "__main__":
    main()
