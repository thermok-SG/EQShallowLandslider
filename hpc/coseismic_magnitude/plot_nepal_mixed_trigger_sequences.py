#!/usr/bin/env python3
"""Compare storm→earthquake and earthquake→storm event sequences.

Each ordering starts from the same Nepal DEM, modelled soil, and hydrologic
state. The first event changes soil depth and topography through runout; the
second event then uses that changed landscape. PGA is explicitly zero during
the storm and non-zero only during the earthquake. The GDP mode prescribes
aquifer recharge; the Iverson mode prescribes surface infiltration. Neither is
raw rainfall, so the experiment tests trigger sequencing and state inheritance
rather than a calibrated rainfall transformation.

The default run uses the complete bundled Nepal subregion. Event-level model
failure-region distributions are compared between the first and second trigger
using the standard analysis helpers. The Gorkha inventory remains active in
the candidate-width KDE splitting step, but is not plotted as independent
validation data because it represents earthquake-triggered landslides.

By default the inter-event gap is zero: the second trigger begins immediately
after the first trigger evaluation and runout. ``--interevent-days`` can add a
zero-input drainage or pressure-recession interval. SPACE, regolith production,
and long-term hillslope recovery are not active during that interval. Iverson's
analytical pressure history cannot be remapped after runout changes failure
depth, so that mode explicitly resets pressure history after each runout and
records the reset in its outputs.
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

from analysis import (
    plot_trigger_sequence_distributions,
)
from components.hydrology import create_wetness_coupler
from components.shallow_landslider import ShallowLandslider, ShallowLandslideRunout
from examples.plot_nepal_hydrologic_foundation import (
    DEFAULT_DEM,
    DEFAULT_KDE_BUNDLE,
    _central_crop,
)
from plot_nepal_twin_storms import (
    _split_config,
    activated_candidate_sources,
)
from utils.utilities import apply_soil_depth, get_topo

if not DEFAULT_DEM.is_absolute():
    DEFAULT_DEM = REPOSITORY_ROOT / DEFAULT_DEM
if not DEFAULT_KDE_BUNDLE.is_absolute():
    DEFAULT_KDE_BUNDLE = REPOSITORY_ROOT / DEFAULT_KDE_BUNDLE

SECONDS_PER_HOUR = 3600.0
SECONDS_PER_DAY = 86400.0


@dataclass(frozen=True)
class MixedEvent:
    """Forcing applied before one recorded sequence state."""

    name: str
    label: str
    event_type: str
    trigger_number: int = 0
    delay_before_seconds: float = 0.0
    duration_seconds: float = 0.0
    recharge_rate: float = 0.0
    horizontal_pga: float = 0.0
    vertical_pga: float = 0.0


def mixed_event_schedule(
    order: str, args: argparse.Namespace
) -> tuple[MixedEvent, ...]:
    """Return the initial state and two events in the requested order."""
    initial = MixedEvent("initial", "Initial state", "initial")
    gap = getattr(args, "interevent_days", 0.0) * SECONDS_PER_DAY
    if order == "storm-earthquake":
        return (
            initial,
            MixedEvent(
                "storm",
                "Trigger 1 — end of storm",
                "storm",
                trigger_number=1,
                duration_seconds=args.storm_hours * SECONDS_PER_HOUR,
                recharge_rate=args.storm_recharge,
            ),
            MixedEvent(
                "earthquake",
                "Trigger 2 — earthquake",
                "earthquake",
                trigger_number=2,
                delay_before_seconds=gap,
                horizontal_pga=args.horizontal_pga,
                vertical_pga=args.vertical_pga,
            ),
        )
    if order == "earthquake-storm":
        return (
            initial,
            MixedEvent(
                "earthquake",
                "Trigger 1 — earthquake",
                "earthquake",
                trigger_number=1,
                horizontal_pga=args.horizontal_pga,
                vertical_pga=args.vertical_pga,
            ),
            MixedEvent(
                "storm",
                "Trigger 2 — end of storm",
                "storm",
                trigger_number=2,
                delay_before_seconds=gap,
                duration_seconds=args.storm_hours * SECONDS_PER_HOUR,
                recharge_rate=args.storm_recharge,
            ),
        )
    raise ValueError("order must be 'storm-earthquake' or 'earthquake-storm'")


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
    parser.add_argument(
        "--hydrology-model",
        choices=("gdp", "iverson"),
        default="gdp",
        help="Hydrology branch; GDP receives recharge and Iverson infiltration",
    )
    parser.add_argument("--initial-wetness", type=float, default=0.10)
    parser.add_argument(
        "--storm-input",
        "--storm-recharge",
        dest="storm_recharge",
        type=float,
        default=5.0e-7,
        help="Recharge for GDP or surface infiltration for Iverson (m/s)",
    )
    parser.add_argument("--storm-hours", type=float, default=24.0)
    parser.add_argument(
        "--interevent-days",
        type=float,
        default=0.0,
        help=(
            "Zero-recharge GDP drainage interval between triggers. SPACE and "
            "regolith production are not run during this interval."
        ),
    )
    parser.add_argument("--horizontal-pga", type=float, default=0.35)
    parser.add_argument("--vertical-pga", type=float, default=0.10)
    parser.add_argument("--hydraulic-conductivity", type=float, default=1.0e-5)
    parser.add_argument("--hydraulic-diffusivity", type=float, default=1.0e-4)
    parser.add_argument("--porosity", type=float, default=0.25)
    parser.add_argument("--cohesion", type=float, default=10_000.0)
    parser.add_argument("--friction-angle", type=float, default=30.0)
    parser.add_argument("--runout-distance", type=float, default=60.0)
    parser.add_argument("--kde-bundle", type=Path, default=DEFAULT_KDE_BUNDLE)
    parser.add_argument(
        "--disable-kde",
        action="store_true",
        help="Retain aspect splitting but skip measured Nepal KDE width splitting",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            EXPERIMENT_ROOT
            / "output/mixed_trigger_sequences"
        ),
    )
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if (args.rows is None) != (args.cols is None):
        raise ValueError("--rows and --cols must be supplied together")
    for name in (
        "max_soil_depth",
        "storm_hours",
        "hydraulic_conductivity",
        "hydraulic_diffusivity",
        "porosity",
    ):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and > 0")
    for name in (
        "storm_recharge",
        "horizontal_pga",
        "vertical_pga",
        "runout_distance",
        "interevent_days",
    ):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and >= 0")
    if args.rows is not None and (args.rows < 3 or args.cols < 3):
        raise ValueError("--rows and --cols must both be at least 3")
    if not 0.0 <= args.initial_wetness <= 1.0:
        raise ValueError("--initial-wetness must lie within [0, 1]")


def _make_grid(args: argparse.Namespace):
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
    return grid, initial_soil


def _initial_iverson_water_table_depth(grid, initial_wetness: float) -> np.ndarray:
    """Return a water-table depth that reproduces the requested initial wetness."""
    soil_depth = np.asarray(grid.at_node["soil__depth"], dtype=float)
    slope = np.asarray(
        grid.calc_slope_at_node(elevs="topographic__elevation"), dtype=float
    )
    beta = np.cos(slope) ** 2
    pressure_head = initial_wetness * soil_depth
    water_table_depth = np.zeros_like(soil_depth)
    active = soil_depth > 0.0
    water_table_depth[active] = np.maximum(
        soil_depth[active] - pressure_head[active] / beta[active], 0.0
    )
    return water_table_depth


def _advance_hydrology(hydrology, model: str, duration: float, flux: float) -> None:
    """Advance either hydrology using the physically appropriate flux name."""
    if model == "gdp":
        hydrology.run_one_step(duration, recharge_rate=flux)
    else:
        hydrology.run_one_step(duration, infiltration_rate=flux)


def _reconcile_hydrology_after_runout(
    hydrology,
    model: str,
    routing_seconds: float,
    initial_wetness: float,
) -> bool:
    """Reconcile changed terrain and report whether pressure history was reset."""
    if model == "gdp":
        expelled = hydrology.reconcile_after_terrain_change()
        hydrology.update_runoff_field(
            expelled / routing_seconds if routing_seconds > 0.0 else 0.0
        )
        return False
    hydrology.grid.at_node["iverson__initial_water_table_depth"][:] = (
        _initial_iverson_water_table_depth(hydrology.grid, initial_wetness)
    )
    hydrology.reconcile_after_terrain_change(reset_history=True)
    hydrology.update_runoff_field()
    return True


def _run_order(order: str, args: argparse.Namespace) -> list[dict]:
    grid, initial_soil = _make_grid(args)
    if args.hydrology_model == "gdp":
        hydrology = create_wetness_coupler(
            grid,
            "gdp",
            hydraulic_conductivity=args.hydraulic_conductivity,
            porosity=args.porosity,
            initial_relative_wetness=args.initial_wetness,
        )
    else:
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
    horizontal_pga = grid.at_node["earthquake__horizontal_pga"]
    vertical_pga = grid.at_node["earthquake__vertical_pga"]
    core = grid.core_nodes
    snapshots: list[dict] = []
    previous_unstable = None
    elapsed_seconds = 0.0

    for event in mixed_event_schedule(order, args):
        if event.delay_before_seconds > 0.0:
            _advance_hydrology(
                hydrology, args.hydrology_model, event.delay_before_seconds, 0.0
            )
            elapsed_seconds += event.delay_before_seconds
            hydrology.update_runoff_field()
            router.run_one_step()

        # Resetting these fields is part of the experiment contract: the storm
        # following an earthquake must not inherit its shaking.
        horizontal_pga[core] = event.horizontal_pga
        vertical_pga[core] = event.vertical_pga
        if event.duration_seconds > 0.0:
            _advance_hydrology(
                hydrology,
                args.hydrology_model,
                event.duration_seconds,
                event.recharge_rate,
            )
            elapsed_seconds += event.duration_seconds
            hydrology.update_runoff_field()
            router.run_one_step()

        landslider.run_one_step()
        results = landslider.results
        state = {
            "wetness": results["relative_wetness"].copy(),
            "factor_of_safety": results["factor_of_safety"].copy(),
            "unstable": results["unstable_mask"].copy(),
            "selected_labels": results["selected_labels"].copy(),
        }
        if previous_unstable is None:
            newly_unstable = np.zeros(grid.number_of_nodes, dtype=bool)
            source_nodes = np.array([], dtype=int)
        else:
            newly_unstable, source_nodes = activated_candidate_sources(
                state["selected_labels"], state["unstable"], previous_unstable
            )

        final_labels = (
            results["split_labels"]
            if results["split_labels"] is not None
            else results["aspect_labels"]
        )
        candidate_ids = np.unique(final_labels[final_labels > 0])
        properties = results["group_properties"].copy().reset_index(drop=True)
        if len(properties) != candidate_ids.size:
            raise RuntimeError(
                "Candidate-property rows do not match final candidate labels"
            )
        active_ids = np.unique(state["selected_labels"][source_nodes])
        active_ids = active_ids[active_ids > 0]
        properties.insert(0, "candidate_label", candidate_ids)
        properties["selected"] = properties["candidate_label"].isin(active_ids)

        event_erosion = np.zeros(grid.number_of_nodes)
        event_deposition = np.zeros(grid.number_of_nodes)
        pressure_history_reset = False
        if event.event_type != "initial":
            runout.run_one_step(
                source_nodes=source_nodes,
                runout_distance=args.runout_distance,
            )
            event_erosion = runout.results["erosion"].copy()
            event_deposition = runout.results["deposition"].copy()
            if not np.isclose(event_erosion.sum(), event_deposition.sum()):
                raise RuntimeError(f"Runout mass balance failed during {order}")
            grid.at_node["topographic__elevation"][:] = (
                grid.at_node["bedrock__elevation"] + grid.at_node["soil__depth"]
            )
            terrain_changed = np.any(
                ~np.isclose(runout.results["soil_depth_change"], 0.0)
            )
            if terrain_changed:
                pressure_history_reset = _reconcile_hydrology_after_runout(
                    hydrology,
                    args.hydrology_model,
                    event.duration_seconds,
                    args.initial_wetness,
                )
            else:
                hydrology.update_runoff_field()
            router.run_one_step()
            landslider.acknowledge_external_state_updated()

        cumulative_soil_change = grid.at_node["soil__depth"] - initial_soil
        snapshots.append(
            {
                "order": order,
                "name": event.name,
                "label": event.label,
                "event_type": event.event_type,
                "hydrology_model": args.hydrology_model,
                "pressure_history_reset_after_runout": pressure_history_reset,
                "trigger_number": event.trigger_number,
                "delay_before_hours": event.delay_before_seconds / SECONDS_PER_HOUR,
                "elapsed_hours": elapsed_seconds / SECONDS_PER_HOUR,
                **state,
                "horizontal_pga": horizontal_pga.copy(),
                "vertical_pga": vertical_pga.copy(),
                "newly_unstable": newly_unstable,
                "source_nodes": source_nodes.copy(),
                "group_properties": properties,
                "event_erosion": event_erosion,
                "event_deposition": event_deposition,
                "cumulative_soil_change": cumulative_soil_change.copy(),
                "shape": grid.shape,
                "core_nodes": core.copy(),
            }
        )

        if event.event_type != "initial":
            # Stable→unstable activation must compare the next event with the
            # physical inter-event state. Shaking is an event-local forcing,
            # so remove it before establishing the post-earthquake baseline.
            # Without this reset, a later storm could be suppressed merely
            # because the same node was unstable while PGA was still active.
            if event.event_type == "earthquake":
                horizontal_pga[core] = 0.0
                vertical_pga[core] = 0.0
            landslider.run_one_step()
            previous_unstable = landslider.results["unstable_mask"].copy()
        else:
            previous_unstable = state["unstable"]

    np.testing.assert_allclose(
        grid.at_node["topographic__elevation"],
        grid.at_node["bedrock__elevation"] + grid.at_node["soil__depth"],
    )
    return snapshots


def _analysis_run(snapshot: dict) -> dict:
    """Adapt one event snapshot to the public run-analysis interface."""
    return {
        "summary": {
            "run_id": (
                f"{snapshot['order'].replace('-', ' → ')}\n"
                f"Trigger {snapshot['trigger_number']}: {snapshot['event_type']}"
            ),
            "event_type": snapshot["event_type"],
            "trigger_number": snapshot["trigger_number"],
            "order_label": snapshot["order"].replace("-", " → "),
        },
        "regions": snapshot["group_properties"],
    }


def _write_trigger_distribution_comparison(
    output_dir: Path,
    sequences: list[list[dict]],
    filename: str = "trigger_sequence_distribution_changes.png",
) -> None:
    """Plot first- and second-trigger model distributions by event order."""
    runs = []
    for sequence in sequences:
        for snapshot in sequence:
            if snapshot["event_type"] == "initial":
                continue
            runs.append(_analysis_run(snapshot))

    figure = plot_trigger_sequence_distributions(
        runs,
        output_path=output_dir / filename,
    )
    plt.close(figure)


def _write_snapshots(path: Path, sequences: list[list[dict]]) -> None:
    """Save full-grid event rasters for reproducible follow-up analysis."""
    arrays = {}
    for sequence in sequences:
        for snapshot in sequence:
            prefix = f"{snapshot['order']}__{snapshot['name']}"
            for key in (
                "wetness",
                "factor_of_safety",
                "unstable",
                "newly_unstable",
                "horizontal_pga",
                "vertical_pga",
                "event_erosion",
                "event_deposition",
                "cumulative_soil_change",
            ):
                arrays[f"{prefix}__{key}"] = np.asarray(snapshot[key])
            arrays[f"{prefix}__pressure_history_reset_after_runout"] = np.asarray(
                snapshot["pressure_history_reset_after_runout"]
            )
    arrays["grid_shape"] = np.asarray(sequences[0][0]["shape"], dtype=int)
    np.savez_compressed(path, **arrays)


def _plot_sequences(path: Path, sequences: list[list[dict]]) -> None:
    snapshots = [snapshot for sequence in sequences for snapshot in sequence]
    fig, axes = plt.subplots(5, 6, figsize=(19, 15), layout="constrained")
    binary_cmap = ListedColormap(["#f4f4f4", "#b2182b"])
    soil_limit = max(
        float(
            np.nanpercentile(
                np.concatenate(
                    [np.abs(item["cumulative_soil_change"]) for item in snapshots]
                ),
                99.5,
            )
        ),
        1.0e-6,
    )
    rows = (
        ("wetness", "Relative wetness", "Blues", 0.0, 1.0, None),
        ("resultant_pga", "Resultant PGA (g)", "Purples", 0.0, None, None),
        ("unstable", "Currently unstable", binary_cmap, 0.0, 1.0, None),
        ("newly_unstable", "Stable → unstable", binary_cmap, 0.0, 1.0, None),
        (
            "cumulative_soil_change",
            "Cumulative soil change (m)",
            "RdBu",
            None,
            None,
            TwoSlopeNorm(vmin=-soil_limit, vcenter=0.0, vmax=soil_limit),
        ),
    )
    pga_max = max(
        float(np.nanmax(np.hypot(item["horizontal_pga"], item["vertical_pga"])))
        for item in snapshots
    )
    row_images = []
    for column, snapshot in enumerate(snapshots):
        shape = snapshot["shape"]
        core = snapshot["core_nodes"]
        for row, (key, row_label, cmap, vmin, vmax, norm) in enumerate(rows):
            if key == "resultant_pga":
                values = np.hypot(snapshot["horizontal_pga"], snapshot["vertical_pga"])
                vmax = pga_max
            else:
                # Boolean arrays must be promoted before masking boundaries;
                # otherwise NaN is coerced to True and appears as a red frame.
                values = np.asarray(snapshot[key], dtype=float).copy()
            if key in {"unstable", "newly_unstable", "resultant_pga"}:
                boundary = np.ones(values.size, dtype=bool)
                boundary[core] = False
                values[boundary] = np.nan
            image = axes[row, column].imshow(
                values.reshape(shape),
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
                n_new = int(np.count_nonzero(snapshot["newly_unstable"][core]))
                n_sources = int(snapshot["source_nodes"].size)
                axes[row, column].set_title(
                    f"{snapshot['label']}\nnew={n_new:,}; sources={n_sources:,}",
                    fontsize=10,
                )
            if column == 0:
                axes[row, column].set_ylabel(row_label)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])

    for row in (0, 1, 4):
        fig.colorbar(row_images[row], ax=axes[row, :], shrink=0.85)
    fig.legend(
        handles=[Patch(facecolor="#b2182b", label="True")],
        loc="outside right center",
        frameon=False,
        title="Binary masks",
    )
    axes[0, 1].text(
        1.08,
        1.32,
        "storm → earthquake",
        transform=axes[0, 1].transAxes,
        ha="center",
        fontsize=14,
        weight="bold",
    )
    axes[0, 4].text(
        1.08,
        1.32,
        "earthquake → storm",
        transform=axes[0, 4].transAxes,
        ha="center",
        fontsize=14,
        weight="bold",
    )
    for row in range(5):
        axes[row, 2].spines["right"].set_linewidth(2.0)
        axes[row, 2].spines["right"].set_color("black")
    interevent_hours = max(
        snapshot["delay_before_hours"] for snapshot in snapshots
    )
    hydrology_model = snapshots[0]["hydrology_model"].upper()
    reset_note = (
        "; Iverson pressure history reset after runout"
        if snapshots[0]["hydrology_model"] == "iverson"
        else ""
    )
    fig.suptitle(
        f"Nepal mixed-trigger inheritance test ({hydrology_model}) — "
        "deterministic candidate selection\n"
        "Stability is pre-runout; soil change is post-runout and cumulative; "
        f"inter-event gap={interevent_hours / 24.0:g} d; SPACE off{reset_note}",
        fontsize=15,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_summary(path: Path, sequences: list[list[dict]]) -> None:
    rows = []
    for sequence in sequences:
        for snapshot in sequence:
            core = snapshot["core_nodes"]
            rows.append(
                {
                    "hydrology_model": snapshot["hydrology_model"],
                    "order": snapshot["order"],
                    "phase": snapshot["name"],
                    "trigger_number": snapshot["trigger_number"],
                    "delay_before_hours": snapshot["delay_before_hours"],
                    "elapsed_hours": snapshot["elapsed_hours"],
                    "space_enabled": False,
                    "pressure_history_reset_after_runout": snapshot[
                        "pressure_history_reset_after_runout"
                    ],
                    "mean_core_wetness": float(np.mean(snapshot["wetness"][core])),
                    "horizontal_pga_g": float(
                        np.nanmean(snapshot["horizontal_pga"][core])
                    ),
                    "vertical_pga_g": float(np.nanmean(snapshot["vertical_pga"][core])),
                    "unstable_core_nodes": int(
                        np.count_nonzero(snapshot["unstable"][core])
                    ),
                    "newly_unstable_core_nodes": int(
                        np.count_nonzero(snapshot["newly_unstable"][core])
                    ),
                    "runout_source_nodes": int(snapshot["source_nodes"].size),
                    "event_erosion_node_m": float(snapshot["event_erosion"].sum()),
                    "event_deposition_node_m": float(
                        snapshot["event_deposition"].sum()
                    ),
                    "cumulative_changed_soil_nodes": int(
                        np.count_nonzero(
                            ~np.isclose(snapshot["cumulative_soil_change"], 0.0)
                        )
                    ),
                }
            )
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = _parse_args()
    _validate_args(args)
    if not args.dem.exists():
        raise FileNotFoundError(f"Nepal DEM not found: {args.dem}")
    sequences = [
        _run_order("storm-earthquake", args),
        _run_order("earthquake-storm", args),
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "nepal_mixed_trigger" if args.hydrology_model == "gdp" else (
        "nepal_iverson_mixed_trigger"
    )
    figure_path = args.output_dir / f"{prefix}_sequences.png"
    summary_path = args.output_dir / f"{prefix}_summary.csv"
    snapshot_path = args.output_dir / f"{prefix}_snapshots.npz"
    distribution_filename = (
        "trigger_sequence_distribution_changes.png"
        if args.hydrology_model == "gdp"
        else "iverson_trigger_sequence_distribution_changes.png"
    )
    _plot_sequences(figure_path, sequences)
    _write_summary(summary_path, sequences)
    _write_snapshots(snapshot_path, sequences)
    _write_trigger_distribution_comparison(
        args.output_dir, sequences, distribution_filename
    )
    rows, cols = sequences[0][0]["shape"]
    print(f"Grid per sequence: {rows} rows x {cols} columns")
    print(
        f"Hydrology: {args.hydrology_model}; inter-event gap: "
        f"{args.interevent_days:g} days of zero input; "
        "SPACE/regolith production disabled"
    )
    for sequence in sequences:
        for snapshot in sequence:
            core = snapshot["core_nodes"]
            print(
                f"{snapshot['order']}/{snapshot['name']}: "
                f"t={snapshot['elapsed_hours']:.1f} h, "
                f"wetness={np.mean(snapshot['wetness'][core]):.4f}, "
                f"unstable={np.count_nonzero(snapshot['unstable'][core]):,}, "
                f"new={np.count_nonzero(snapshot['newly_unstable'][core]):,}, "
                f"sources={snapshot['source_nodes'].size:,}"
            )
    print(f"Saved {figure_path}")
    print(f"Saved {summary_path}")
    print(f"Saved {snapshot_path}")
    print(
        "Saved first-versus-second trigger distribution comparison to "
        f"{args.output_dir / distribution_filename}"
    )


if __name__ == "__main__":
    main()
