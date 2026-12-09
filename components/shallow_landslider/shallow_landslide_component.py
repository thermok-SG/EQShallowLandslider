"""
Grid-based simulation of coseismic shallow landslides

@author: Suryodoy Ghoshal
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from landlab.core.model_component import Component
from scipy import ndimage as _nd
from scipy.ndimage import (
    binary_dilation as _binary_dilation,
)
from scipy.ndimage import (
    binary_fill_holes as _binary_fill_holes,
)
from scipy.ndimage import (
    gaussian_filter as _gaussian_filter,
)
from scipy.ndimage import (
    generate_binary_structure as _generate_binary_structure,
)
from scipy.ndimage import (
    label as _label,
)
from scipy.special import expit as _expit

from .shallow_landslide_runout import ShallowLandslideRunout

# from joblib import Parallel, delayed

try:
    from tqdm import tqdm as _tqdm
except Exception:
    _tqdm = None
    
import time as _time
from contextlib import contextmanager as _contextmanager

logger = logging.getLogger("landslider")


class _RegionProperties:
    """Small subset of ``skimage.measure.regionprops`` used internally.

    Keeping these measurements local avoids requiring scikit-image merely for
    connected-region geometry. The formulas match the 2-D, unit-spacing
    behavior needed by the splitting and reporting routines below.
    """

    def __init__(self, labels: np.ndarray, label: int, region_slice: tuple[slice, ...]):
        self.label = label
        self._labels = labels
        self._slice = region_slice
        self._coords = None
        self._inertia_tensor = None
        self._inertia_tensor_eigvals = None

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (
            self._slice[0].start,
            self._slice[1].start,
            self._slice[0].stop,
            self._slice[1].stop,
        )

    @property
    def coords(self) -> np.ndarray:
        if self._coords is None:
            local_coords = np.argwhere(self._labels[self._slice] == self.label)
            self._coords = local_coords + np.array(
                [self._slice[0].start, self._slice[1].start]
            )
        return self._coords

    @property
    def area(self) -> float:
        return float(len(self.coords))

    @property
    def centroid(self) -> tuple[float, float]:
        return tuple(self.coords.mean(axis=0))

    @property
    def inertia_tensor(self) -> np.ndarray:
        if self._inertia_tensor is None:
            centered = self.coords.astype(float) - self.coords.mean(axis=0)
            variance_row, variance_col = np.mean(centered**2, axis=0)
            covariance = np.mean(centered[:, 0] * centered[:, 1])
            self._inertia_tensor = np.array(
                [[variance_col, -covariance], [-covariance, variance_row]]
            )
        return self._inertia_tensor

    @property
    def inertia_tensor_eigvals(self) -> np.ndarray:
        if self._inertia_tensor_eigvals is None:
            eigvals = np.linalg.eigvalsh(self.inertia_tensor)
            self._inertia_tensor_eigvals = np.clip(eigvals[::-1], 0.0, None)
        return self._inertia_tensor_eigvals

    @property
    def axis_major_length(self) -> float:
        return float(4.0 * np.sqrt(self.inertia_tensor_eigvals[0]))

    @property
    def axis_minor_length(self) -> float:
        return float(4.0 * np.sqrt(self.inertia_tensor_eigvals[-1]))

    @property
    def orientation(self) -> float:
        a, b, _, c = self.inertia_tensor.flat
        if a == c:
            return np.pi / 4.0 if b < 0 else -np.pi / 4.0
        return float(0.5 * np.arctan2(-2.0 * b, c - a))

    @property
    def eccentricity(self) -> float:
        major, minor = self.inertia_tensor_eigvals
        if major == 0.0:
            return 0.0
        return float(np.sqrt(1.0 - minor / major))


def _regionprops(labels: np.ndarray) -> list[_RegionProperties]:
    """Return the properties used by this component for each nonzero label."""
    labels = np.asarray(labels)
    if labels.ndim != 2:
        raise ValueError("Region properties require a 2-D label array")

    regions = []
    for label, region_slice in enumerate(_nd.find_objects(labels), start=1):
        if region_slice is not None:
            regions.append(_RegionProperties(labels, label, region_slice))
    return regions

@_contextmanager
def _log_stage(name: str):
    """Context manager that logs start, elapsed time, and any exception for a pipeline stage."""
    logger.info(f"[START] {name}")
    t0 = _time.perf_counter()
    try:
        yield
    except Exception as exc:
        elapsed = _time.perf_counter() - t0
        logger.error(f"[FAILED] {name} — raised {type(exc).__name__} after {elapsed:.1f}s: {exc}")
        raise
    else:
        elapsed = _time.perf_counter() - t0
        logger.info(f"[DONE]  {name} — {elapsed:.1f}s")


class ShallowLandslider(Component):
    r"""
    Predict shallow landslide initiation & selection on a Landlab grid.

    This component computes node-wise stability metrics, identifies contiguous
    unstable regions, fills enclosed holes in their candidate footprints,
    sub-groups the filled regions by aspect, optionally splits groups by
    measured length-width relationships (KDE-informed), selects candidate
    landslides with deterministic, seismic-probabilistic, hydrologic, or
    PGA-weighted strategies,
    and can compute Newmark displacement.

    Optional runout can use either Newmark-thresholded seismic sources or the
    selected physically unstable nodes directly. To use runout, run
    `PriorityFloodFlowRouter` first with `separate_hill_flow=True` so the grid
    contains `hill_flow__receiver_node` and
    `hill_flow__receiver_proportions`.

    Notes
    -----
    External setup (DEM, flow routing, terrain attributes, soil depth,
    PGA generation) is expected to be done outside the component to keep the
    class simple. The component reads `topographic__elevation`, `soil__depth`,
    optional earthquake PGA fields, and `soil__relative_wetness` when
    ``wetness_source="field"``. Omitted PGA is zero; shaking must be supplied
    explicitly. Field-driven wetness is read on every stability evaluation so
    an external hydrology component can update it through time.
    """

    _name = "ShallowLandslider"
    _unit_agnostic = True

    # Minimal Landlab field info (inputs & outputs commonly used by this component)
    _info = {
        # Inputs
        "topographic__elevation": {
            "intent": "in",
            "mapping": "node",
            "dtype": float,
            "units": "m",
            "optional": False,
            "doc": "Land surface topographic elevation",
        },
        "soil__depth": {
            "intent": "in",
            "mapping": "node",
            "dtype": float,
            "units": "m",
            "optional": False,
            "doc": "Depth of soil or weathered bedrock",
        },
        "soil__relative_wetness": {
            "intent": "in",
            "mapping": "node",
            "dtype": float,
            "units": "-",
            "optional": True,
            "doc": (
                "Relative saturated thickness of the potentially unstable soil "
                "column. Required when wetness_source='field'; values at core "
                "nodes must be finite and between zero and one."
            ),
        },
        "soil__failed_material_fraction": {
            "intent": "inout",
            "mapping": "node",
            "dtype": float,
            "units": "-",
            "optional": True,
            "doc": (
                "Thickness fraction of the soil column composed of previously "
                "failed and redeposited material. Used when "
                "failed_material_cohesion is configured."
            ),
        },
        "soil__effective_cohesion": {
            "intent": "out",
            "mapping": "node",
            "dtype": float,
            "units": "Pa",
            "optional": True,
            "doc": (
                "Depth-averaged effective cohesion calculated from intact and "
                "failed-material fractions."
            ),
        },
        "earthquake__horizontal_pga": {
            "intent": "in",
            "mapping": "node",
            "dtype": float,
            "units": "g",
            "optional": True,
            "doc": "Horizontal PGA (multiples of g).",
        },
        "earthquake__vertical_pga": {
            "intent": "in",
            "mapping": "node",
            "dtype": float,
            "units": "g",
            "optional": True,
            "doc": "Vertical PGA (multiples of g).",
        },
        "landslide__runout_distance": {
            "intent": "in",
            "mapping": "node",
            "dtype": float,
            "units": "m",
            "optional": True,
            "doc": (
                "Maximum source-node runout distance. Used when "
                "runout_source_mode='selected' and no constructor value is supplied."
            ),
        },
        # The selected candidates are the only persistent component output.
        # Intermediate arrays remain available through ``results``.
        "landslide__selected_labels": {
            "intent": "out",
            "mapping": "node",
            "dtype": int,
            "units": "-",
            "optional": False,
            "doc": "Labels of selected candidate landslides (0 for unselected).",
        },
    }

    def __init__(
        self,
        grid,
        cohesion_eff: float = 15000.0,
        angle_int_frict: float = 30.0,
        submerged_soil_proportion: float = 0.5,
        wetness_source: str = "constant",
        pga_h: Optional[np.ndarray | float] = None,
        pga_v: Optional[np.ndarray | float] = None,
        aspect_interval: int = 20,
        selection_method: str = "probabilistic",
        proportion_method: str = "conservative",
        custom_proportion: float = None,
        handle_small: str = "merge",
        random_seed: Optional[int] = None,
        time_shaking: float = 0.0,
        compute_displacement: bool = False,
        displacement_threshold: float = 0.0,
        enable_runout: bool = False,
        update_soil: bool = False,
        runout_source_mode: str = "newmark",
        runout_distance: float | np.ndarray | str | Callable | None = None,
        runout_distance_model: str = "prescribed",
        runout_claessens_parameters: Mapping[str, object] | None = None,
        runout_deposition_model: str = "endpoint",
        runout_deposition_parameters: Mapping[str, float] | None = None,
        evolve_landscape: bool = False,
        g: float = 9.81,
        split_by_width_config: Optional[dict] = None,
        verbose: bool = False,
        n_jobs: int = 1,
        failed_material_cohesion: float | None = None,
        newmark_logistic_intercept: float = -3.05,
        newmark_logistic_slope: float = 1.21,
        newmark_logistic_reference_displacement: float = 0.01,
        newmark_logistic_max_probability: float = 0.335,
    ):
        """
        Initialize the ShallowLandslider component.

        Parameters
        ----------
        grid : landlab.ModelGrid
            Landlab grid on which the component operates.
        cohesion_eff : float
            Effective cohesion of intact regolith (Pa).
        failed_material_cohesion : float, optional
            Effective cohesion (Pa) assigned to material after it has failed,
            moved, and been redeposited by runout. When supplied, the component
            maintains ``soil__failed_material_fraction`` and calculates a
            depth-averaged ``soil__effective_cohesion`` between this value and
            ``cohesion_eff``. It must not exceed ``cohesion_eff``. The default
            ``None`` disables material-strength memory and preserves the
            scalar-cohesion behavior.
        angle_int_frict : float
            Angle of internal friction **in degrees**.
        submerged_soil_proportion : float, optional
            Fixed relative wetness of the potentially unstable soil column,
            constrained to [0, 1]. Used only when ``wetness_source="constant"``.
            The default is 0.5. This parameter retains the pre-2.0 interface.
        wetness_source : {"constant", "field"}, optional
            Source of relative wetness used by the unchanged ShallowLandslider
            stability equations. ``"constant"`` uses
            ``submerged_soil_proportion``. ``"field"`` requires the node field
            ``soil__relative_wetness`` and reads its current values on every
            stability evaluation. Default ``"constant"``.
        pga_h, pga_v : float or array-like, optional
            Horizontal/vertical PGA in multiples of g. If omitted and no
            corresponding grid field exists, PGA is zero. Shaking must be
            supplied explicitly.
        aspect_interval : int, optional
            Degrees per aspect zone for subgrouping. Default 20.
        selection_method : {"all", "probabilistic", "newmark_logistic", "hydrologic", "pga_weighted"}
            Candidate selection strategy. ``"hydrologic"`` min-max inverts
            critical relative wetness over candidate nodes and uses the result
            as an uncalibrated selection weight. ``"newmark_logistic"`` uses
            candidate-mean potential Newmark displacement in a capped logistic
            occurrence curve and samples every candidate independently. Default
            ``"probabilistic"``.
        proportion_method : str, optional
            Proportion rule for probabilistic selection (e.g., "conservative").
        random_seed : int, optional
            Seed for reproducible stochastic choices.
        time_shaking : float, optional
            Duration (s) for Newmark displacement computation when enabled.
        compute_displacement : bool, optional
            If True, compute Newmark displacement on selected labels.
        displacement_threshold : float, optional
            Threshold (m) for reporting high-displacement nodes (not used internally).
        enable_runout : bool, optional
            If True, initialize the optional runout subcomponent. Requires
            hill-flow receiver fields from `PriorityFloodFlowRouter` with
            `separate_hill_flow=True`.
        update_soil : bool, optional
            If True, create a default `soil__depth` field if absent. When
            combined with `enable_runout=True`, runout erosion/deposition
            modifies `soil__depth` and `topographic__elevation`.
        runout_source_mode : {"newmark", "selected"}, optional
            ``"newmark"`` preserves seismic behavior and uses selected nodes
            whose computed displacement exceeds ``displacement_threshold``.
            ``"selected"`` uses selected physically unstable nodes directly
            and does not require Newmark displacement.
        runout_distance : float, array-like, field name, callable, or None
            Maximum runout distance in metres for selected-source runout using
            ``runout_distance_model="prescribed"``. A scalar applies to every
            source, an array must contain one value per node, a string names a
            node field, and a callable receives ``(grid, source_nodes)``. If
            None, the optional node field ``landslide__runout_distance`` is
            used when present.
        runout_distance_model : {"prescribed", "claessens"}, optional
            Mobility model used with ``runout_source_mode="selected"``.
            ``"claessens"`` applies the group-level distance criterion from
            Claessens et al. (2007): steepest-descent routing continues to the
            first node below a minimum movement slope, then the depositional
            reach is a fraction of the elevation lost from the group head.
        runout_claessens_parameters : mapping, optional
            Parameters for the Claessens distance criterion. ``fraction`` is
            the dimensionless multiplier in ``R = fraction * vertical_drop``
            (default 0.4), and ``minimum_movement_slope`` is the local slope in
            degrees below which deposition begins (default 10). Set it to
            ``"auto"`` to use a clipped percentile of finite positive
            landscape slopes; ``landscape_slope_percentile`` (default 25) and
            ``landscape_slope_bounds`` (default [5, 30] degrees) control that
            estimate.
        runout_deposition_model : {"endpoint", "bedrock"}, optional
            Deposition rule applied by the distance-limited transport kernel.
            ``"endpoint"`` preserves the original all-at-endpoint behavior.
            ``"bedrock"`` progressively deposits material with the nonlinear
            BedrockLandslider transport-length relation.
        runout_deposition_parameters : mapping, optional
            Parameters for progressive deposition. ``critical_slope`` is in
            degrees and defaults to ``angle_int_frict``. It is converted to a
            dimensionless gradient before transport.
        evolve_landscape : bool, optional
            Require landscape-changing runout and enforce an external-state
            refresh between events. After runout, soil depth and topographic
            elevation are updated, slope/aspect are refreshed, and
            ``terrain_dirty`` becomes true until the driver acknowledges that
            routing and hydrologic derivatives were recomputed.
        g : float, optional
            Gravitational acceleration (m s^-2). Default 9.81.
        split_by_width_config : dict, optional
            Config dict for recursive KDE-based splitting.
        verbose : bool, optional
            If True, print progress information.
        """
        if "soil__depth" not in grid.at_node and update_soil:
            h = grid.add_zeros("soil__depth", at="node")
            h[:] = 0.5

        super().__init__(grid)
        self._initialize_required_output_fields()
        self.cohesion_eff = float(cohesion_eff)
        self.failed_material_cohesion = (
            None
            if failed_material_cohesion is None
            else float(failed_material_cohesion)
        )
        if not np.isfinite(self.cohesion_eff) or self.cohesion_eff < 0.0:
            raise ValueError("cohesion_eff must be finite and non-negative")
        if self.failed_material_cohesion is not None:
            if (
                not np.isfinite(self.failed_material_cohesion)
                or self.failed_material_cohesion < 0.0
            ):
                raise ValueError(
                    "failed_material_cohesion must be finite and non-negative"
                )
            if self.failed_material_cohesion > self.cohesion_eff:
                raise ValueError(
                    "failed_material_cohesion cannot exceed cohesion_eff"
                )
        self.angle_int_frict = float(np.radians(angle_int_frict))
        self.submerged_soil_proportion = float(submerged_soil_proportion)
        self.wetness_source = str(wetness_source)
        if self.wetness_source not in {"constant", "field"}:
            raise ValueError(
                "wetness_source must be either 'constant' or 'field', got "
                f"{self.wetness_source!r}"
            )
        self._relative_wetness = None
        self._failed_material_fraction = None
        self._effective_cohesion = None
        self.aspect_interval = int(aspect_interval)
        self.selection_method = str(selection_method)
        self.proportion_method = str(proportion_method)
        self.custom_proportion = custom_proportion
        self.newmark_logistic_intercept = float(newmark_logistic_intercept)
        self.newmark_logistic_slope = float(newmark_logistic_slope)
        self.newmark_logistic_reference_displacement = float(
            newmark_logistic_reference_displacement
        )
        self.newmark_logistic_max_probability = float(
            newmark_logistic_max_probability
        )
        self.handle_small = str(handle_small)
        self.random_seed = random_seed
        self.time_shaking = float(time_shaking)
        self.compute_displacement = bool(compute_displacement)
        self.displacement_threshold = float(displacement_threshold)
        self.enable_runout = bool(enable_runout)
        self.update_soil = bool(update_soil)
        self.runout_source_mode = str(runout_source_mode)
        self.runout_distance = runout_distance
        self.runout_distance_model = str(runout_distance_model)
        self.runout_claessens_parameters = self._validate_claessens_parameters(
            runout_claessens_parameters
        )
        self.runout_deposition_model = str(runout_deposition_model).lower()
        self.runout_deposition_parameters = (
            self._validate_runout_deposition_parameters(
                runout_deposition_parameters,
                default_critical_slope=float(angle_int_frict),
            )
        )
        self.evolve_landscape = bool(evolve_landscape)
        self.g = float(g)
        self.split_by_width_config = split_by_width_config
        self.verbose = verbose
        self._n_jobs = int(n_jobs)

        # Internals
        self._fos = None
        self._a_transient = None
        self._a_driving = None
        self._a_diff = None
        self._critical_wetness = None
        self._unstable_mask = None
        self._labels = None
        self._filled_labels = None
        self._hole_fill_mask = None
        self._aspect_labels = None
        self._split_labels = None
        self._selected_labels = None
        self._selected_proportion = None
        self._selection_weight = None
        self._selection_metadata = None
        self._newmark = None
        self._high_disp_nodes = None
        self._input_soil_depth = None
        self._runout_distance_used = None
        self._runout_head_elevation = None
        self._runout_deposition_start_found = None
        self._runout_deposition_start_node = None
        self._runout_deposition_start_elevation = None
        self._runout_erosional_path_distance = None
        self._runout_vertical_drop = None
        self._runout_deposition_reach = None
        self._runout_claessens_slope_threshold = None
        self._failed_material_mass_balance_error = None
        self._group_properties_df = None
        self._terrain_dirty = False
        self._terrain_revision = 0

        if self.selection_method not in {
            "all",
            "probabilistic",
            "newmark_logistic",
            "hydrologic",
            "pga_weighted",
        }:
            raise ValueError(
                "selection_method must be 'all', 'probabilistic', "
                "'newmark_logistic', 'hydrologic', or 'pga_weighted'"
            )
        if not np.isfinite(self.newmark_logistic_intercept):
            raise ValueError("newmark_logistic_intercept must be finite")
        if not np.isfinite(self.newmark_logistic_slope) or self.newmark_logistic_slope <= 0.0:
            raise ValueError("newmark_logistic_slope must be finite and positive")
        if (
            not np.isfinite(self.newmark_logistic_reference_displacement)
            or self.newmark_logistic_reference_displacement <= 0.0
        ):
            raise ValueError(
                "newmark_logistic_reference_displacement must be finite and positive"
            )
        if (
            not np.isfinite(self.newmark_logistic_max_probability)
            or not 0.0 < self.newmark_logistic_max_probability <= 1.0
        ):
            raise ValueError(
                "newmark_logistic_max_probability must lie within (0, 1]"
            )
        if self.runout_source_mode not in {"newmark", "selected"}:
            raise ValueError(
                "runout_source_mode must be either 'newmark' or 'selected'"
            )
        if self.runout_distance_model not in {"prescribed", "claessens"}:
            raise ValueError(
                "runout_distance_model must be either 'prescribed' or 'claessens'"
            )
        if self.runout_deposition_model not in {"endpoint", "bedrock"}:
            raise ValueError(
                "runout_deposition_model must be either 'endpoint' or 'bedrock'"
            )
        if self.enable_runout and not self.update_soil:
            raise ValueError("enable_runout requires update_soil=True")
        if self.enable_runout and self.runout_source_mode == "newmark" and not self.compute_displacement:
            raise ValueError(
                "runout_source_mode='newmark' requires compute_displacement=True"
            )
        if self.evolve_landscape and not (self.enable_runout and self.update_soil):
            raise ValueError(
                "evolve_landscape=True requires enable_runout=True and update_soil=True"
            )
        if (
            self.enable_runout
            and self.runout_source_mode == "selected"
            and self.runout_distance_model == "prescribed"
            and self.runout_distance is None
            and "landslide__runout_distance" not in self.grid.at_node
        ):
            raise ValueError(
                "runout_source_mode='selected' requires runout_distance or the "
                "landslide__runout_distance node field"
            )
        self._initialize_variable_cohesion_fields()
        # Validate the configured wetness contract before creating optional
        # bedrock or PGA fields. Field mode is checked again before every
        # stability calculation because an external hydrology component may
        # modify the field between calls.
        self._relative_wetness = self._get_relative_wetness()

        # Ensure optional inputs
        z = self.grid.at_node["topographic__elevation"]
        if "bedrock__elevation" not in self.grid.at_node:
            br = self.grid.add_zeros("bedrock__elevation", at="node")
            soil_depth = (
                self.grid.at_node["soil__depth"]
                if "soil__depth" in self.grid.at_node
                else np.zeros_like(z)
            )
            br[:] = z - soil_depth

        # PGA fields
        self._pga_h = self._get_or_create_pga_field(
            "earthquake__horizontal_pga", pga_h
        )
        self._pga_v = self._get_or_create_pga_field(
            "earthquake__vertical_pga", pga_v
        )

        self._refresh_terrain_derivatives()

        if self.enable_runout:
            
            self._runout = ShallowLandslideRunout(grid)

    def _initialize_variable_cohesion_fields(self) -> None:
        """Create and validate persistent strength-memory fields when enabled."""
        if self.failed_material_cohesion is None:
            return

        fraction_name = "soil__failed_material_fraction"
        if fraction_name not in self.grid.at_node:
            self.grid.add_zeros(fraction_name, at="node", dtype=float)
        self._failed_material_fraction = self.grid.at_node[fraction_name]

        cohesion_name = "soil__effective_cohesion"
        if cohesion_name not in self.grid.at_node:
            self.grid.add_zeros(cohesion_name, at="node", dtype=float)
        self._effective_cohesion = self.grid.at_node[cohesion_name]
        self._update_effective_cohesion()

    def _update_effective_cohesion(self) -> np.ndarray | float:
        """Refresh and return cohesion used by the stability equations."""
        if self.failed_material_cohesion is None:
            return self.cohesion_eff

        fraction = np.asarray(self._failed_material_fraction, dtype=float)
        expected = (self.grid.number_of_nodes,)
        if fraction.shape != expected:
            raise ValueError(
                "soil__failed_material_fraction must have shape "
                f"{expected}, got {fraction.shape}"
            )
        if not np.all(np.isfinite(fraction)):
            raise ValueError("soil__failed_material_fraction must be finite")
        if np.any((fraction < 0.0) | (fraction > 1.0)):
            raise ValueError(
                "soil__failed_material_fraction must be between zero and one"
            )

        self._effective_cohesion[:] = (
            self.cohesion_eff * (1.0 - fraction)
            + self.failed_material_cohesion * fraction
        )
        return self._effective_cohesion

    def update_failed_material_after_runout(
        self,
        soil_depth_before: np.ndarray,
        erosion: np.ndarray | None = None,
        deposition: np.ndarray | None = None,
    ) -> None:
        """Conservatively mix newly failed deposits into the soil column.

        Existing failed material is assumed vertically mixed, so erosion removes
        it in proportion to the eroded thickness. Every transported deposit is
        marked as failed material, including intact regolith mobilized during
        the current event. This is a one-layer closure rather than a stratigraphic
        model. External sequence drivers that run ``ShallowLandslideRunout``
        directly should call this method after each transport step; omitted
        erosion and deposition arrays are read from the grid's runout fields.
        """
        if self.failed_material_cohesion is None:
            return

        soil_depth_before = np.asarray(soil_depth_before, dtype=float)
        if erosion is None:
            erosion = self.grid.at_node["landslide__erosion"]
        if deposition is None:
            deposition = self.grid.at_node["landslide__deposition"]
        self.update_failed_material_after_transport(
            soil_depth_before,
            erosion,
            deposition,
            deposited_failed_fraction=1.0,
        )

    def update_failed_material_after_transport(
        self,
        soil_depth_before: np.ndarray,
        erosion: np.ndarray,
        deposition: np.ndarray,
        *,
        deposited_failed_fraction: float | np.ndarray,
    ) -> None:
        """Update strength memory after an external sediment-transport step.

        Erosion removes the vertically mixed failed and intact material in
        proportion to their local fractions. Deposited material is mixed into
        the receiving soil column with the supplied failed-material fraction.
        Use zero for intact fluvial sediment and one for landslide runout.
        """
        if self.failed_material_cohesion is None:
            return

        expected_shape = (self.grid.number_of_nodes,)
        soil_depth_before = np.asarray(soil_depth_before, dtype=float)
        erosion = np.asarray(erosion, dtype=float)
        deposition = np.asarray(deposition, dtype=float)
        for name, values in (
            ("soil_depth_before", soil_depth_before),
            ("erosion", erosion),
            ("deposition", deposition),
        ):
            if values.shape != expected_shape:
                raise ValueError(
                    f"{name} must have shape {expected_shape}, got {values.shape}"
                )
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must be finite")
        if np.any(soil_depth_before < 0.0):
            raise ValueError("soil_depth_before must be non-negative")
        if np.any(erosion < 0.0) or np.any(deposition < 0.0):
            raise ValueError("erosion and deposition must be non-negative")

        deposited_fraction = np.broadcast_to(
            np.asarray(deposited_failed_fraction, dtype=float), expected_shape
        )
        if not np.all(np.isfinite(deposited_fraction)) or np.any(
            (deposited_fraction < 0.0) | (deposited_fraction > 1.0)
        ):
            raise ValueError(
                "deposited_failed_fraction must be finite and between zero and one"
            )
        fraction_before = np.asarray(
            self._failed_material_fraction, dtype=float
        ).copy()
        remaining_depth = np.maximum(soil_depth_before - erosion, 0.0)
        failed_depth_after = (
            fraction_before * remaining_depth
            + deposited_fraction * deposition
        )
        soil_depth_after = np.asarray(self.grid.at_node["soil__depth"], dtype=float)

        fraction_after = np.zeros_like(soil_depth_after)
        np.divide(
            failed_depth_after,
            soil_depth_after,
            out=fraction_after,
            where=soil_depth_after > 0.0,
        )
        tolerance = 1.0e-12
        if np.any(failed_depth_after > soil_depth_after + tolerance):
            raise RuntimeError(
                "failed-material bookkeeping exceeds the available soil depth"
            )
        np.clip(fraction_after, 0.0, 1.0, out=fraction_after)
        self._failed_material_fraction[:] = fraction_after
        expected_failed_depth = float(np.sum(failed_depth_after, dtype=float))
        actual_failed_depth = float(
            np.sum(fraction_after * soil_depth_after, dtype=float)
        )
        self._failed_material_mass_balance_error = (
            actual_failed_depth - expected_failed_depth
        )
        balance_tolerance = 1.0e-12 * max(1.0, expected_failed_depth)
        if abs(self._failed_material_mass_balance_error) > balance_tolerance:
            raise RuntimeError("failed-material mixing failed mass conservation")
        self._update_effective_cohesion()

    def _initialize_required_output_fields(self):
        """Create required output fields for Landlab component metadata checks."""
        for name, meta in self._info.items():
            if meta["intent"] == "out" and not meta["optional"]:
                at = meta["mapping"]
                if name not in self.grid[at]:
                    self.grid.add_zeros(name, at=at, dtype=meta["dtype"])

    @property
    def results(self) -> Dict[str, Any]:
        """
        Return a dictionary of cached arrays and the per-group properties table.

        Returns
        -------
        dict
            Contains keys: `relative_wetness`, `critical_relative_wetness`,
            `factor_of_safety`, `a_transient`, `a_driving`, `a_diff`,
            `unstable_mask`, `labels`, `filled_labels`, `hole_fill_mask`,
            `aspect_labels`, `split_labels`,
            `selected_labels`, `selected_proportion`, `newmark`,
            `high_displacement_nodes`, `group_properties` (DataFrame), and
            runout-owned diagnostics under `runout` when enabled.
        """
        return {
            "relative_wetness": self._relative_wetness,
            "failed_material_fraction": self._failed_material_fraction,
            "effective_cohesion": self._effective_cohesion,
            "failed_material_mass_balance_error": (
                self._failed_material_mass_balance_error
            ),
            "critical_relative_wetness": self._critical_wetness,
            "factor_of_safety": self._fos,
            "a_transient": self._a_transient,
            "a_driving": self._a_driving,
            "a_diff": self._a_diff,
            "unstable_mask": self._unstable_mask,
            "labels": self._labels,
            "filled_labels": self._filled_labels,
            "hole_fill_mask": self._hole_fill_mask,
            "aspect_labels": self._aspect_labels,
            "split_labels": self._split_labels,
            "selected_labels": self._selected_labels,
            "selected_proportion": self._selected_proportion,
            "selection_weight": self._selection_weight,
            "selection_metadata": self._selection_metadata,
            "selection_method": self.selection_method,
            "newmark": self._newmark,
            "high_displacement_nodes": self._high_disp_nodes,
            "input_soil_depth": self._input_soil_depth,
            "runout_distance": self._runout_distance_used,
            "runout_head_elevation": self._runout_head_elevation,
            "runout_deposition_start_found": (
                self._runout_deposition_start_found
            ),
            "runout_deposition_start_node": self._runout_deposition_start_node,
            "runout_deposition_start_elevation": (
                self._runout_deposition_start_elevation
            ),
            "runout_erosional_path_distance": (
                self._runout_erosional_path_distance
            ),
            "runout_vertical_drop": self._runout_vertical_drop,
            "runout_deposition_reach": self._runout_deposition_reach,
            "runout_claessens_slope_threshold": (
                self._runout_claessens_slope_threshold
            ),
            "runout_distance_model": self.runout_distance_model,
            "runout_deposition_model": self.runout_deposition_model,
            "group_properties": self._group_properties_df,
            "runout": self._runout.results if self.enable_runout else None,
            "terrain_dirty": self._terrain_dirty,
            "terrain_revision": self._terrain_revision,
        }

    @property
    def terrain_dirty(self) -> bool:
        """Whether external routing and hydrologic derivatives need refreshing."""
        return self._terrain_dirty

    def acknowledge_external_state_updated(self) -> None:
        """Clear the post-runout dirty flag after external state is refreshed.

        The caller must rerun flow routing and update any hydrologic fields that
        depend on topography before invoking this method. Local slope and aspect
        are recalculated defensively from the current topographic elevation.
        """
        self._refresh_terrain_derivatives()
        self._terrain_dirty = False

    def run_one_step(
        self, dt: Optional[float] = None, kde_input: Optional[dict] = None
    ):
        """
        Execute one end-to-end landslide selection step.

        Parameters
        ----------
        dt : float, optional
            Unused (kept for Landlab API consistency). If Newmark is computed,
            `time_shaking` controls duration.
        kde_input : dict, optional
            If provided, overrides `split_by_width_config` for KDE-based width splitting.
        """
        if self.evolve_landscape and self._terrain_dirty:
            raise RuntimeError(
                "The landscape changed during the previous event. Rerun flow "
                "routing, update topography-dependent hydrology, then call "
                "acknowledge_external_state_updated() before the next event."
            )

        t_total = _time.perf_counter()
        logger.info(
            f"=== run_one_step | grid {self.grid.shape[0]}×{self.grid.shape[1]} "
            f"({self.grid.number_of_nodes:,} nodes) | "
            f"selection={self.selection_method} | "
            f"KDE={'yes' if self.split_by_width_config else 'no'} | "
            f"n_jobs={self._n_jobs} ==="
        )
        
        if kde_input is not None:
            self.split_by_width_config = kde_input
        self._input_soil_depth = self.grid.at_node["soil__depth"].copy()
        self._compute_stability()
        self._identify_regions()
        self._fill_region_holes()
        self._filter_by_aspect_and_split()

        self._compute_group_properties()
        self._select_groups()
        
        if self.compute_displacement:
            self._compute_displacement(dt or self.time_shaking)

        if self.enable_runout and self.update_soil:
            self._run_runout()
                
        logger.info(
            f"=== run_one_step complete — total {_time.perf_counter() - t_total:.1f}s ==="
        )

    def _refresh_terrain_derivatives(self) -> None:
        """Recalculate the slope and aspect arrays used by the component."""
        aspect = self.grid.calc_aspect_at_node(
            elevs="topographic__elevation",
            unit="degrees",
            ignore_closed_nodes=True,
        )
        self._aspect = np.asarray(aspect, dtype=float).copy()
        self._aspect[self.grid.boundary_nodes] = np.nan

        slope = self.grid.calc_slope_at_node(elevs="topographic__elevation")
        self._slope_rad64 = np.asarray(slope, dtype=np.float64)
        self._slope_deg32 = np.degrees(self._slope_rad64).astype(
            np.float32, copy=False
        )

    @staticmethod
    def _validate_claessens_parameters(parameters):
        """Return normalized parameters for the Claessens distance law."""
        if parameters is None:
            parameters = {}
        if not isinstance(parameters, Mapping):
            raise TypeError("runout_claessens_parameters must be a mapping")
        allowed = {
            "fraction",
            "minimum_movement_slope",
            "landscape_slope_percentile",
            "landscape_slope_bounds",
        }
        unknown = set(parameters) - allowed
        if unknown:
            raise ValueError(
                "Unsupported runout_claessens_parameters: "
                + ", ".join(sorted(unknown))
            )

        fraction = float(parameters.get("fraction", 0.4))
        threshold = parameters.get("minimum_movement_slope", 10.0)
        if isinstance(threshold, str):
            if threshold.lower() != "auto":
                raise ValueError(
                    "runout Claessens minimum_movement_slope must be a number "
                    "or 'auto'"
                )
            threshold = "auto"
        else:
            threshold = float(threshold)

        normalized = {
            "fraction": fraction,
            "minimum_movement_slope": threshold,
        }
        if not np.isfinite(fraction):
            raise ValueError("runout Claessens fraction must be finite")
        if normalized["fraction"] < 0.0:
            raise ValueError("runout Claessens fraction cannot be negative")
        if threshold != "auto" and not (
            np.isfinite(threshold) and 0.0 <= threshold < 90.0
        ):
            raise ValueError(
                "runout Claessens minimum_movement_slope must be in [0, 90)"
            )
        if threshold == "auto":
            percentile = float(parameters.get("landscape_slope_percentile", 25.0))
            bounds = parameters.get("landscape_slope_bounds", (5.0, 30.0))
            if (
                not isinstance(bounds, (list, tuple, np.ndarray))
                or len(bounds) != 2
            ):
                raise ValueError(
                    "runout Claessens landscape_slope_bounds must contain two values"
                )
            bounds = tuple(float(value) for value in bounds)
            if not np.isfinite(percentile) or not 0.0 <= percentile <= 100.0:
                raise ValueError(
                    "runout Claessens landscape_slope_percentile must be in [0, 100]"
                )
            if (
                not np.all(np.isfinite(bounds))
                or not 0.0 <= bounds[0] < bounds[1] < 90.0
            ):
                raise ValueError(
                    "runout Claessens landscape_slope_bounds must satisfy "
                    "0 <= lower < upper < 90"
                )
            normalized["landscape_slope_percentile"] = percentile
            normalized["landscape_slope_bounds"] = bounds
        return normalized

    @staticmethod
    def _validate_runout_deposition_parameters(
        parameters, *, default_critical_slope
    ):
        """Return normalized parameters for path deposition."""
        if parameters is None:
            parameters = {}
        if not isinstance(parameters, Mapping):
            raise TypeError("runout_deposition_parameters must be a mapping")
        unknown = set(parameters) - {"critical_slope"}
        if unknown:
            raise ValueError(
                "Unsupported runout_deposition_parameters: "
                + ", ".join(sorted(unknown))
            )
        critical_slope = float(
            parameters.get("critical_slope", default_critical_slope)
        )
        if not np.isfinite(critical_slope) or not 0.0 < critical_slope < 90.0:
            raise ValueError(
                "runout deposition critical_slope must be finite and in (0, 90)"
            )
        return {"critical_slope": critical_slope}

    def _resolve_claessens_slope_threshold(self) -> float:
        """Resolve the fixed or landscape-percentile movement threshold."""
        configured = self.runout_claessens_parameters["minimum_movement_slope"]
        if configured != "auto":
            threshold = float(configured)
        else:
            slopes = np.asarray(self._slope_deg32[self.grid.core_nodes], dtype=float)
            slopes = slopes[np.isfinite(slopes) & (slopes > 0.0) & (slopes < 90.0)]
            if slopes.size == 0:
                raise ValueError(
                    "Cannot infer the Claessens movement slope: the landscape "
                    "has no finite positive core-node slopes"
                )
            percentile = self.runout_claessens_parameters[
                "landscape_slope_percentile"
            ]
            lower, upper = self.runout_claessens_parameters[
                "landscape_slope_bounds"
            ]
            threshold = float(
                np.clip(np.percentile(slopes, percentile), lower, upper)
            )
        self._runout_claessens_slope_threshold = threshold
        return threshold

    def _resolve_runout_distance(self, source_nodes: np.ndarray) -> np.ndarray:
        """Return a validated node-wise runout-distance array in metres."""
        specification = self.runout_distance
        if specification is None:
            specification = "landslide__runout_distance"

        if isinstance(specification, str):
            if specification not in self.grid.at_node:
                raise ValueError(
                    f"Runout-distance field {specification!r} does not exist"
                )
            values = np.asarray(self.grid.at_node[specification], dtype=float)
        elif callable(specification):
            values = np.asarray(specification(self.grid, source_nodes), dtype=float)
        else:
            values = np.asarray(specification, dtype=float)

        if values.ndim == 0:
            distances = np.full(self.grid.number_of_nodes, float(values))
        elif values.shape == (self.grid.number_of_nodes,):
            distances = values
        elif values.shape == (len(source_nodes),):
            distances = np.zeros(self.grid.number_of_nodes, dtype=float)
            distances[source_nodes] = values
        else:
            raise ValueError(
                "runout_distance must be scalar, contain one value per node, or "
                "contain one value per selected source"
            )

        source_distances = distances[source_nodes]
        if not np.all(np.isfinite(source_distances)):
            raise ValueError("runout_distance must be finite at all source nodes")
        if np.any(source_distances < 0.0):
            raise ValueError("runout_distance cannot be negative at source nodes")
        return distances

    def _steepest_descent_receiver(self, node: int) -> int | None:
        """Return the valid hill receiver with the steepest elevation drop."""
        receivers = np.asarray(
            self.grid.at_node["hill_flow__receiver_node"][node], dtype=int
        )
        proportions = np.asarray(
            self.grid.at_node["hill_flow__receiver_proportions"][node],
            dtype=float,
        )
        z = np.asarray(self.grid.at_node["topographic__elevation"], dtype=float)
        valid = (proportions > 0.0) & (receivers >= 0) & (receivers != node)
        if not np.any(valid):
            return None

        candidates = receivers[valid]
        distances = np.hypot(
            self.grid.node_x[candidates] - self.grid.node_x[node],
            self.grid.node_y[candidates] - self.grid.node_y[node],
        )
        gradients = (z[node] - z[candidates]) / distances
        downhill = np.isfinite(gradients) & (gradients > 0.0)
        if not np.any(downhill):
            return None
        candidates = candidates[downhill]
        gradients = gradients[downhill]
        return int(candidates[np.argmax(gradients)])

    def _claessens_deposition_start(
        self, head_node: int, threshold: float | None = None
    ) -> tuple[int | None, float]:
        """Trace to the first sub-threshold node, if one exists in-domain."""
        if threshold is None:
            threshold = self._resolve_claessens_slope_threshold()
        boundary = set(np.asarray(self.grid.boundary_nodes, dtype=int))
        current = int(head_node)
        distance = 0.0
        visited = {current}

        while True:
            if (
                np.isfinite(self._slope_deg32[current])
                and self._slope_deg32[current] < threshold
            ):
                return current, distance
            receiver = self._steepest_descent_receiver(current)
            if receiver is None or receiver in boundary or receiver in visited:
                return None, distance
            distance += float(
                np.hypot(
                    self.grid.node_x[receiver] - self.grid.node_x[current],
                    self.grid.node_y[receiver] - self.grid.node_y[current],
                )
            )
            current = receiver
            visited.add(current)

    def _resolve_claessens_runout_distance(
        self, source_nodes: np.ndarray
    ) -> np.ndarray:
        """Calculate one Claessens distance criterion per selected group."""
        source_nodes = np.asarray(source_nodes, dtype=int)
        labels = np.asarray(self._selected_labels, dtype=int)
        elevation = np.asarray(
            self.grid.at_node["topographic__elevation"], dtype=float
        )
        node_count = self.grid.number_of_nodes
        slope_threshold = self._resolve_claessens_slope_threshold()

        distances = np.zeros(node_count, dtype=float)
        head_elevations = np.full(node_count, np.nan, dtype=float)
        start_found = np.full(node_count, np.nan, dtype=float)
        start_nodes = np.full(node_count, np.nan, dtype=float)
        start_elevations = np.full(node_count, np.nan, dtype=float)
        erosional_distances = np.full(node_count, np.nan, dtype=float)
        vertical_drops = np.full(node_count, np.nan, dtype=float)
        deposition_reaches = np.full(node_count, np.nan, dtype=float)

        group_records = {}
        for label in np.unique(labels[source_nodes]):
            if label <= 0:
                continue
            nodes = source_nodes[labels[source_nodes] == label]
            head_node = int(nodes[np.argmax(elevation[nodes])])
            head_elevation = float(elevation[head_node])
            start_node, erosional_distance = self._claessens_deposition_start(
                head_node, slope_threshold
            )
            if start_node is None:
                start_node_value = np.nan
                start_elevation = np.nan
                vertical_drop = np.nan
                deposition_reach = np.nan
                total_distance = erosional_distance
            else:
                start_node_value = float(start_node)
                start_elevation = float(elevation[start_node])
                vertical_drop = max(head_elevation - start_elevation, 0.0)
                deposition_reach = float(
                    self.runout_claessens_parameters["fraction"] * vertical_drop
                )
                total_distance = erosional_distance + deposition_reach
            distances[nodes] = total_distance
            head_elevations[nodes] = head_elevation
            start_found[nodes] = float(start_node is not None)
            start_nodes[nodes] = start_node_value
            start_elevations[nodes] = start_elevation
            erosional_distances[nodes] = erosional_distance
            vertical_drops[nodes] = vertical_drop
            deposition_reaches[nodes] = deposition_reach
            group_records[int(label)] = {
                "runout_head_elevation_m": head_elevation,
                "runout_deposition_start_found": float(start_node is not None),
                "runout_deposition_start_node": start_node_value,
                "runout_deposition_start_elevation_m": start_elevation,
                "runout_erosional_path_distance_m": erosional_distance,
                "runout_vertical_drop_m": vertical_drop,
                "runout_deposition_reach_m": deposition_reach,
                "runout_distance_m": total_distance,
                "runout_minimum_movement_slope_deg": slope_threshold,
            }

        self._runout_head_elevation = head_elevations
        self._runout_deposition_start_found = start_found
        self._runout_deposition_start_node = start_nodes
        self._runout_deposition_start_elevation = start_elevations
        self._runout_erosional_path_distance = erosional_distances
        self._runout_vertical_drop = vertical_drops
        self._runout_deposition_reach = deposition_reaches

        if self._group_properties_df is not None:
            for column in (
                "runout_head_elevation_m",
                "runout_deposition_start_found",
                "runout_deposition_start_node",
                "runout_deposition_start_elevation_m",
                "runout_erosional_path_distance_m",
                "runout_vertical_drop_m",
                "runout_deposition_reach_m",
                "runout_distance_m",
                "runout_minimum_movement_slope_deg",
            ):
                if column not in self._group_properties_df:
                    self._group_properties_df[column] = np.nan
            for label, record in group_records.items():
                if label in self._group_properties_df.index:
                    for column, value in record.items():
                        self._group_properties_df.loc[label, column] = value

        return distances

    def _run_runout(self) -> None:
        """Run transport using Newmark or directly selected unstable sources."""
        if self.runout_source_mode == "newmark":
            distances = self._newmark
            source_nodes = np.where(
                np.isfinite(distances)
                & (distances > self.displacement_threshold)
            )[0]
        else:
            source_nodes = np.where(
                (self._selected_labels > 0) & self._unstable_mask
            )[0]
            if self.runout_distance_model == "claessens":
                distances = self._resolve_claessens_runout_distance(source_nodes)
            else:
                distances = self._resolve_runout_distance(source_nodes)
                self._runout_head_elevation = None
                self._runout_deposition_start_found = None
                self._runout_deposition_start_node = None
                self._runout_deposition_start_elevation = None
                self._runout_erosional_path_distance = None
                self._runout_vertical_drop = None
                self._runout_deposition_reach = None
                self._runout_claessens_slope_threshold = None

        self._runout_distance_used = np.full(
            self.grid.number_of_nodes, np.nan, dtype=float
        )
        self._runout_distance_used[source_nodes] = np.asarray(
            distances, dtype=float
        )[source_nodes]

        soil_depth_before = self.grid.at_node["soil__depth"].copy()

        # Run even for an empty source set so runout-owned outputs from the
        # preceding event are cleared.
        self._runout.run_one_step(
            source_nodes=source_nodes,
            runout_distance=distances,
            deposition_model=self.runout_deposition_model,
            deposition_critical_slope=np.tan(
                np.radians(
                    self.runout_deposition_parameters["critical_slope"]
                )
            ),
        )

        self.update_failed_material_after_runout(
            soil_depth_before,
            self.grid.at_node["landslide__erosion"],
            self.grid.at_node["landslide__deposition"],
        )

        changed = np.any(
            self.grid.at_node["landslide__soil_depth_change"] != 0.0
        )
        if changed:
            self.grid.at_node["topographic__elevation"][:] = (
                self.grid.at_node["bedrock__elevation"]
                + self.grid.at_node["soil__depth"]
            )
            self._refresh_terrain_derivatives()
            self._terrain_revision += 1
            self._terrain_dirty = True

    # ---------------------------------------------------------------------
    # Pipeline steps
    # ---------------------------------------------------------------------
    def _get_or_create_pga_field(self, name: str, provided) -> np.ndarray:
        """
        Create or return an existing PGA node field.

        Parameters
        ----------
        name : str
            Landlab node field name to use (e.g., 'earthquake__horizontal_pga').
        provided : float or array-like or None
            If None, leave the newly created field at zero. If scalar, populate
            core nodes with the scalar. If array, it must be size `n_nodes`.

        Returns
        -------
        np.ndarray
            Reference to the grid node field array.
        """
        if name in self.grid.at_node:
            return self.grid.at_node[name]
        arr = self.grid.add_zeros(name, at="node")
        if provided is not None:
            if np.isscalar(provided):
                arr[self.grid.core_nodes] = float(provided)
            else:
                provided = np.asarray(provided)
                if provided.size != self.grid.number_of_nodes:
                    raise ValueError(
                        f"{name} must be size (n_nodes,), got {provided.size}"
                    )
                arr[:] = provided
        arr[self.grid.boundary_nodes] = np.nan
        return arr

    def _get_relative_wetness(self) -> np.ndarray:
        """Return and validate the current node-wise relative wetness.

        Relative wetness, conventionally denoted by ``m``, is the fraction of
        the potentially unstable soil thickness occupied by saturated soil. It
        is not interchangeable with root-zone volumetric water content.

        In ``constant`` mode this method returns a zero-copy broadcast view of
        :attr:`submerged_soil_proportion`. In ``field`` mode it returns a view
        of ``soil__relative_wetness``. Field values are deliberately retrieved
        on every call so a hydrology component can update them through time
        without reconstructing ``ShallowLandslider``.

        Only core nodes are validated because Landlab boundary nodes may carry
        NaN sentinels. Core values must be finite and lie in the closed interval
        [0, 1]. Invalid hydrologic state raises rather than being silently
        clipped, which makes coupling and unit errors visible.
        """
        if self.wetness_source == "constant":
            value = float(self.submerged_soil_proportion)
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(
                    "submerged_soil_proportion must be finite and between 0 and 1 "
                    "when wetness_source='constant'"
                )
            return np.broadcast_to(value, (self.grid.number_of_nodes,))

        field_name = "soil__relative_wetness"
        if field_name not in self.grid.at_node:
            raise ValueError(
                f"{field_name} is required when wetness_source='field'"
            )

        wetness = np.asarray(self.grid.at_node[field_name], dtype=float)
        if wetness.shape != (self.grid.number_of_nodes,):
            raise ValueError(
                f"{field_name} must have shape ({self.grid.number_of_nodes},), "
                f"got {wetness.shape}"
            )

        core_wetness = wetness[self.grid.core_nodes]
        if not np.all(np.isfinite(core_wetness)):
            raise ValueError(f"{field_name} must be finite at all core nodes")
        if np.any((core_wetness < 0.0) | (core_wetness > 1.0)):
            raise ValueError(
                f"{field_name} must be between 0 and 1 at all core nodes"
            )
        return wetness

    def _compute_stability(self):
        """
        Compute per-node factor of safety and transient/drive accelerations.

        Diagnostics are cached on the component and exposed through
        :attr:`results`; they are not added to the grid as fields.
        """

        with _log_stage("_compute_stability"):
            n_nodes = self.grid.number_of_nodes
            relative_wetness = self._get_relative_wetness()
            cohesion = self._update_effective_cohesion()
            self._relative_wetness = relative_wetness
            core_wetness = relative_wetness[self.grid.core_nodes]
            core_cohesion = np.broadcast_to(cohesion, (n_nodes,))[
                self.grid.core_nodes
            ]
            logger.debug(
                f"  cohesion_eff={float(np.min(core_cohesion)):.1f}–"
                f"{float(np.max(core_cohesion)):.1f} Pa | "
                f"phi={np.degrees(self.angle_int_frict):.1f}° | "
                f"wetness_source={self.wetness_source} | "
                f"m_min={float(np.min(core_wetness)):.3f} | "
                f"m_max={float(np.max(core_wetness)):.3f}"
            )

            self._fos = self._factor_of_safety(
                self.grid,
                cohesion,
                self.angle_int_frict,
                submerged_soil_proportion=relative_wetness,
            )
            self._critical_wetness = self._critical_relative_wetness(
                self.grid,
                cohesion,
                self.angle_int_frict,
            )
            fos_valid = self._fos[np.isfinite(self._fos)]
            
            if fos_valid.size > 0:
                logger.info(
                    f"  FoS | min={fos_valid.min():.3f} "
                    f"median={np.median(fos_valid):.3f} "
                    f"max={fos_valid.max():.3f} | "
                    f"n_finite={len(fos_valid):,}/{n_nodes:,}"
                )
            else:
                logger.warning(
                    f"  FoS | no finite values in this tile "
                    f"(n_finite=0/{n_nodes:,})"
                )

            a_c, a_s, a_diff = self._critical_transient_acceleration(
                self.grid,
                cohesion,
                self.angle_int_frict,
                submerged_soil_proportion=relative_wetness,
                a_h=self._pga_h * self.g,
                a_v=self._pga_v * self.g,
            )
            self._a_transient, self._a_driving, self._a_diff = a_c, a_s, a_diff
            unstable = a_s > a_c
            unstable[self.grid.boundary_nodes] = False
            self._unstable_mask = unstable

            n_unstable = int(np.sum(unstable))
            logger.info(
                f"  Unstable nodes: {n_unstable:,}/{n_nodes:,} "
                f"({100.0 * n_unstable / n_nodes:.2f}%)"
            )

    def _identify_regions(self):
        """
        Label contiguous unstable regions (connected components).

        Raw labels are cached in :attr:`results` rather than added to the grid.
        """
        with _log_stage("_identify_regions"):
            sliding_bool = self._unstable_mask.reshape(self.grid.shape)
            labels, n_regions = self._calculate_regions(sliding_bool, connect_val=8)
            self._labels = labels.reshape(self.grid.number_of_nodes)

            sizes = np.bincount(self._labels)[1:]  # exclude background label 0
            if len(sizes) > 0:
                logger.info(
                    f"  Connected regions: {n_regions:,} | "
                    f"size min={sizes.min()} median={int(np.median(sizes))} "
                    f"max={sizes.max():,} (pixels)"
                )
            else:
                logger.info("  No connected regions found.")

    def _fill_region_holes(self):
        """Fill enclosed background cells inside each unstable region.

        Hole filling changes the candidate-region footprint, not the physical
        stability calculation. ``_unstable_mask`` and ``_labels`` therefore
        remain unchanged; the filled labels are stored separately and are the
        input to aspect and KDE splitting.

        Each raw connected component is processed independently with the same
        eight-cell neighbourhood used for region labeling. Only background
        cells are filled. Nodata, closed nodes, and labels belonging to another
        component remain unchanged, including when they lie inside a cavity.
        This reproduces the legacy net footprint without its temporary label
        overwrites.
        """
        with _log_stage("_fill_region_holes"):
            labels = self._labels.reshape(self.grid.shape)
            filled_labels = labels.copy()
            hole_fill_mask = np.zeros(labels.shape, dtype=bool)
            structure = _generate_binary_structure(2, 2)

            excluded = np.asarray(
                self.grid.status_at_node == self.grid.BC_NODE_IS_CLOSED,
                dtype=bool,
            ).reshape(self.grid.shape)
            if "nodata__mask" in self.grid.at_node:
                excluded |= np.asarray(
                    self.grid.at_node["nodata__mask"], dtype=bool
                ).reshape(self.grid.shape)

            affected_regions = 0
            for region_id, region_slice in enumerate(
                _nd.find_objects(labels), start=1
            ):
                if region_slice is None:
                    continue

                local_labels = labels[region_slice]
                region_mask = local_labels == region_id
                candidate_cavities = _binary_fill_holes(
                    region_mask, structure=structure
                ) & ~region_mask
                if not np.any(candidate_cavities):
                    continue

                accepted = (
                    candidate_cavities
                    & (local_labels == 0)
                    & ~excluded[region_slice]
                )

                if np.any(accepted):
                    filled_labels[region_slice][accepted] = region_id
                    hole_fill_mask[region_slice][accepted] = True
                    affected_regions += 1

            self._filled_labels = filled_labels.reshape(self.grid.number_of_nodes)
            self._hole_fill_mask = hole_fill_mask.reshape(
                self.grid.number_of_nodes
            )
            logger.info(
                "  Filled %s cells across %s regions",
                f"{int(np.sum(hole_fill_mask)):,}",
                f"{affected_regions:,}",
            )

    def _filter_by_aspect_and_split(self):
        """
        Split region labels by aspect zones and optionally by KDE-informed width.

        Intermediate labels are cached in :attr:`results`; only final selected
        labels are published as a Landlab grid field.
        """
        with _log_stage("_filter_by_aspect_and_split"):
            region_labels = (
                self._filled_labels
                if self._filled_labels is not None
                else self._labels
            )
            n_before = int(np.max(region_labels)) if region_labels is not None else 0
            logger.info(f"  Input regions: {n_before:,}")

            zones = self._create_zones(interval=self.aspect_interval)
            logger.debug(f"  Aspect interval: {self.aspect_interval}° → {len(zones)} zones")

            aspect_grid = self._aspect.reshape(self.grid.shape)
            aspect_subgroups, _, _ = self._split_groups_by_aspect(
                groups=region_labels.reshape(self.grid.shape),
                aspect_array=aspect_grid,
                zones=zones,
                handle_small=self.handle_small,
                verbose=self.verbose,
            )
            self._aspect_labels = aspect_subgroups.reshape(self.grid.number_of_nodes)

            n_after_aspect = int(np.max(self._aspect_labels))
            logger.info(
                f"  After aspect split: {n_after_aspect:,} subgroups "
                f"(+{n_after_aspect - n_before:,} from aspect splitting)"
            )

            if self.split_by_width_config is not None:
                cfg = self.split_by_width_config
                logger.info(
                    f"  KDE split | width_threshold={cfg.get('width_threshold', 1.5)} | "
                    f"max_iterations={cfg.get('max_iterations', 10)} | "
                    f"convergence={cfg.get('convergence_threshold', 0.75)}"
                )
                split_labels, _ = self._recursive_split_wide_regions(
                    labeled_2d=self._aspect_labels.reshape(self.grid.shape),
                    aspect_2d=self._aspect.reshape(self.grid.shape),
                    slopes_2d=self._slope_deg32.reshape(self.grid.shape),
                    kde_results=cfg.get("kde_data"),
                    transform_info=cfg.get("kde_transform"),
                    width_threshold=cfg.get("width_threshold", 1.5),
                    max_iterations=cfg.get("max_iterations", 10),
                    min_region_size=cfg.get("min_region_size", 10),
                    convergence_threshold=cfg.get("convergence_threshold", 0.75),
                    verbose=self.verbose,
                )
                self._split_labels = split_labels.reshape(self.grid.number_of_nodes)
                n_after_kde = int(np.max(self._split_labels))
                logger.info(
                    f"  After KDE split: {n_after_kde:,} subgroups "
                    f"(+{n_after_kde - n_after_aspect:,} from KDE splitting)"
                )
            else:
                logger.info("  KDE splitting skipped: no split_by_width_config provided.")

    def _compute_group_properties(self):
        """
        Compute geometric and topographic properties for final subgroups.

        Writes
        ------
        - Stores DataFrame in `self._group_properties_df`
        """
        with _log_stage("_compute_group_properties"):
            subgroup_array = (
                self._split_labels if self._split_labels is not None
                else self._aspect_labels
            )
            n_groups = int(np.max(subgroup_array))
            logger.info(f"  Computing properties for {n_groups:,} subgroups")

            slopes_deg = self._slope_deg32
            props_df, _working = self._calculate_region_properties(
                labeled_2d=subgroup_array.reshape(self.grid.shape),
                slopes_1d_deg=slopes_deg,
                aspect_2d=self._aspect.reshape(self.grid.shape),
                min_size=1,
                handle_small=self.handle_small,
            )
            self._group_properties_df = props_df[[
                "max_elevation", "median_elevation", "area",
                "slope_direction_length_new", "perpendicular_width_new",
                "local_relief", "median_slope", "mean_aspect",
            ]]

            if len(self._group_properties_df) > 0:
                areas = self._group_properties_df["area"]
                logger.info(
                    f"  Group areas (m²): min={areas.min():.0f} "
                    f"median={areas.median():.0f} max={areas.max():.0f}"
                )
                slopes = self._group_properties_df["median_slope"]
                logger.info(
                    f"  Median slopes (°): min={slopes.min():.1f} "
                    f"median={slopes.median():.1f} max={slopes.max():.1f}"
                )

    def _select_groups(self):
        """
        Select candidate landslides using configured strategy.

        Writes
        ------
        - `landslide__selected_labels`
        - Stores `self._selected_proportion` (float)
        """
        with _log_stage("_select_groups"):
            subgroup_array = (
                self._split_labels if self._split_labels is not None
                else self._aspect_labels
            )
            n_candidates = int(np.max(subgroup_array))
            logger.info(
                f"  Candidate groups: {n_candidates:,} | "
                f"method={self.selection_method} | "
                f"proportion_method={self.proportion_method}"
            )

            if self.selection_method == "all":
                self._selected_labels = subgroup_array.copy()
                self._selected_proportion = 1.0 if n_candidates > 0 else 0.0
                self._selection_weight = (subgroup_array > 0).astype(np.float32)
                self._selection_metadata = {
                    "weight_type": "deterministic_all",
                    "calibrated_probability": False,
                }
                logger.info(
                    "  Deterministic selection retained all %s candidate groups",
                    f"{n_candidates:,}",
                )

            elif self.selection_method == "probabilistic":
                probs, _meta = self._generate_landslide_probability(
                    labeled_2d=subgroup_array.reshape(self.grid.shape),
                    slope_deg_1d=self._slope_deg32,
                    critical_accel_1d=self._a_transient,
                    h_pga_1d=self._pga_h,
                    v_pga_1d=self._pga_v,
                    random_seed=self.random_seed,
                    normalize=True,
                )
                logger.debug(
                    f"  Probability array: min={float(probs.min()):.4f} "
                    f"mean={float(probs.mean()):.4f} max={float(probs.max()):.4f}"
                )
                selected_groups, meta_sel = self._probabilistic_group_selection(
                    labeled_2d=subgroup_array.reshape(self.grid.shape),
                    probability_2d=probs,
                    proportion_method=self.proportion_method,
                    custom_proportion=self.custom_proportion,
                    random_seed=self.random_seed,
                    reproducible=True,
                )
                self._selected_labels   = selected_groups.reshape(self.grid.number_of_nodes)
                self._selected_proportion = meta_sel.get("proportion_calculated", None)
                self._selection_weight = probs.reshape(self.grid.number_of_nodes)
                self._selection_metadata = {
                    "weight_type": "seismic_probability_heuristic",
                    "calibrated_probability": False,
                    "generation": _meta,
                    "selection": meta_sel,
                }
                logger.info(
                    f"  Selected {meta_sel.get('num_groups_selected', '?'):,} / "
                    f"{meta_sel.get('num_groups_total', '?'):,} groups | "
                    f"proportion={self._selected_proportion:.4f}"
                )

            elif self.selection_method == "newmark_logistic":
                probabilities, generation = (
                    self._generate_newmark_logistic_probability(
                        subgroup_array.reshape(self.grid.shape)
                    )
                )
                unique_labels = np.unique(subgroup_array)
                unique_labels = unique_labels[unique_labels > 0]
                group_probabilities = np.asarray(
                    _nd.mean(
                        probabilities,
                        labels=subgroup_array.reshape(self.grid.shape),
                        index=unique_labels,
                    ),
                    dtype=float,
                )
                rng = np.random.default_rng(self.random_seed)
                selected = unique_labels[
                    rng.random(unique_labels.size) < group_probabilities
                ]
                lookup = np.zeros(int(subgroup_array.max()) + 1, dtype=bool)
                lookup[selected] = True
                selected_groups = np.where(
                    lookup[subgroup_array], subgroup_array, 0
                )
                self._selected_labels = selected_groups.reshape(
                    self.grid.number_of_nodes
                )
                self._selected_proportion = (
                    float(selected.size / unique_labels.size)
                    if unique_labels.size
                    else 0.0
                )
                self._selection_weight = probabilities.reshape(
                    self.grid.number_of_nodes
                )
                self._selection_metadata = {
                    "weight_type": "newmark_logistic_occurrence_probability",
                    "calibrated_probability": False,
                    "generation": generation,
                    "selection": {
                        "method_used": "independent_bernoulli",
                        "num_groups_total": int(unique_labels.size),
                        "expected_groups_selected": float(
                            np.sum(group_probabilities)
                        ),
                        "num_groups_selected": int(selected.size),
                        "selected_labels": selected.tolist(),
                    },
                }
                logger.info(
                    "  Newmark-logistic selection retained %s / %s groups "
                    "(expected %.1f)",
                    f"{selected.size:,}",
                    f"{unique_labels.size:,}",
                    float(np.sum(group_probabilities)),
                )

            elif self.selection_method == "hydrologic":
                weights, weight_meta = self._generate_hydrologic_selection_weight(
                    labeled_2d=subgroup_array.reshape(self.grid.shape),
                    critical_wetness_1d=self._critical_wetness,
                )
                selected_groups, meta_sel = self._probabilistic_group_selection(
                    labeled_2d=subgroup_array.reshape(self.grid.shape),
                    probability_2d=weights,
                    proportion_method=self.proportion_method,
                    custom_proportion=self.custom_proportion,
                    random_seed=self.random_seed,
                    reproducible=True,
                )
                self._selected_labels = selected_groups.reshape(
                    self.grid.number_of_nodes
                )
                self._selected_proportion = meta_sel.get(
                    "proportion_calculated", None
                )
                self._selection_weight = weights.reshape(self.grid.number_of_nodes)
                self._selection_metadata = {
                    "weight_type": "inverted_critical_relative_wetness",
                    "calibrated_probability": False,
                    "generation": weight_meta,
                    "selection": meta_sel,
                }
                logger.info(
                    "  Hydrologic selection retained %s / %s groups | "
                    "proportion=%.4f",
                    f"{meta_sel.get('num_groups_selected', 0):,}",
                    f"{meta_sel.get('num_groups_total', 0):,}",
                    self._selected_proportion,
                )

            elif self.selection_method == "pga_weighted":
                probs, proportion, _meta = self._generate_landslide_proportion_from_pga(
                    labeled_2d=subgroup_array.reshape(self.grid.shape),
                    weight_2d=self._a_transient.reshape(self.grid.shape),
                    h_pga_1d=self._pga_h,
                    v_pga_1d=self._pga_v,
                    random_seed=self.random_seed,
                )
                groups, _labels = self._select_groups_by_proportion_weighted(
                    labeled_2d=subgroup_array.reshape(self.grid.shape),
                    probability_2d=probs,
                    proportion=proportion,
                )
                self._selected_labels   = groups.reshape(self.grid.number_of_nodes)
                self._selected_proportion = proportion
                self._selection_weight = probs.reshape(self.grid.number_of_nodes)
                self._selection_metadata = {
                    "weight_type": "pga_weighted_heuristic",
                    "calibrated_probability": False,
                    "generation": _meta,
                    "selected_labels": _labels,
                }
                logger.info(
                    f"  Selected proportion={proportion:.4f} | "
                    f"n_selected_nodes="
                    f"{int(np.sum(self._selected_labels > 0)):,}"
                )

            else:
                raise ValueError(f"Unknown selection_method: {self.selection_method}")

            self.grid.at_node["landslide__selected_labels"] = self._selected_labels
            n_selected_nodes = int(np.sum(self._selected_labels > 0))
            n_selected_groups = int(np.unique(
                self._selected_labels[self._selected_labels > 0]
            ).size) if n_selected_nodes > 0 else 0
            logger.info(
                f"  Final: {n_selected_groups:,} selected groups covering "
                f"{n_selected_nodes:,} nodes"
            )

            try:
                if self._group_properties_df is not None:
                    sel = np.unique(self._selected_labels[self._selected_labels > 0])
                    self._group_properties_df["selected"] = (
                        self._group_properties_df.index.isin(sel)
                    )
            except Exception:
                pass

    def _compute_displacement(self, time_shaking: float):
        """
        Compute Newmark displacement for selected labels.

        Parameters
        ----------
        time_shaking : float
            Shaking duration (s) used to integrate displacement.

        The displacement array and nodes exceeding ``displacement_threshold``
        are available through :attr:`results`.
        """
        with _log_stage("_compute_displacement"):
            logger.info(f"  time_shaking={time_shaking}s | threshold={self.displacement_threshold}m")
            a_diff = self._a_diff.copy()
            a_diff[a_diff < 0] = 0.0
            time_map = (
                np.ones_like(self._selected_labels).reshape(self.grid.shape) * time_shaking
            )
            newmark = self._calculate_newmark_displacement(
                a_difference_1d=a_diff,
                selected_labels_2d=self._selected_labels.reshape(self.grid.shape),
                time_shaking_2d=time_map,
            )
            self._newmark = newmark

            mask = np.zeros(self.grid.number_of_nodes, dtype=bool)
            mask[newmark > self.displacement_threshold] = True
            self._high_disp_nodes = np.where(mask)[0]

            disp_valid = newmark[np.isfinite(newmark) & (newmark > 0)]
            if len(disp_valid) > 0:
                logger.info(
                    f"  Displacement (m): min={disp_valid.min():.4f} "
                    f"median={np.median(disp_valid):.4f} max={disp_valid.max():.4f}"
                )
            logger.info(
                f"  Nodes above threshold: {len(self._high_disp_nodes):,}"
            )

    # ---------------------------------------------------------------------
    # STABILITY (inlined from stability.py)
    # ---------------------------------------------------------------------

    def _factor_of_safety(
        self,
        grid,
        cohesion_eff: float | np.ndarray,
        angle_int_frict_rad: float,
        submerged_soil_proportion: float | np.ndarray = 0.5,
        soil_unit_weight: float = 15e3,
        water_unit_weight: float = 9.8e3,
    ) -> np.ndarray:
        """Compute the existing static factor of safety at nodes.

        ``submerged_soil_proportion`` may be a scalar or a node array. This
        generalisation does not alter the stability equation; it only permits
        an external hydrology component to provide spatially and temporally
        varying relative wetness.
        """
        # MEMOPT: avoid full copy
        soil_depth = np.asarray(grid["node"]["soil__depth"], dtype=np.float32)

        # MEMOPT: reuse cached slope in radians (float64 for numerical safety)
        slope = self._slope_rad64  # view

        # Guard small values without creating large temporaries
        soil_depth = soil_depth.copy()  # writing below; keep as float32
        np.maximum(soil_depth, 1e-3, out=soil_depth)  # in-place min clamp
        slope_safe = np.where(slope == 0.0, np.nan, slope)  # small temp; unavoidable

        relative_wetness = np.asarray(submerged_soil_proportion, dtype=float)
        if relative_wetness.ndim > 0 and relative_wetness.shape != soil_depth.shape:
            raise ValueError(
                "submerged_soil_proportion must be scalar or have one value per node"
            )

        psi = relative_wetness * water_unit_weight * soil_depth
        # Upcasts where needed; results are float64 where slope participates
        fos = (cohesion_eff - psi * np.tan(angle_int_frict_rad)) / (
            soil_unit_weight * soil_depth * np.sin(slope_safe)
        ) + np.tan(angle_int_frict_rad) / np.tan(slope_safe)

        return fos

    def _critical_relative_wetness(
        self,
        grid,
        cohesion_eff: float | np.ndarray,
        angle_int_frict_rad: float,
        soil_unit_weight: float = 15e3,
        water_unit_weight: float = 9.8e3,
    ) -> np.ndarray:
        r"""Return the relative wetness at which static factor of safety is one.

        This diagnostic is derived by solving the unchanged
        :meth:`_factor_of_safety` equation for relative wetness ``m`` at
        ``FoS = 1``:

        .. math::

            m_c = \frac{C + \gamma_s h \sin\beta
                  (\tan\phi / \tan\beta - 1)}
                 {\gamma_w h \tan\phi}

        where ``C`` is effective cohesion, ``h`` soil depth, ``beta`` slope,
        ``phi`` internal friction angle, and ``gamma_s`` and ``gamma_w`` are
        soil and water unit weights. It is analogous to critical acceleration:

        * ``m_c <= 0`` indicates failure even in the dry limit;
        * ``0 < m_c <= 1`` indicates a hydrologically reachable threshold;
        * ``m_c > 1`` indicates saturation alone cannot reach failure under
          the current parameters.

        Values are intentionally not clipped because values outside [0, 1]
        carry physical diagnostic meaning. Boundary values are set to NaN.
        """
        soil_depth = np.asarray(grid["node"]["soil__depth"], dtype=np.float64).copy()
        np.maximum(soil_depth, 1e-3, out=soil_depth)
        slope = self._slope_rad64
        tan_phi = np.tan(angle_int_frict_rad)

        with np.errstate(divide="ignore", invalid="ignore"):
            critical_wetness = (
                cohesion_eff
                + soil_unit_weight
                * soil_depth
                * np.sin(slope)
                * (tan_phi / np.tan(slope) - 1.0)
            ) / (water_unit_weight * soil_depth * tan_phi)

        critical_wetness = np.asarray(critical_wetness, dtype=np.float64)
        critical_wetness[grid.boundary_nodes] = np.nan
        return critical_wetness

    def _critical_transient_acceleration(
        self,
        grid,
        cohesion_eff: float | np.ndarray,
        angle_int_frict: float,
        submerged_soil_proportion: float | np.ndarray,
        a_h: np.ndarray | float = 0.0,
        a_v: np.ndarray | float = 0.0,
        soil_unit_weight: float = 15e3,
        water_unit_weight: float = 9.8e3,
        g: float = 9.81,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute critical transient acceleration (a_c), driving acceleration (a_s),
        and their difference (a_s - a_c).

        Parameters
        ----------
        grid : landlab.ModelGrid
        cohesion_eff : float or array-like
        angle_int_frict : float
        submerged_soil_proportion : float or array-like
            Relative wetness as a scalar or one value per node.
        a_h, a_v : float or array-like
            Horizontal/vertical PGA converted to m/s^2 by multiplying `g` externally.
        soil_unit_weight, water_unit_weight : float
        g : float

        Returns
        -------
        tuple of np.ndarray
            (a_c_transient, a_s_driving, a_difference) in node order.
        """
        soil_depth = np.asarray(grid["node"]["soil__depth"], dtype=np.float64).copy()
        soil_depth[soil_depth == 0] += 0.001  # Avoids division by zero

        slope = self._slope_rad64
        relative_wetness = np.asarray(submerged_soil_proportion, dtype=float)
        if relative_wetness.ndim > 0 and relative_wetness.shape != soil_depth.shape:
            raise ValueError(
                "submerged_soil_proportion must be scalar or have one value per node"
            )
        # Preserve the historical negative-scalar suction sentinel for direct
        # private-method callers while supporting node-wise arrays. The public
        # wetness contract accepts only [0, 1].
        psi = np.where(
            relative_wetness >= 0.0,
            relative_wetness * water_unit_weight * soil_depth,
            -15e3,
        )

        # critical transient acceleration (a_c_transient) in 3D
        a_c_transient = (
            np.tan(angle_int_frict)
            * (g * np.cos(slope) - a_v * np.cos(slope) - a_h * np.sin(slope))
            + ((g * cohesion_eff) - (psi * g * np.tan(angle_int_frict)))
            / (soil_unit_weight * soil_depth)
            - g * np.sin(slope)
        )
        # Driving acceleration downslope
        a_s_t = a_h * np.cos(slope) - a_v * np.sin(slope)

        a_c_transient[grid.boundary_nodes] = 0

        a_difference = a_s_t - a_c_transient

        return a_c_transient, a_s_t, a_difference

    # ---------------------------------------------------------------------
    # REGIONS (inlined from regions.py)
    # ---------------------------------------------------------------------
    def _calculate_regions(
        self,
        binary_grid: np.ndarray,
        proximity_weight_on: bool = False,
        density_weight_on: bool = False,
        proximity_weight_val: float = 0.0,
        density_weight_val: float = 0.0,
        threshold_val: float = 0.0,
        connect_val: int = 4,
    ) -> Tuple[np.ndarray, int]:
        """
        Label connected components in a binary grid with optional weighting.

        Parameters
        ----------
        binary_grid : np.ndarray
            2-D boolean mask of unstable nodes.
        proximity_weight_on, density_weight_on : bool
            Enable proximity or Gaussian-density weighting.
        proximity_weight_val, density_weight_val : float
            Weights must sum to 1 when both are enabled.
        threshold_val : float
            Threshold applied to combined weights.
        connect_val : int
            4 or 8 connectivity.

        Returns
        -------
        labeled_array : np.ndarray
            2-D integer labels per connected component.
        num_features : int
            Number of distinct labeled regions.
        """
        if proximity_weight_on:
            proximity_weights = self._regions__proximity_weighting(binary_grid)
            proximity_weights /= np.max(proximity_weights)
        if density_weight_on:
            density_weights = self._regions__gaussian_density_weighting(binary_grid)
            density_weights /= np.max(density_weights)
        if proximity_weight_on and density_weight_on:
            if (proximity_weight_val + density_weight_val) != 1:
                raise ValueError("The weights need to add up to 1")
            combined_weights = (
                proximity_weight_val * proximity_weights
                + density_weight_val * density_weights
            )
            weighted_binary_grid = combined_weights > threshold_val
        elif proximity_weight_on and not density_weight_on:
            weighted_binary_grid = proximity_weights > threshold_val
        elif density_weight_on and not proximity_weight_on:
            weighted_binary_grid = density_weights > threshold_val
        else:
            weighted_binary_grid = binary_grid > 0
        if connect_val == 4:
            struct_arr = _generate_binary_structure(2, 1)
        elif connect_val == 8:
            struct_arr = _generate_binary_structure(2, 2)
        else:
            raise ValueError("Only 4- or 8-connectivity possible")
        labeled_array, num_features = _label(weighted_binary_grid, structure=struct_arr)
        return labeled_array, num_features

    def _regions__proximity_weighting(self, binary_grid: np.ndarray) -> np.ndarray:
        """
        Compute proximity weights (higher near center) for a 2-D grid.

        Parameters
        ----------
        binary_grid : np.ndarray
            Input boolean grid.

        Returns
        -------
        np.ndarray
            Float weights in [0,1].
        """
        center = np.array(binary_grid.shape) / 2
        indices = np.indices(binary_grid.shape)
        distances = np.sqrt(
            (indices[0] - center[0]) ** 2 + (indices[1] - center[1]) ** 2
        )
        max_distance = np.max(distances)
        return 1 - (distances / max_distance)

    def _regions__gaussian_density_weighting(
        self, binary_grid: np.ndarray
    ) -> np.ndarray:
        """
        Apply Gaussian smoothing to produce density weights.

        Parameters
        ----------
        binary_grid : np.ndarray
            Input boolean grid.

        Returns
        -------
        np.ndarray
            Smoothed float weights.
        """
        return _gaussian_filter(binary_grid.astype(float), sigma=1)

    def _create_zones(self, interval: int = 20) -> Dict[str, Tuple[float, float]]:
        """
        Create aspect zones partitioning [0, 360) in `interval` degrees.

        Parameters
        ----------
        interval : int
            Zone width in degrees.

        Returns
        -------
        dict
            Mapping zone-name -> (min_angle, max_angle).
        """
        zones = {}
        start = 0
        while start < 360:
            end = (start + interval) % 360
            zone_name = f"{start:03d}-{end:03d}"
            zones[zone_name] = (start, end)
            start += interval
        return zones

    def _zone_aspects(
        self, aspect_array: np.ndarray, zones: dict | None = None
    ) -> np.ndarray:
        """
        Map aspect values (deg) to integer zone labels.

        Parameters
        ----------
        aspect_array : np.ndarray
            2-D aspect values in degrees (0–360).
        zones : dict, optional
            Zone map from `_create_zones`. If None, 20° zones are used.

        Returns
        -------
        np.ndarray
            2-D integer zone indices, -1 where undefined.
        """
        if zones is None:
            zones = self._create_zones(20)
        aspect_array = np.array(aspect_array, dtype=float) % 360
        zone_array = np.full(aspect_array.shape, -1, dtype=int)
        for zone_idx, (_, (min_aspect, max_aspect)) in enumerate(zones.items()):
            if min_aspect > max_aspect:
                mask = (aspect_array >= min_aspect) | (aspect_array <= max_aspect)
            else:
                mask = (aspect_array >= min_aspect) & (aspect_array < max_aspect)
            zone_array[mask] = zone_idx
        return zone_array

    def _progress_iter(self, iterable, verbose: bool = False, desc: str | None = None):
        """
        Iterate with an optional tqdm progress bar when `verbose=True`.

        Parameters
        ----------
        iterable : iterable
        verbose : bool
            If True and `tqdm` is available, show a progress bar.
        desc : str, optional
            Description for tqdm.
        """
        if not verbose or _tqdm is None:
            for item in iterable:
                yield item
            return
        yield from _tqdm(iterable, desc=desc)

    def _split_groups_by_aspect(
        self,
        groups: np.ndarray,
        aspect_array: np.ndarray,
        zones: dict | None = None,
        min_size: int = 2,
        handle_small: str = "merge",
        verbose: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, dict]:
        """
        Split connected components by aspect zones; optionally merge/remove small parts.

        Parameters
        ----------
        groups : np.ndarray
            2-D integer labels of unstable regions.
        aspect_array : np.ndarray
            2-D aspect values in degrees.
        zones : dict, optional
            Zone definition from `_create_zones`.
        min_size : int
            Minimum pixels for a component to be kept.
        handle_small : {"merge", "remove", "keep"}
            Strategy for small components.
        verbose : bool
            If True, show progress.

        Returns
        -------
        tuple
            (new_groups, zone_labels, group_info)
        """
        if zones is None:
            zones = self._create_zones(20)
        zone_labels = self._zone_aspects(aspect_array, zones)
        new_groups = np.zeros_like(groups)
        group_info = {}
        next_label = 1
        zone_names = list(zones.keys())
        small_regions = []
        # Use regionprops to get bounding boxes — avoids full-grid scans per group
        region_props_list = _regionprops(groups)
        for region in self._progress_iter(
            region_props_list, verbose=verbose, desc="Splitting by aspect"):
            group_id = region.label
            r0, c0, r1, c1 = region.bbox
            # Pad by 1 so dilation later stays in bounds
            r0p = max(0, r0 - 1); r1p = min(groups.shape[0], r1 + 1)
            c0p = max(0, c0 - 1); c1p = min(groups.shape[1], c1 + 1)

            sub_groups = groups[r0p:r1p, c0p:c1p]
            sub_zones  = zone_labels[r0p:r1p, c0p:c1p]
            group_submask = sub_groups == group_id

            for zone_id in np.unique(sub_zones[group_submask]):
                combined_mask = group_submask & (sub_zones == zone_id)
                sub_labels, num_features = _label(combined_mask)
                for label_name in range(1, num_features + 1):
                    component_mask = sub_labels == label_name
                    component_size = int(np.sum(component_mask))
                    local_rows, local_cols = np.where(component_mask)
                    abs_rows = local_rows + r0p
                    abs_cols = local_cols + c0p
                    if component_size < min_size:
                        small_regions.append({
                            "rows": abs_rows,
                            "cols": abs_cols,
                            "group_id": group_id,
                            "zone_id": zone_id,
                            "size": component_size,
                            "centroid": (float(np.mean(abs_rows)), float(np.mean(abs_cols))),
                        })
                    else:
                        new_groups[abs_rows, abs_cols] = next_label
                        group_info[next_label] = (group_id, zone_names[zone_id])
                        next_label += 1

        if small_regions and handle_small == "merge":
            small_regions.sort(key=lambda x: x["size"])
            for region in small_regions:
                rmin = int(region["rows"].min())
                rmax = int(region["rows"].max()) + 1
                cmin = int(region["cols"].min())
                cmax = int(region["cols"].max()) + 1
                # Bbox padded by 1 for dilation
                r0 = max(0, rmin - 1); r1 = min(new_groups.shape[0], rmax + 1)
                c0 = max(0, cmin - 1); c1 = min(new_groups.shape[1], cmax + 1)

                local = np.zeros((r1 - r0, c1 - c0), dtype=bool)
                local[region["rows"] - r0, region["cols"] - c0] = True
                dilated_local = _binary_dilation(local)
                neighbor_local = dilated_local & ~local

                sub_new_groups = new_groups[r0:r1, c0:c1]
                neighbor_labels = np.unique(sub_new_groups[neighbor_local])
                neighbor_labels = neighbor_labels[neighbor_labels > 0]
                if len(neighbor_labels) > 0:
                    neighbor_counts = [
                        (nl, np.sum(sub_new_groups[neighbor_local] == nl))
                        for nl in neighbor_labels
                    ]
                    best_neighbor = max(neighbor_counts, key=lambda x: x[1])[0]
                    new_groups[region["rows"], region["cols"]] = best_neighbor
                else:
                    new_groups[region["rows"], region["cols"]] = next_label
                    group_info[next_label] = (
                        region["group_id"],
                        zone_names[region["zone_id"]],
                    )
                    next_label += 1
        elif small_regions and handle_small == "remove":
            pass
        return new_groups, zone_labels, group_info

    def _calculate_region_properties(
        self,
        labeled_2d: np.ndarray,
        slopes_1d_deg: np.ndarray,
        aspect_2d: np.ndarray,
        min_size: int = 1,
        handle_small: str = "keep",
        verbose: bool = False,
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Compute geometric/topographic properties for final labeled subgroups.
        Memory-optimized: avoids full-grid masks inside loops; computes
        perimeter in a small bbox; reuses regionprops mapping.
        """
        # Assert shape compatibility
        if labeled_2d.shape != (
            self.grid.number_of_node_rows,
            self.grid.number_of_node_columns,
        ):
            raise ValueError("Labeled array must match grid dimensions")

        # Optionally handle small regions first (kept as-is)
        if handle_small in ["merge", "remove"] and min_size > 1:
            working = self._regions__handle_small_regions(
                labeled_2d.copy(),
                min_size,
                method=handle_small,
                grid=self.grid,
                verbose=verbose,
            )
        else:
            working = labeled_2d

        unique_labels = np.unique(working)
        unique_labels = unique_labels[unique_labels != 0]
        if len(unique_labels) == 0:
            return pd.DataFrame(
                columns=[
                    "area",
                    "max_elevation",
                    "median_elevation",
                    "local_relief",
                    "median_slope",
                    "mean_aspect",
                    "perimeter",
                    "compactness",
                    "bbox_width",
                    "bbox_height",
                    "bbox_area",
                    "fill_ratio",
                    "major_axis_length",
                    "minor_axis_length",
                    "orientation",
                    "eccentricity",
                    "slope_direction_length",
                    "perpendicular_width",
                    "hybrid_length",
                    "hybrid_width",
                    "slope_direction_length_new",
                    "perpendicular_width_new",
                    "direction_method",
                ]
            ), working

        # Views (no copies)
        elevation_grid = self.grid.at_node["topographic__elevation"].reshape(
            self.grid.shape
        )
        slopes_grid = np.asarray(slopes_1d_deg, dtype=np.float32).reshape(
            self.grid.shape
        )
        aspect_grid = np.asarray(aspect_2d, dtype=float)

        # One regionprops call; build fast lookup
        regions = _regionprops(working)
        region_map = {
            r.label: r for r in regions
        }  # MEMOPT: reuse, no 'next(...)' per label

        # Preallocate outputs
        props = {
            "label": unique_labels,
            "area": np.zeros_like(unique_labels, dtype=float),
            "max_elevation": np.zeros_like(unique_labels, dtype=float),
            "median_elevation": np.zeros_like(unique_labels, dtype=float),
            "local_relief": np.zeros_like(unique_labels, dtype=float),
            "median_slope": np.zeros_like(unique_labels, dtype=float),
            "mean_aspect": np.zeros_like(unique_labels, dtype=float),
            "perimeter": np.zeros_like(unique_labels, dtype=float),
            "compactness": np.zeros_like(unique_labels, dtype=float),
            "bbox_width": np.zeros_like(unique_labels, dtype=float),
            "bbox_height": np.zeros_like(unique_labels, dtype=float),
            "bbox_area": np.zeros_like(unique_labels, dtype=float),
            "fill_ratio": np.zeros_like(unique_labels, dtype=float),
            "major_axis_length": np.zeros_like(unique_labels, dtype=float),
            "minor_axis_length": np.zeros_like(unique_labels, dtype=float),
            "orientation": np.zeros_like(unique_labels, dtype=float),
            "eccentricity": np.zeros_like(unique_labels, dtype=float),
            "slope_direction_length": np.zeros_like(unique_labels, dtype=float),
            "perpendicular_width": np.zeros_like(unique_labels, dtype=float),
            "hybrid_length": np.zeros_like(unique_labels, dtype=float),
            "hybrid_width": np.zeros_like(unique_labels, dtype=float),
            "slope_direction_length_new": np.zeros_like(unique_labels, dtype=float),
            "perpendicular_width_new": np.zeros_like(unique_labels, dtype=float),
        }

        # ---- Per-label computations with bbox-restricted masks (memory-friendly) ----
        for i, lab in enumerate(unique_labels):
            r = region_map.get(int(lab), None)
            if r is None:
                continue

            # Region coordinates (row, col) within full grid
            coords = r.coords
            rows = coords[:, 0]
            cols = coords[:, 1]

            # Area (m^2)
            area_pix = float(len(rows))
            props["area"][i] = area_pix * self.grid.dx * self.grid.dy

            # Elevation, slope, aspect values only over region (no full-grid mask)
            elev_vals = elevation_grid[rows, cols]
            slope_vals = slopes_grid[rows, cols]
            aspect_vals = aspect_grid[rows, cols]

            # Stats matching your original semantics
            props["max_elevation"][i] = float(np.max(elev_vals))
            props["median_elevation"][i] = float(np.median(elev_vals))
            min_elev = float(np.min(elev_vals))
            props["local_relief"][i] = props["max_elevation"][i] - min_elev
            props["median_slope"][i] = float(np.median(slope_vals))
            props["mean_aspect"][i] = float(np.nanmean(aspect_vals))

            # Bounding box (meters)
            min_row, min_col, max_row, max_col = (
                r.bbox
            )  # note: max indices are exclusive
            props["bbox_height"][i] = (max_row - min_row) * self.grid.dy
            props["bbox_width"][i] = (max_col - min_col) * self.grid.dx
            props["bbox_area"][i] = props["bbox_height"][i] * props["bbox_width"][i]

            # Region geometry from the component's lightweight region helper.
            # Scale axes by dx to approximate physical lengths
            # (keeps behavior consistent with earlier approach using pixel geometry)
            props["major_axis_length"][i] = (
                r.axis_major_length * self.grid.dx
            )
            props["minor_axis_length"][i] = (
                r.axis_minor_length * self.grid.dx
            )
            if props["minor_axis_length"][i] == 0:
                props["minor_axis_length"][i] += 1.0  # epsilon to avoid /0 later
            props["orientation"][i] = getattr(r, "orientation", 0.0) * (180.0 / np.pi)
            props["eccentricity"][i] = getattr(r, "eccentricity", 0.0)

            # Perimeter via bbox-restricted binary dilation: identical formula, tiny array
            props["perimeter"][i] = self._perimeter_from_bbox(coords, self.grid)

            # Compactness
            if props["perimeter"][i] > 0:
                props["compactness"][i] = (
                    4.0 * np.pi * props["area"][i] / (props["perimeter"][i] ** 2)
                )

            # Length/width along/as perp to mean aspect (as in your original logic)
            # Compute on coordinates only (no full masks)
            mean_aspect_rad = props["mean_aspect"][i] * (np.pi / 180.0)
            slope_dir = np.array(
                [np.cos(mean_aspect_rad), np.sin(mean_aspect_rad)], dtype=float
            )
            nrm = np.linalg.norm(slope_dir)
            if nrm > 0:
                slope_dir /= nrm
            perp_dir = np.array([-slope_dir[1], slope_dir[0]], dtype=float)

            # Construct metric coordinates (meters) centered
            x = cols * self.grid.dx
            y = rows * self.grid.dy
            XY = np.column_stack((x, y))
            centroid = np.mean(XY, axis=0)
            centered = XY - centroid
            slope_proj = centered @ slope_dir
            perp_proj = centered @ perp_dir
            if slope_proj.size > 0:
                props["slope_direction_length"][i] = float(
                    np.max(slope_proj) - np.min(slope_proj)
                )
                props["perpendicular_width"][i] = float(
                    np.max(perp_proj) - np.min(perp_proj)
                )
            else:
                props["slope_direction_length"][i] = 0.0
                props["perpendicular_width"][i] = 0.0

            # Hybrid metrics as medians (unchanged)
            props["hybrid_length"][i] = float(
                np.median(
                    [
                        props["slope_direction_length"][i],
                        props["major_axis_length"][i],
                        max(props["bbox_height"][i], props["bbox_width"][i]),
                    ]
                )
            )
            props["hybrid_width"][i] = float(
                np.median(
                    [
                        props["perpendicular_width"][i],
                        props["minor_axis_length"][i],
                        min(props["bbox_height"][i], props["bbox_width"][i]),
                    ]
                )
            )

            # "new" length/width with elevation/aspect logic (kept from your original)
            elevation_relief = props["local_relief"][i]
            relief_threshold = 2.0
            direction_method = None
            gradient_direction = None

            if elevation_relief > relief_threshold:
                tol = 0.1 * elevation_relief
                high_idx = elev_vals >= (props["max_elevation"][i] - tol)
                low_idx = elev_vals <= (min_elev + tol)
                high_c = XY[high_idx]
                low_c = XY[low_idx]
                if len(high_c) > 0 and len(low_c) > 0:
                    grad_vec = np.mean(low_c, axis=0) - np.mean(high_c, axis=0)
                    L = np.linalg.norm(grad_vec)
                    if L > 0:
                        gradient_direction = grad_vec / L
                        direction_method = "elevation_gradient"

            if gradient_direction is None:
                rg_aspects = aspect_vals
                rg_slopes = slope_vals
                slope_threshold = max(np.percentile(rg_slopes, 25), 1.0)
                valid = rg_slopes > slope_threshold
                if np.sum(valid) > 0:
                    va = rg_aspects[valid] * np.pi / 180.0
                    vs = rg_slopes[valid]
                    cos_a = np.cos(va) * vs
                    sin_a = np.sin(va) * vs
                    mean_cos = np.sum(cos_a) / np.sum(vs)
                    mean_sin = np.sum(sin_a) / np.sum(vs)
                    mean_a = np.arctan2(mean_sin, mean_cos)
                    gradient_direction = np.array([np.cos(mean_a), np.sin(mean_a)])
                    direction_method = "aspect_weighted"
                else:
                    va = rg_aspects[~np.isnan(rg_aspects)] * np.pi / 180.0
                    if len(va) > 0:
                        mean_a = np.arctan2(np.mean(np.sin(va)), np.mean(np.cos(va)))
                        gradient_direction = np.array([np.cos(mean_a), np.sin(mean_a)])
                        direction_method = "aspect_simple"

            if gradient_direction is None:
                # Fallback to region orientation when all else fails
                orientation = getattr(r, "orientation", 0.0)
                gradient_direction = np.array(
                    [np.cos(orientation), np.sin(orientation)]
                )
                direction_method = "region_orientation"

            perp_dir2 = np.array([-gradient_direction[1], gradient_direction[0]])
            centered = XY - np.mean(XY, axis=0)
            grad_proj = centered @ gradient_direction
            perp_proj2 = centered @ perp_dir2
            props["slope_direction_length_new"][i] = float(
                np.max(grad_proj) - np.min(grad_proj)
            )
            props["perpendicular_width_new"][i] = float(
                np.max(perp_proj2) - np.min(perp_proj2)
            )

            # stash chosen method (string)
            if "direction_method" not in props:
                props["direction_method"] = [""] * len(unique_labels)
            props["direction_method"][i] = direction_method or ""

        props_df = pd.DataFrame(props)
        props_df.set_index("label", inplace=True)
        return props_df, working

    def _regions__handle_small_regions(
        self,
        labeled_array: np.ndarray,
        min_size: int,
        method: str = "merge",
        grid=None,
        verbose: bool = False,
    ) -> np.ndarray:
        """
        Handle labeled regions smaller than a minimum size by merging or removing.

        Parameters
        ----------
        labeled_array : np.ndarray
        min_size : int
        method : {"merge", "remove"}
        grid : landlab.ModelGrid, optional
        verbose : bool

        Returns
        -------
        np.ndarray
            Modified labeled array.
        """
        if method not in ["merge", "remove"]:
            return labeled_array
        if verbose:
            print("Processing small regions...")
        modified = labeled_array.copy()
        props = _regionprops(labeled_array)
        smalls = [
            {
                "label": r.label,
                "mask": labeled_array == r.label,
                "centroid": r.centroid,
                "size": r.area,
            }
            for r in props
            if r.area < min_size
        ]
        if not smalls:
            return labeled_array
        if method == "remove":
            for region in smalls:
                modified[region["mask"]] = 0
            return modified
        smalls.sort(key=lambda x: x["size"])
        for region in smalls:
            mask = region["mask"]
            dilated = _binary_dilation(mask)
            neighbor_mask = dilated & ~mask
            neighbor_labels = np.unique(modified[neighbor_mask])
            neighbor_labels = neighbor_labels[
                (neighbor_labels > 0) & (neighbor_labels != region["label"])
            ]
            if len(neighbor_labels) > 0:
                neighbor_counts = [
                    (nl, np.sum(modified[neighbor_mask] == nl))
                    for nl in neighbor_labels
                ]
                best_neighbor = max(neighbor_counts, key=lambda x: x[1])[0]
                modified[mask] = best_neighbor
        return modified

    def _perimeter_from_bbox(self, coords: np.ndarray, grid) -> float:
        """
        Compute region perimeter by binary dilating a small bbox-local mask
        (equivalent to the original full-grid method but far smaller arrays).
        """
        if coords.size == 0:
            return 0.0
        rmin = int(coords[:, 0].min())
        rmax = int(coords[:, 0].max()) + 1
        cmin = int(coords[:, 1].min())
        cmax = int(coords[:, 1].max()) + 1

        H = rmax - rmin
        W = cmax - cmin
        local = np.zeros((H, W), dtype=bool)
        rr = coords[:, 0] - rmin
        cc = coords[:, 1] - cmin
        local[rr, cc] = True

        dil = _binary_dilation(local)
        boundary = np.logical_and(dil, ~local)

        # Keep your original pixel-to-length scaling
        return float(boundary.sum()) * (grid.dx + grid.dy) / 2.0

    # ---------------------------------------------------------------------
    # SELECTION (inlined from selection.py)
    # ---------------------------------------------------------------------
    def _generate_newmark_logistic_probability(
        self, labeled_2d: np.ndarray
    ) -> Tuple[np.ndarray, dict]:
        """Return candidate occurrence probabilities from empirical displacement.

        Candidate-node displacement is estimated with the Jibson (2007)
        critical-acceleration-ratio regression, in centimetres, then averaged
        by candidate. Probabilities use a capped logistic curve in
        log-displacement space. The defaults approximate the Jibson et al.
        occurrence curve and are an external prior, not a Nepal calibration.
        """
        labels = np.asarray(labeled_2d)
        if labels.shape != self.grid.shape:
            raise ValueError("labeled_2d must match the grid shape")
        unique_labels = np.unique(labels)
        unique_labels = unique_labels[unique_labels > 0]
        probabilities = np.zeros(self.grid.shape, dtype=np.float32)
        if unique_labels.size == 0:
            return probabilities, {
                "performed": False,
                "reason": "No candidate groups",
                "calibrated_probability": False,
            }

        critical_acceleration = np.maximum(
            np.asarray(self._a_transient, dtype=float), 0.0
        ).reshape(self.grid.shape)
        horizontal_pga = np.maximum(
            np.asarray(self._pga_h, dtype=float) * self.g, 0.0
        ).reshape(self.grid.shape)
        ratio = np.ones(self.grid.shape, dtype=float)
        np.divide(
            critical_acceleration,
            horizontal_pga,
            out=ratio,
            where=horizontal_pga > 0.0,
        )
        valid = (horizontal_pga > 0.0) & (ratio > 0.0) & (ratio < 1.0)
        empirical_displacement_cm = np.zeros(self.grid.shape, dtype=float)
        empirical_displacement_cm[valid] = (
            10.0**0.215
            * (1.0 - ratio[valid]) ** 2.341
            * ratio[valid] ** -1.438
        )
        empirical_displacement_m = empirical_displacement_cm / 100.0
        group_displacement = np.asarray(
            _nd.mean(
                empirical_displacement_m,
                labels=labels,
                index=unique_labels,
            ),
            dtype=float,
        )
        group_probability = np.zeros(unique_labels.size, dtype=float)
        positive = group_displacement > 0.0
        log_ratio = np.log(
            group_displacement[positive]
            / self.newmark_logistic_reference_displacement
        )
        group_probability[positive] = self.newmark_logistic_max_probability * (
            _expit(
                self.newmark_logistic_intercept
                + self.newmark_logistic_slope * log_ratio
            )
        )
        lookup = np.zeros(int(labels.max()) + 1, dtype=np.float32)
        lookup[unique_labels] = group_probability.astype(np.float32)
        probabilities[:] = lookup[labels]
        return probabilities, {
            "performed": True,
            "calibrated_probability": False,
            "displacement_model": "jibson_2007_critical_acceleration_ratio",
            "displacement_aggregation": "candidate_mean",
            "displacement_units": "m",
            "intercept": self.newmark_logistic_intercept,
            "slope": self.newmark_logistic_slope,
            "reference_displacement_m": (
                self.newmark_logistic_reference_displacement
            ),
            "maximum_probability": self.newmark_logistic_max_probability,
            "expected_groups_selected": float(np.sum(group_probability)),
            "candidate_displacement_quantiles_m": {
                str(quantile): float(np.quantile(group_displacement, quantile))
                for quantile in (0.0, 0.1, 0.5, 0.9, 1.0)
            },
            "group_details": [
                {
                    "label": int(label),
                    "mean_empirical_displacement_m": float(displacement),
                    "occurrence_probability": float(probability),
                }
                for label, displacement, probability in zip(
                    unique_labels, group_displacement, group_probability
                )
            ],
        }

    def _generate_hydrologic_selection_weight(
        self,
        labeled_2d: np.ndarray,
        critical_wetness_1d: np.ndarray,
    ) -> Tuple[np.ndarray, dict]:
        """Invert group-mean critical wetness over current candidates.

        This is the hydrologic counterpart to ranking candidates by a critical
        forcing threshold in the coseismic path. Lower critical wetness means
        less hydrologic forcing is required for failure and therefore receives
        greater weight. As in the coseismic path, every node in a candidate
        group receives the same group-level weight. The result is an
        uncalibrated selection weight, not an event-occurrence probability.
        """
        labels = np.asarray(labeled_2d)
        if labels.shape != self.grid.shape:
            raise ValueError("labeled_2d must match the grid shape")
        critical = np.asarray(critical_wetness_1d, dtype=float)
        if critical.size != self.grid.number_of_nodes:
            raise ValueError(
                "critical_wetness_1d must contain one value per grid node"
            )
        critical = critical.reshape(self.grid.shape)
        candidates = labels > 0
        weights = np.zeros(self.grid.shape, dtype=np.float32)
        if not np.any(candidates):
            return weights, {
                "performed": False,
                "reason": "No candidate nodes",
                "calibrated_probability": False,
            }
        if not np.all(np.isfinite(critical[candidates])):
            raise ValueError("critical wetness must be finite at candidate nodes")

        unique_labels = np.unique(labels[candidates])
        group_critical = np.asarray(
            _nd.mean(critical, labels=labels, index=unique_labels), dtype=float
        )
        if not np.all(np.isfinite(group_critical)):
            raise ValueError("group-mean critical wetness must be finite")

        minimum = float(np.min(group_critical))
        maximum = float(np.max(group_critical))
        if maximum > minimum:
            group_weights = 1.0 - (group_critical - minimum) / (
                maximum - minimum
            )
            performed = True
            reason = None
        else:
            group_weights = np.ones(unique_labels.size, dtype=float)
            performed = False
            reason = "All candidate groups have the same mean critical wetness"

        lookup = np.zeros(int(labels.max()) + 1, dtype=np.float32)
        lookup[unique_labels] = group_weights.astype(np.float32)
        weights[:] = lookup[labels]
        np.clip(weights, 0.0, 1.0, out=weights)
        return weights, {
            "performed": performed,
            "reason": reason,
            "minimum_critical_wetness": minimum,
            "maximum_critical_wetness": maximum,
            "group_details": [
                {
                    "label": int(label),
                    "mean_critical_wetness": float(group_mean),
                    "selection_weight": float(group_weight),
                }
                for label, group_mean, group_weight in zip(
                    unique_labels, group_critical, group_weights
                )
            ],
            "calibrated_probability": False,
        }

    def _generate_landslide_probability(
        self,
        labeled_2d: np.ndarray,
        slope_deg_1d: np.ndarray | None,
        critical_accel_1d: np.ndarray | None,
        h_pga_1d: np.ndarray,
        v_pga_1d: np.ndarray,
        random_seed: int | None,
        normalize: bool = True,
    ) -> Tuple[np.ndarray, dict]:
        """
        Build per-group failure probabilities (optionally normalized).

        Parameters
        ----------
        labeled_2d : np.ndarray
            2-D labels for candidate regions.
        slope_deg_1d : np.ndarray or None
            Node-wise slope angles (degrees).
        critical_accel_1d : np.ndarray or None
            Critical acceleration (m/s^2). If None, default 0.2 used.
        h_pga_1d, v_pga_1d : np.ndarray
            Horizontal/vertical PGA (multiples of g).
        random_seed : int or None
            Seed for reproducibility.
        normalize : bool
            Min-max normalize group probabilities.

        Returns
        -------
        probability_2d : np.ndarray
            2-D per-node probabilities by group.
        metadata : dict
            Details of normalization and group-level metrics.
        """
        h_grid = np.asarray(h_pga_1d).reshape(self.grid.shape)
        v_grid = np.asarray(v_pga_1d).reshape(self.grid.shape)
        if random_seed is not None:
            np.random.seed(random_seed)
        if critical_accel_1d is None:
            crit_grid = np.full(self.grid.shape, 0.2, dtype=np.float32)
        else:
            crit_grid = np.asarray(critical_accel_1d).reshape(self.grid.shape)
        slope_grid = None
        if slope_deg_1d is not None:
            slope_grid = np.asarray(slope_deg_1d).reshape(self.grid.shape)

        unique_labels = np.unique(labeled_2d)[1:]
        if len(unique_labels) == 0:
            return np.zeros_like(labeled_2d, dtype=np.float32), {}

        # ------------------------------------------------------------------
        # Compute all per-group means in one vectorised call each.
        # scipy.ndimage.mean never materialises per-group boolean masks.
        # ------------------------------------------------------------------
        mean_h    = np.asarray(_nd.mean(h_grid,    labels=labeled_2d, index=unique_labels))
        mean_v    = np.asarray(_nd.mean(v_grid,    labels=labeled_2d, index=unique_labels))
        mean_crit = np.asarray(_nd.mean(crit_grid, labels=labeled_2d, index=unique_labels))
        if slope_grid is not None:
            mean_slope = np.asarray(_nd.mean(slope_grid, labels=labeled_2d, index=unique_labels))
        else:
            mean_slope = None

        # Scalar results only — no masks stored anywhere.
        group_probs = {}
        raw_probs   = np.zeros(len(unique_labels), dtype=np.float64)

        for i, lab in enumerate(unique_labels):
            local_crit = float(mean_crit[i])
            mh = float(mean_h[i])
            mv = float(mean_v[i])
            resultant  = float(np.sqrt(mh ** 2 + mv ** 2))
            pga_ratio  = resultant / local_crit if local_crit > 0 else np.inf
            base_prob  = self._sel___calculate_acceleration_probability(pga_ratio, local_crit)
            if mean_slope is not None:
                base_prob *= self._sel___calculate_slope_stability_factor(float(mean_slope[i]))
            stochastic = float(np.random.lognormal(mean=0, sigma=0.2))
            group_prob = float(np.clip(base_prob * stochastic, 0, 1))
            raw_probs[i] = group_prob
            group_probs[int(lab)] = {
                "probability":            group_prob,
                "critical_acceleration":  local_crit,
                "resultant_pga":          resultant,
                "pga_ratio":              pga_ratio,
                "base_probability":       base_prob,
                # no "mask" key — that was the memory killer
            }

        # ------------------------------------------------------------------
        # Normalise if requested, then paint prob_2d with a lookup array.
        # lookup[label] = probability; prob_2d = lookup[labeled_2d] is a
        # single vectorised index — no per-group masks, no loop.
        # ------------------------------------------------------------------
        max_label   = int(labeled_2d.max())
        prob_lookup = np.zeros(max_label + 1, dtype=np.float32)

        if normalize and len(raw_probs) > 1:
            min_p, max_p = float(raw_probs.min()), float(raw_probs.max())
            if max_p > min_p:
                norm_vals = (raw_probs - min_p) / (max_p - min_p)
                norm_meta = {"performed": True,
                             "min_raw_prob": min_p, "max_raw_prob": max_p}
            else:
                norm_vals = raw_probs.copy()
                norm_meta = {"performed": False,
                             "reason": "All groups have the same probability",
                             "value": min_p}
            for i, lab in enumerate(unique_labels):
                nv = float(norm_vals[i])
                prob_lookup[int(lab)] = nv
                group_probs[int(lab)]["normalized_probability"] = nv
        else:
            norm_meta = {"performed": False, "reason": "Only one group present"}
            for i, lab in enumerate(unique_labels):
                prob_lookup[int(lab)] = raw_probs[i]

        prob_2d = prob_lookup[labeled_2d].astype(np.float32)
        del prob_lookup  # free immediately

        meta = self._sel__create_metadata(
            group_probs, prob_2d, norm_meta, normalized=normalize
        )
        return prob_2d, meta

    def _sel__calculate_group_probability(
        self,
        h_grid,
        v_grid,
        crit_grid,
        mask,
        slope_grid=None,
        soil_array=None,
        geological_factor_array=None,
    ) -> dict:
        """
        Compute group-level probability from PGA ratio and modifiers.
        """
        local_crit = float(np.mean(crit_grid[mask]))
        gh = h_grid[mask]
        gv = v_grid[mask]
        resultant = float(np.sqrt(np.mean(gh) ** 2 + np.mean(gv) ** 2))
        pga_ratio = resultant / local_crit if local_crit > 0 else np.inf
        base_prob = self._sel___calculate_acceleration_probability(
            pga_ratio, local_crit
        )
        if slope_grid is not None:
            mean_slope = float(np.mean(slope_grid[mask]))
            slope_factor = self._sel___calculate_slope_stability_factor(mean_slope)
            base_prob *= slope_factor
        if soil_array is not None:
            soil_susc = float(np.mean(soil_array[mask]))
            base_prob *= 1 + soil_susc
        if geological_factor_array is not None:
            geo = float(np.mean(geological_factor_array[mask]))
            base_prob *= 1 + 0.5 * geo
        stochastic = float(np.random.lognormal(mean=0, sigma=0.2))
        group_prob = float(np.clip(base_prob * stochastic, 0, 1))
        return {
            "probability": group_prob,
            "critical_acceleration": local_crit,
            "resultant_pga": resultant,
            "pga_ratio": pga_ratio,
            "base_probability": base_prob,
        }

    def _sel__normalize_group_probabilities(
        self, group_probs: dict
    ) -> Tuple[dict, dict]:
        """
        Min–max normalize group probabilities when multiple groups exist.
        """
        probs = [info["probability"] for info in group_probs.values()]
        if len(probs) <= 1:
            norm_meta = {"performed": False, "reason": "Only one group present"}
            return group_probs, norm_meta
        min_p, max_p = min(probs), max(probs)
        if max_p <= min_p:
            norm_meta = {
                "performed": False,
                "reason": "All groups have the same probability",
                "value": min_p,
            }
            return group_probs, norm_meta
        out = {}
        for lab, info in group_probs.items():
            ninfo = info.copy()
            ninfo["normalized_probability"] = (info["probability"] - min_p) / (
                max_p - min_p
            )
            out[lab] = ninfo
        return out, {"performed": True, "min_raw_prob": min_p, "max_raw_prob": max_p}

    def _sel__apply_probabilities_to_array(
        self, prob_arr: np.ndarray, group_probs: dict, normalized: bool = False
    ) -> np.ndarray:
        """
        Write per-group probabilities into a 2-D array.
        """
        for lab, info in group_probs.items():
            if normalized and "normalized_probability" in info:
                prob_arr[info["mask"]] = info["normalized_probability"]
            else:
                prob_arr[info["mask"]] = info["probability"]
        return prob_arr

    def _sel__create_metadata(
        self,
        group_probs: dict,
        prob_arr: np.ndarray,
        norm_meta: dict,
        normalized: bool = False,
    ) -> dict:
        """
        Collect metadata for selection probabilities and normalization.
        """
        meta = {"group_details": [], "normalization": norm_meta}
        for lab, info in group_probs.items():
            entry = {
                "label": lab,
                "critical_acceleration": info["critical_acceleration"],
                "resultant_pga": info["resultant_pga"],
                "pga_ratio": info["pga_ratio"],
                "base_probability": info["base_probability"],
            }
            if normalized and "normalized_probability" in info:
                entry["raw_probability"] = info["probability"]
                entry["final_probability"] = info["normalized_probability"]
            else:
                entry["final_probability"] = info["probability"]
            meta["group_details"].append(entry)
        nz = prob_arr[prob_arr > 0]
        if len(nz) > 0:
            meta["overall_proportion"] = float(np.mean(nz))
            meta["max_proportion"] = float(np.max(nz))
            meta["min_proportion"] = float(np.min(nz))
        else:
            meta["overall_proportion"] = 0.0
            meta["max_proportion"] = 0.0
            meta["min_proportion"] = 0.0
        return meta

    def _sel___calculate_acceleration_probability(
        self, pga_ratio: float, critical_acceleration: float
    ) -> float:
        """
        Combine vulnerability term and PGA ratio via a sigmoid-like mapping.
        """
        if critical_acceleration <= 0:
            return 1.0
        epsilon = 1e-3
        exponent = -5 * (1.0 / max(critical_acceleration, epsilon))
        exponent = np.clip(exponent, -700, 700)
        base_probability = 1 - np.exp(exponent)
        pga_effect = _expit(5 * (pga_ratio - 1))
        return float(np.clip(base_probability * pga_effect, 0, 1))

    def _sel___calculate_slope_stability_factor(self, slope_deg: float) -> float:
        """
        Empirical slope-stability weighting based on slope angle (deg).
        """
        if slope_deg <= 30:
            return 1 + 0.02 * slope_deg
        elif 30 < slope_deg <= 45:
            return 1 + 0.6 * ((slope_deg - 30) / 15)
        else:
            return 2.0

    def _probabilistic_group_selection(
        self,
        labeled_2d: np.ndarray,
        probability_2d: np.ndarray,
        proportion_method: str = "empirical",
        custom_proportion: float | None = None,
        random_seed: int | None = 5000,
        reproducible: bool = True,
    ) -> Tuple[np.ndarray, dict]:
        """
        Select groups probabilistically using mean probability and proportion rule.
        """
        unique_labels = np.unique(labeled_2d)
        unique_labels = unique_labels[unique_labels != 0]
        num_groups = len(unique_labels)
        if reproducible and random_seed is not None:
            np.random.seed(random_seed)
        group_means = _nd.mean(probability_2d, labels=labeled_2d, index=unique_labels)
        group_means = np.array(group_means, dtype=float)
        if custom_proportion is not None:
            proportion = custom_proportion
            method = "user_defined"
        else:
            proportion = self._sel___calculate_landslide_proportion(
                group_means, method=proportion_method
            )
            method = proportion_method
        if np.sum(group_means) == 0:
            return np.zeros_like(labeled_2d), {
                "method_used": method,
                "proportion_calculated": 0.0,
                "num_groups_total": num_groups,
                "num_groups_selected": 0,
                "selected_labels": [],
                "group_probabilities": {},
                "selection_probabilities": {},
            }
        normalized = group_means / np.sum(group_means)
        num_to_select = max(1, int(np.ceil(num_groups * proportion)))
        num_to_select = min(num_to_select, num_groups)
        selected = np.random.choice(
            unique_labels, num_to_select, replace=False, p=normalized
        )
        max_label       = int(labeled_2d.max())
        sel_lookup      = np.zeros(max_label + 1, dtype=bool)
        sel_lookup[selected] = True
        selected_groups = np.where(sel_lookup[labeled_2d], labeled_2d, 0)
        del sel_lookup
        metadata = {
            "method_used": method,
            "proportion_calculated": float(proportion),
            "num_groups_total": num_groups,
            "num_groups_selected": num_to_select,
            "selected_labels": selected.tolist(),
            "group_probabilities": dict(
                zip(unique_labels.tolist(), group_means.tolist())
            ),
            "selection_probabilities": dict(
                zip(unique_labels.tolist(), normalized.tolist())
            ),
        }
        return selected_groups, metadata

    def _sel___calculate_landslide_proportion(
        self, group_probs: np.ndarray, method: str = "empirical"
    ) -> float:
        """
        Compute recommended proportion of landslide groups to select.
        """
        valid = group_probs[group_probs > 0]
        if len(valid) == 0:
            return 0.0
        if method == "empirical":
            mean_risk = float(np.mean(valid))
            if mean_risk > 0.8:
                base = 0.15 + (mean_risk - 0.8) * 2.0
            elif mean_risk > 0.5:
                base = 0.10 + (mean_risk - 0.5) * 0.167
            elif mean_risk > 0.3:
                base = 0.08 + (mean_risk - 0.3) * 0.10
            else:
                base = 0.05 + mean_risk * 0.10
            thr = np.percentile(valid, 80)
            tail = np.sum(valid >= thr) / len(valid)
            prop = 0.7 * base + 0.3 * tail
            return float(np.clip(prop, 0.05, 0.7))
        elif method == "statistical":
            mean_p = float(np.mean(valid))
            std_p = float(np.std(valid))
            q75 = float(np.percentile(valid, 75))
            q90 = float(np.percentile(valid, 90))
            threshold = q75 + 0.5 * (q90 - q75)
            prop = np.sum(valid >= threshold) / len(valid)
            risk_adj = float(np.clip(mean_p / 0.5, 0.5, 2.0))
            return float(np.clip(prop * risk_adj, 0.05, 0.65))
        elif method == "risk_profile":
            mean_p = float(np.mean(valid))
            median_p = float(np.median(valid))
            std_p = float(np.std(valid))
            max_p = float(np.max(valid))
            q75 = float(np.percentile(valid, 75))
            cv = (std_p / mean_p) if mean_p > 0 else 0.0
            base = (
                0.35 * (mean_p / max_p)
                + 0.25 * (median_p / max_p)
                + 0.20 * (q75 / max_p)
                + 0.20 * np.clip(cv, 0, 1)
            )
            if mean_p > 0.7:
                sf = 1.8
            elif mean_p > 0.5:
                sf = 1.4 + (mean_p - 0.5) * 2.0
            elif mean_p > 0.3:
                sf = 1.2 + (mean_p - 0.3) * 1.0
            else:
                sf = 1.0 + mean_p * 0.667
            return float(np.clip(base * sf, 0.05, 0.75))
        elif method == "adaptive":
            q25, q50, q75 = np.percentile(valid, [25, 50, 75])
            iqr = q75 - q25
            mean_p = float(np.mean(valid))
            if iqr < 0.05:
                prop = 0.15 + (mean_p * 0.4)
            elif iqr < 0.15:
                prop = 0.12 + (mean_p * 0.35) + (iqr * 0.5)
            elif iqr < 0.30:
                prop = 0.10 + (mean_p * 0.25) + (iqr * 0.8)
            else:
                prop = 0.08 + (q75 * 0.4) + (iqr * 0.3)
            return float(np.clip(prop, 0.05, 0.70))
        elif method == "conservative":
            q90 = float(np.percentile(valid, 90))
            q95 = float(np.percentile(valid, 95))
            mean_p = float(np.mean(valid))
            threshold = 0.7 * q90 + 0.3 * q95
            base_prop = np.sum(valid >= threshold) / len(valid)
            if mean_p > 0.6:
                prop = base_prop * 1.5
            elif mean_p > 0.4:
                prop = base_prop * 1.2
            else:
                prop = base_prop
            return float(np.clip(prop, 0.05, 0.50))
        else:
            raise ValueError(
                "Invalid method. Choose 'empirical', 'statistical', 'risk_profile', 'adaptive', or 'conservative'."
            )

    def _generate_landslide_proportion_from_pga(
        self,
        labeled_2d: np.ndarray,
        weight_2d: np.ndarray | None,
        h_pga_1d: np.ndarray,
        v_pga_1d: np.ndarray,
        random_seed: int | None = None,
    ) -> Tuple[np.ndarray, float, dict]:
        """
        Compute per-group probabilities using PGA-based weighting and return a mean proportion.
        """
        h_arr = np.asarray(h_pga_1d).reshape(self.grid.shape)
        v_arr = np.asarray(v_pga_1d).reshape(self.grid.shape)
        weight_grid = np.asarray(weight_2d) if weight_2d is not None else None
        if random_seed is not None:
            np.random.seed(random_seed)
        unique_labels = np.unique(labeled_2d)
        unique_labels = unique_labels[unique_labels != 0]
        prob_2d = np.zeros_like(labeled_2d, dtype=np.float32)
        group_probs = []
        metadata = {
            "group_data": [],
            "mean_h_pga": float(np.nanmean(h_arr)),
            "mean_v_pga": float(np.nanmean(v_arr)),
            "num_groups": int(len(unique_labels)),
        }
        if len(unique_labels) == 0:
            return prob_2d, 0.0, metadata

        # Vectorised group means — no per-group boolean masks.
        mean_h_arr = np.asarray(_nd.mean(h_arr, labels=labeled_2d, index=unique_labels))
        mean_v_arr = np.asarray(_nd.mean(v_arr, labels=labeled_2d, index=unique_labels))
        if weight_grid is not None:
            mean_w_arr = np.asarray(_nd.mean(weight_grid, labels=labeled_2d, index=unique_labels))
        else:
            mean_w_arr = None

        max_label   = int(labeled_2d.max())
        prob_lookup = np.zeros(max_label + 1, dtype=np.float32)
        group_probs_list = []

        for i, lab in enumerate(unique_labels):
            mean_h = float(mean_h_arr[i]) if not np.isnan(mean_h_arr[i]) else 0.0
            mean_v = float(mean_v_arr[i]) if not np.isnan(mean_v_arr[i]) else 0.0
            resultant  = float(np.sqrt(mean_h ** 2 + mean_v ** 2))
            vh_ratio   = float(mean_v / mean_h) if mean_h > 0 else 0.0
            h_prob     = float(self._sel___calculate_prob_from_h_pga(mean_h))
            r_prob     = float(self._sel___calculate_prob_from_resultant(resultant, vh_ratio))
            base_prob  = 0.7 * h_prob + 0.3 * r_prob
            weight_factor = 1.0
            if mean_w_arr is not None:
                gw = float(mean_w_arr[i])
                weight_factor = float(1.0 / (gw + 1e-10))
                base_prob *= weight_factor
            stochastic = float(np.random.lognormal(mean=0, sigma=0.3))
            group_prob = float(np.clip(base_prob * stochastic, 0.0, 1.0))
            prob_lookup[int(lab)] = group_prob
            group_probs_list.append(group_prob)
            metadata["group_data"].append({
                "label":        int(lab),
                "mean_h_pga":   mean_h,
                "mean_v_pga":   mean_v,
                "resultant_pga": resultant,
                "vh_ratio":     vh_ratio,
                "h_prob":       h_prob,
                "r_prob":       r_prob,
                "base_prob":    float(base_prob),
                "weight_factor": weight_factor,
                "final_prob":   group_prob,
            })

        prob_2d = prob_lookup[labeled_2d].astype(np.float32)
        del prob_lookup
        proportion = float(np.mean(group_probs_list))
        metadata["overall_proportion"] = proportion
        return prob_2d, proportion, metadata

    def _select_groups_by_proportion_weighted(
        self,
        labeled_2d: np.ndarray,
        probability_2d: np.ndarray,
        proportion: float | None = None,
    ) -> Tuple[np.ndarray, list]:
        """
        Select a proportion of groups using their mean probabilities as weights.
        """
        unique_labels = np.unique(labeled_2d)
        unique_labels = unique_labels[unique_labels != 0]
        num_groups = len(unique_labels)
        if num_groups == 0:
            return np.zeros_like(labeled_2d), []
        if proportion is not None:
            num_to_select = int(np.ceil(proportion * num_groups))
            num_to_select = max(1, min(num_to_select, num_groups))
        else:
            num_to_select = num_groups
        # ndimage.mean over all groups at once — no per-label mask loop.
        group_means = np.asarray(
            _nd.mean(probability_2d, labels=labeled_2d, index=unique_labels),
            dtype=float,
        )
        group_means = np.nan_to_num(group_means, nan=0.0, posinf=0.0, neginf=0.0)
        total = group_means.sum()
        p = (np.ones(num_groups) / num_groups) if total <= 0 else (group_means / total)
        selected = np.random.choice(unique_labels, num_to_select, replace=False, p=p)

        # Lookup-array painting — avoids np.isin() + multiplication.
        max_label       = int(labeled_2d.max())
        sel_lookup      = np.zeros(max_label + 1, dtype=bool)
        sel_lookup[selected] = True
        selected_groups = np.where(sel_lookup[labeled_2d], labeled_2d, 0)
        del sel_lookup
        return selected_groups, selected.tolist()

    def _sel___calculate_prob_from_h_pga(self, h_pga: float) -> float:
        """Probability heuristic from horizontal PGA magnitude (g)."""
        if h_pga < 0.05:
            return 0.01 * (h_pga / 0.05)
        else:
            return 0.01 + 0.3 * (h_pga - 0.05)

    def _sel___calculate_prob_from_resultant(
        self, resultant_pga: float, vh_ratio: float
    ) -> float:
        """Probability heuristic from resultant PGA magnitude and V/H ratio."""
        base = self._sel___calculate_prob_from_h_pga(resultant_pga)
        if vh_ratio > 0.5:
            vh_factor = 1.0 + 0.2 * (vh_ratio - 0.5)
            base *= min(vh_factor, 1.5)
        return base

    # ---------------------------------------------------------------------
    # SPLIT (KDE-based) (inlined from split.py)
    # ---------------------------------------------------------------------
    def _recursive_split_wide_regions(
        self,
        labeled_2d: np.ndarray,
        aspect_2d: np.ndarray,
        slopes_2d: np.ndarray,
        kde_results,
        transform_info,
        width_threshold: float = 1.5,
        max_iterations: int = 10,
        min_region_size: int = 10,
        convergence_threshold: float = 0.95,
        verbose: bool = False,
    ) -> Tuple[np.ndarray, list]:
        """
        Recursively split regions whose actual width exceeds KDE-expected width.

        Parameters
        ----------
        labeled_2d : np.ndarray
        aspect_2d : np.ndarray
        slopes_2d : np.ndarray
        kde_results : dict
            Must contain key 'overall' with a gaussian_kde instance.
        transform_info : dict
            Contains transformation flags (e.g., log_x/log_y).
        width_threshold : float
            Split when actual/expected width > threshold.
        max_iterations : int
            Maximum recursive iterations.
        min_region_size : int
            Minimum pixels to consider splitting.
        convergence_threshold : float
            Stop if fraction of conforming regions exceeds threshold.
        verbose : bool

        Returns
        -------
        (final_labels, all_split_info)
        """
        elevation_grid = self.grid.at_node["topographic__elevation"]
        current_labels = labeled_2d.copy()
        all_split_info = []
        logger.info(
            f"  Recursive split | max_iterations={max_iterations} | "
            f"width_threshold={width_threshold} | convergence={convergence_threshold}"
        )

        for iteration in range(max_iterations):
            import time as _time
            t_iter = _time.perf_counter()
            unique_labels = np.unique(current_labels)
            unique_labels = unique_labels[unique_labels != 0]
            logger.info(
                f"  [Split] Iteration {iteration + 1}/{max_iterations} — "
                f"{len(unique_labels):,} regions to evaluate"
            )

            props = self._split__calculate_region_dimensions(
                current_labels, elevation_grid, aspect_2d, slopes_2d,
                self.grid, unique_labels,
            )
            region_df = pd.DataFrame({
                "label":            props["label"],
                "length_m":         props["slope_direction_length_new"],
                "width_m":          props["perpendicular_width_new"],
                "area":             props["area"],
                "direction_method": props["direction_method"],
            })
            region_df = region_df[region_df["area"] >= min_region_size]

            if len(region_df) == 0:
                logger.info("  [Split] No regions meet min_region_size — stopping.")
                break

            new_labels, split_info = self._split__split_wide_regions_single_iteration(
                self.grid, current_labels, region_df,
                kde_results, transform_info, width_threshold,
            )
            num_splits     = len(split_info)
            total_regions  = len(region_df)
            conforming     = total_regions - num_splits
            conformance_rate = (conforming / total_regions) if total_regions > 0 else 1.0

            for split in split_info:
                split["iteration"] = iteration + 1
            all_split_info.extend(split_info)

            logger.info(
                f"  [Split] Iteration {iteration + 1} complete in "
                f"{_time.perf_counter() - t_iter:.1f}s | "
                f"split {num_splits:,}/{total_regions:,} regions | "
                f"conformance {conformance_rate:.1%}"
            )

            if num_splits == 0:
                logger.info("  [Split] No regions needed splitting — converged.")
                break
            elif conformance_rate >= convergence_threshold:
                logger.info(
                    f"  [Split] Conformance {conformance_rate:.1%} ≥ "
                    f"threshold {convergence_threshold:.1%} — stopping early."
                )
                break

            current_labels = new_labels

        final_unique = np.unique(current_labels)
        final_unique  = final_unique[final_unique != 0]
        logger.info(
            f"  [Split] Finished — {len(all_split_info):,} total splits | "
            f"{len(final_unique):,} final regions"
        )
        return current_labels, all_split_info

    def _split__calculate_region_dimensions(
        self,
        labeled_2d: np.ndarray,
        elevation_1d: np.ndarray,
        aspect_2d: np.ndarray,
        slopes_2d: np.ndarray,
        grid,
        unique_labels=None,
    ) -> dict:
        """
        Compute length/width for each labeled region using elevation or aspect-derived direction.
        """
        elevation_grid = elevation_1d.reshape(grid.shape)
        slopes_grid = slopes_2d.reshape(grid.shape)
        aspect_grid = aspect_2d.reshape(grid.shape)
        if unique_labels is None:
            unique_labels = np.unique(labeled_2d)
            unique_labels = unique_labels[unique_labels != 0]
        regions = _regionprops(labeled_2d)
        labels, areas, min_elevations, max_elevations = [], [], [], []
        region_coords_map = {}  # cache coords to avoid re-scanning full grid below
        for region in regions:
            labels.append(region.label)
            areas.append(region.area)
            rc = region.coords  # shape (n_pixels, 2)
            region_coords_map[region.label] = rc
            region_elev = elevation_grid[rc[:, 0], rc[:, 1]]
            min_elevations.append(np.min(region_elev))
            max_elevations.append(np.max(region_elev))
        labels = np.array(labels)
        areas = np.array(areas)
        min_elevations = np.array(min_elevations)
        max_elevations = np.array(max_elevations)
        result_props = {
            "label": labels,
            "area": areas,
            "min_elevation": min_elevations,
            "max_elevation": max_elevations,
            "local_relief": max_elevations - min_elevations,
            "slope_direction_length_new": np.zeros(len(labels)),
            "perpendicular_width_new": np.zeros(len(labels)),
            "direction_method": [""] * len(labels),
        }
        relief_threshold = 2.0
        for i, label_num in enumerate(unique_labels):
            if label_num == 0:
                continue
            prop_idx = np.where(result_props["label"] == label_num)[0]
            if len(prop_idx) == 0:
                continue
            prop_idx = prop_idx[0]
            elevation_relief = result_props["local_relief"][prop_idx]
            rc = region_coords_map.get(label_num)
            if rc is None or len(rc) == 0:
                continue
            row_coords = rc[:, 0]
            col_coords = rc[:, 1]
            x_coords = col_coords * grid.dx
            y_coords = row_coords * grid.dy
            coords = np.column_stack([x_coords, y_coords])
            gradient_direction = None
            method_used = None
            if elevation_relief > relief_threshold:
                region_elev = elevation_grid[row_coords, col_coords]
                max_elev = result_props["max_elevation"][prop_idx]
                min_elev = result_props["min_elevation"][prop_idx]
                tol = 0.1 * elevation_relief
                high_idx = region_elev >= (max_elev - tol)
                low_idx = region_elev <= (min_elev + tol)
                high_c = coords[high_idx]
                low_c = coords[low_idx]
                if len(high_c) > 0 and len(low_c) > 0:
                    downslope_vec = np.mean(low_c, axis=0) - np.mean(high_c, axis=0)
                    grad_len = np.linalg.norm(downslope_vec)
                    if grad_len > 0:
                        gradient_direction = downslope_vec / grad_len
                        method_used = "elevation_gradient"
            if gradient_direction is None:
                region_aspects = aspect_grid[row_coords, col_coords]
                region_slopes = slopes_grid[row_coords, col_coords]
                slope_threshold = max(np.percentile(region_slopes, 25), 1.0)
                valid_mask = region_slopes > slope_threshold
                if np.sum(valid_mask) > 0:
                    valid_aspects = region_aspects[valid_mask]
                    valid_slopes = region_slopes[valid_mask]
                    downslope_aspects_rad = (valid_aspects + 180) * np.pi / 180
                    cos_a = np.cos(downslope_aspects_rad) * valid_slopes
                    sin_a = np.sin(downslope_aspects_rad) * valid_slopes
                    mean_cos = np.sum(cos_a) / np.sum(valid_slopes)
                    mean_sin = np.sum(sin_a) / np.sum(valid_slopes)
                    mean_dir_rad = np.arctan2(mean_sin, mean_cos)
                    cart_angle = np.pi / 2 - mean_dir_rad
                    gradient_direction = np.array(
                        [np.cos(cart_angle), np.sin(cart_angle)]
                    )
                    method_used = "aspect_weighted"
                else:
                    valid_aspects = region_aspects[~np.isnan(region_aspects)]
                    if len(valid_aspects) > 0:
                        downslope_aspects_rad = (valid_aspects + 180) * np.pi / 180
                        cos_a = np.cos(downslope_aspects_rad)
                        sin_a = np.sin(downslope_aspects_rad)
                        mean_dir_rad = np.arctan2(np.mean(sin_a), np.mean(cos_a))
                        cart_angle = np.pi / 2 - mean_dir_rad
                        gradient_direction = np.array(
                            [np.cos(cart_angle), np.sin(cart_angle)]
                        )
                        method_used = "aspect_simple"
                    else:
                        r = _regionprops(labeled_2d == label_num)[0]
                        orientation = r.orientation
                        gradient_direction = np.array(
                            [np.cos(orientation), np.sin(orientation)]
                        )
                        method_used = "region_orientation"
            perp_dir = np.array([-gradient_direction[1], gradient_direction[0]])
            centroid = np.mean(coords, axis=0)
            centered = coords - centroid
            grad_proj = np.dot(centered, gradient_direction)
            perp_proj = np.dot(centered, perp_dir)
            result_props["slope_direction_length_new"][prop_idx] = np.max(
                grad_proj
            ) - np.min(grad_proj)
            result_props["perpendicular_width_new"][prop_idx] = np.max(
                perp_proj
            ) - np.min(perp_proj)
            result_props["direction_method"][prop_idx] = method_used
        return result_props

    def _split__split_wide_regions_single_iteration(
        self,
        grid,
        labeled_2d: np.ndarray,
        region_df: pd.DataFrame,
        kde_results,
        transform_info,
        width_threshold: float = 1.5,
        label_col: str = "label",
        length_col: str = "length_m",
        width_col: str = "width_m",
    ) -> Tuple[np.ndarray, list]:
        """
        Perform one iteration of splitting using KDE-expected widths and main axis direction.
        """
        new_labels = labeled_2d.copy()
        next_label = np.max(labeled_2d) + 1 if labeled_2d.size > 0 else 1
        split_info = []
        kde = kde_results["overall"]
        log_x = transform_info.get("log_x", False)
        log_y = transform_info.get("log_y", False)
        regions_to_split = []
        for _, row in region_df.iterrows():
            label_id = row[label_col]
            if label_id == 0:
                continue
            length = row[length_col]
            actual_width = row[width_col]
            if length <= 0 or actual_width <= 0:
                continue
            length_t = np.log(length) if log_x else length
            num_samples = 200
            max_attempts = 500
            candidates = kde.resample(max_attempts) # (2, 500), one call
            tol = 0.05 * (1 + abs(length_t))
            keep = np.abs(candidates[0] - length_t) < tol
            samples = candidates[1, keep][:num_samples]
            if len(samples) < 10:
                samples = kde.resample(num_samples)[1, :]
            expected_widths = np.exp(samples) if log_y else np.asarray(samples)
            expected_width = float(np.median(expected_widths))
            width_ratio = actual_width / expected_width
            if width_ratio > width_threshold:
                main_direction = self._split__extract_direction_from_region_data(
                    row, labeled_2d, grid
                )
                regions_to_split.append(
                    {
                        "label": label_id,
                        "actual_width": float(actual_width),
                        "expected_width": float(expected_width),
                        "ratio": float(width_ratio),
                        "main_direction": main_direction,
                        "direction_method": row.get("direction_method", "unknown"),
                    }
                )
        for region in regions_to_split:
            label_id = region["label"]
            mask = labeled_2d == label_id
            rrows, rcols = np.where(mask)
            if len(rrows) == 0:
                continue
            x_coords = rcols * grid.dx
            y_coords = rrows * grid.dy
            coords = np.column_stack([x_coords, y_coords])
            if region["main_direction"] is not None:
                split_dir = np.array(
                    [-region["main_direction"][1], region["main_direction"][0]]
                )
            else:
                split_dir = self._split__get_pca_split_direction(coords)
            centroid = np.mean(coords, axis=0)
            centered = coords - centroid
            projections = np.dot(centered, split_dir)
            split_mask = projections >= 0
            part1_rows = rrows[split_mask]
            part1_cols = rcols[split_mask]
            part2_rows = rrows[~split_mask]
            part2_cols = rcols[~split_mask]
            if len(part1_rows) == 0 or len(part2_rows) == 0:
                continue
            part1_mask = np.zeros_like(mask, dtype=bool)
            part2_mask = np.zeros_like(mask, dtype=bool)
            part1_mask[part1_rows, part1_cols] = True
            part2_mask[part2_rows, part2_cols] = True
            new_labels[part1_mask] = next_label
            part1_label = next_label
            next_label += 1
            new_labels[part2_mask] = next_label
            part2_label = next_label
            next_label += 1
            region["part1_label"] = int(part1_label)
            region["part2_label"] = int(part2_label)
            region["original_size"] = int(len(rrows))
            region["part1_size"] = int(len(part1_rows))
            region["part2_size"] = int(len(part2_rows))
            region["split_direction"] = (
                split_dir.tolist() if region["main_direction"] is not None else None
            )
            split_info.append(region)
        return new_labels, split_info

    def _split__extract_direction_from_region_data(
        self, region_row: pd.Series, labeled_2d: np.ndarray, grid
    ) -> np.ndarray | None:
        """
        Reconstruct main axis direction using PCA of region coordinates.
        """
        label_id = region_row["label"]
        mask = labeled_2d == label_id
        rrows, rcols = np.where(mask)
        if len(rrows) == 0:
            return None
        x_coords = rcols * grid.dx
        y_coords = rrows * grid.dy
        coords = np.column_stack([x_coords, y_coords])
        return self._split__get_region_major_axis(coords)

    def _split__get_region_major_axis(self, coords: np.ndarray) -> np.ndarray:
        """
        Compute region major-axis unit vector via PCA.
        """
        if len(coords) < 2:
            return np.array([1, 0])
        centroid = np.mean(coords, axis=0)
        centered = coords - centroid
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major_idx = np.argmax(eigvals)
        major_axis = eigvecs[:, major_idx]
        if major_axis[0] < 0:
            major_axis = -major_axis
        return major_axis

    def _split__get_pca_split_direction(self, coords: np.ndarray) -> np.ndarray:
        """
        Return direction perpendicular to the major axis (PCA fallback).
        """
        major_axis = self._split__get_region_major_axis(coords)
        return np.array([-major_axis[1], major_axis[0]])

    # ---------------------------------------------------------------------
    # DISPLACEMENT (Newmark) (inlined from displacement.py)
    # ---------------------------------------------------------------------
    def _calculate_newmark_displacement(
        self,
        a_difference_1d: np.ndarray,
        selected_labels_2d: np.ndarray,
        time_shaking_2d: np.ndarray,
    ) -> np.ndarray:
        """
        Integrate displacement under excess acceleration using x = 1/2 * a * t^2.

        Parameters
        ----------
        a_difference_1d : np.ndarray
            a_driving - a_critical at nodes (m/s^2); negative values ignored.
        selected_labels_2d : np.ndarray
            2-D labels; nodes with 0 are masked (no displacement calculated).
        time_shaking_2d : np.ndarray
            2-D map of shaking duration per node (s).

        Returns
        -------
        np.ndarray
            Flattened displacement array in node order.
        """
        a_diff = a_difference_1d.reshape(self.grid.shape)
        filtered_regions = selected_labels_2d == 0
        a_diff[filtered_regions] = np.nan
        newmark_displacement = 0.5 * a_diff * (time_shaking_2d**2)
        return newmark_displacement.flatten()


if __name__ == "__main__":
    # Optional tiny smoke test (does not execute heavy operations).
    print("ShallowLandslider module loaded.")
