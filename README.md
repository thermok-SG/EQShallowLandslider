# **ShallowLandslider: A Landlab Component for Earthquake-Induced Landslide Simulation**

## **Overview**
`ShallowLandslider` is a _component_ designed to model the distribution of shallow landslides triggered by seismic shaking. It integrates physics-based stability calculations, probabilistic selection methods, and optional width-based recursive splitting to simulate landslide occurrence and distribution across a DEM.

This tool is intended for **geomorphologists, hazard modellers, and Earth scientists** who need reproducible, scalable landslide simulations. Its Landlab-based architecture means that it can be integrated within larger landscape evolution modelling scenarios.

---

## **Key Features**
- **Factor of Safety (FoS)** and **critical acceleration** calculations for shallow landslides.
- **Probabilistic selection** and **PGA-weighted selection** workflows.
- **Recursive width-based splitting** using KDE-informed thresholds.
- **Region property extraction** (area, slope, aspect, relief, shape metrics).

## Optional features/utilities
- **Easy DEM download from OpenTopography** using BMI-topography makes it easy to quickly test scenarios
- **Flexible soil depth assignment** (uniform, elevation-based, curvature-based, drainage-area-based) to test the effect of different soil depth distributions
- **Earthquake PGA grid** generator that can handle multiple spatial distributions to test the effect of different seismic scenarios
- **Optional multiflow runout routing** that divides each failed source node's
  soil among Quinn hill-flow branches and deposits it at their endpoints.
- **Analysis-ready outputs** with JSON provenance and summaries, region tables,
  memory-mappable rasters, and separate selected/runout footprints.

## **Installation**
### **Requirements**
- Python ≥ 3.9
- [Landlab](https://landlab.readthedocs.io/)
- NumPy, Pandas, SciPy

Create the provided environment:

```bash
conda env create -f environment.yml
conda activate shallow_landslider
```

Or install the Python dependencies into an existing environment:

```bash
pip install -r requirements.txt
```

## **Measured Data & KDE Bundle (Recommended)**
Many workflows **benefit strongly** from measured landslide data to guide *statistically based region splitting* and to compare modelled vs observed characteristics. While technically optional, this step is **highly recommended** for realistic run outcomes.

For physics-only runs, omit `split_by_width_config` or set it to `None`. The component will still compute stability, unstable regions, aspect subgroups, candidate selection, and optional displacement; it simply skips KDE-informed width splitting.

### What this provides
- A **preprocessed bundle** (a single pickle) containing:
  - `measured_data` (e.g., length/width records)
  - `measured_spatial_stats` and variants (zonal stats like elevation, slope, aspect)
  - A **bivariate KDE** (`kde_data`) over `(length_m, width_m)` with its `kde_transform` metadata
- Used by the recursive splitting workflow to split overly wide regions in a way that is consistent with observations.

### How it works
Use `pickle_or_not_to_pickle(...)` to *load an existing pickle* (fast), or *build one from CSV* the first time and cache it:

- The first build may take a few minutes depending on dataset size. Subsequent runs read the pickle in milliseconds. 

### Data requirements
- Keep the **CSV files** in version control. The `measured_data.pkl` files are derived caches and can be regenerated from the CSVs when the notebook or CLI runs.
- **CSV columns** for KDE fitting: `length_m`, `width_m`. Values must be **positive** if log-transform is enabled (default).
- If you enable grouping (`category_col`), ensure that each category has **≥ 5 samples**—sparser groups are skipped.
- The function `fit_bivariate_kde(...)` internally called by `pickle_or_not_to_pickle` uses `scipy.stats.gaussian_kde` and supports optional log-transforms and per-category bandwidths.

Recommended CSV structure:

| File | Purpose | Required columns | Common optional columns |
|---|---|---|---|
| `measuredLandslides_all.csv` | Landslide inventory used to fit length-width KDEs | `length_m`, `width_m` | `area_m2`, `ID`, `name` |
| `measuredLandslides_all_ZonalStats.csv` | Observed landslide terrain statistics used for comparison plots and filtering | `Area_m2` or `area_m2` | `Elevation_m_mean` or `Elevation_mean`, `Slope_deg_mean`, `Aspect_deg_median` |
| Region-clipped zonal stats, optional | Subregion-specific observed comparison data | `Area_m2` or `area_m2` | `Elevation_m_mean`, `Slope_deg_mean`, `Aspect_deg_median` |

### Troubleshooting
- `ValueError: Cannot log-transform ... contains values <= 0` → turn off log-transform or filter/clean your data.
- If your CSV column names differ, pass the correct `x_col`/`y_col` into `fit_bivariate_kde(...)` when you build the pickle the first time.
- Use `verbose=True` to see a concise progress log while building/loading the pickle.

## **Optional Runout**

Runout is available as an optional soil-depth update after selected landslides
have Newmark displacement values. The grid must first be routed with
`PriorityFloodFlowRouter` using `separate_hill_flow=True` and a multiple-flow
hill metric such as `hill_flow_metric="Quinn"`.

The router exposes two distinct routing systems:

- `flow_metric="D8"` may still be used for the main drainage network.
- `hill_flow_metric="Quinn"` creates the multiple-receiver proportions used by
  sediment runout. The runout component does not route sediment with the main
  D8 receiver field.

Single-receiver hill routing is rejected when runout is enabled because it
cannot divide material among branching sediment paths.

### Source and endpoint behaviour

The selected and runout footprints have related but different meanings. Runout
is trigger-independent: it receives source nodes and travel distances after the
stability and selection stages have decided which material is mobile.

- A **selected node** has `landslide__selected_labels > 0`.
- In `runout_source_mode="newmark"`, a **runout source** is a selected node
  whose finite Newmark displacement is greater than `displacement_threshold`;
  its Newmark displacement supplies the travel distance.
- In `runout_source_mode="selected"`, every unstable selected node is a runout
  source. With `runout_distance_model="prescribed"`, `runout_distance` supplies
  travel distance as a scalar, node array, node-field name, or callable. With
  `runout_distance_model="claessens"`, a deterministic distance is calculated
  per selected failure group using the Claessens et al. (2007) elevation-loss
  criterion and is shared by that group's physically unstable source nodes.
  Neither option requires shaking or a Newmark calculation.
- Every runout source independently starts its own Quinn branch tree. A node is
  not treated as one bulk source merely because it belongs to a selected
  region.
- The source's original soil column is divided among its terminated branch
  proportions and excavated exactly once.
- With `runout_deposition_model="endpoint"` (the backward-compatible default),
  material is deposited only at branch endpoints. With `"bedrock"`, material
  deposits progressively at traversed nodes and only the remainder continues.
  A routing node is never excavated merely because another path crosses it; it
  can nevertheless be excavated independently if it is also a runout source.
- A source with no valid moving path is retained rather than artificially
  excavated.
- Stopped Quinn proportions are retained as terminated branches. Per-source
  allocation is mass conserving and does not allow negative soil depth.

Runout requires `enable_runout=True` and `update_soil=True`. Newmark-source
runout additionally requires `compute_displacement=True`; selected-source
runout does not.

In the YAML CLI config, this means using `chunking.mode: never`, keeping
`flow_params.enable` and `flow_params.separate_hill_flow` true, and setting
`simulation.enable_runout` and `simulation.update_soil` to true. Set
`simulation.runout_source_mode` to `newmark` or `selected`. For selected
sources, choose `simulation.runout_distance_model: prescribed` and supply a
scalar `simulation.runout_distance`, or choose `claessens`. The implemented
distance criterion is

```text
R = fraction * (head elevation - deposition-start elevation)
L = steepest-descent distance to deposition start + R
```

Deposition starts at the first node on the reference steepest-descent path
whose local slope is below `minimum_movement_slope`. The component default
reproduces the published example values `fraction: 0.4` and
`minimum_movement_slope: 10.0`. Alternatively, set the slope to `"auto"`.
The auto rule takes `landscape_slope_percentile` (default 25) of finite,
positive core-node slopes and clips it to `landscape_slope_bounds` (default
5–30 degrees). This makes the onset terrain-responsive and reproducible, but
it is a landscape statistic rather than a calibrated material property; retain
the percentile, bounds, and resolved threshold in experiment comparisons.
If the reference path reaches the model boundary without crossing the slope
threshold, no in-domain deposition onset or `R` is inferred; the audit marks
that case and transport stops at the last reachable interior point.
The transport kernel uses the resulting group distance as a cutoff on Quinn
branches. It does not reproduce Claessens' progressive-deposition equations.
Instead, the optional `runout_deposition_model="bedrock"` adds the nonlinear
transport-length rule used by Landlab's BedrockLandslider while preserving the
chosen distance provider:

```text
f_deposit = 1 - (S / Sc)^2,  when S < Sc
f_deposit = 0,               when S >= Sc
```

Here `S` is the node's steepest valid downhill receiver gradient and `Sc` is
`runout_deposition.critical_slope` (degrees, defaulting to the internal
friction angle). The fraction is deposited from incoming material, the
remainder follows Quinn proportions, and all residual material deposits at the
distance cutoff or an internal termination. This is the discrete
BedrockLandslider transport-length fraction, without its evolving deposition
surface cap or full routing implementation (Carretier et al., 2016; Campforts
et al., 2020). Per-source and domain-wide conservation errors are checked at
runtime and written to outputs.

Claessens is the hydrologic counterpart to Newmark at the runout interface,
not at the level of mechanics. Both provide a finite distance in metres to the
same transport kernel. Newmark is a node-level dynamic displacement derived
from shaking and critical acceleration; Claessens is a deterministic,
group-level empirical reach derived from terrain and a slope threshold. For
comparisons, use total Claessens distance `erosional_path_distance +
deposition_reach` against the Newmark distance supplied to transport, while
reporting the two Claessens terms separately.

When `evolve_landscape=True`, the parent component also updates
`topographic__elevation = bedrock__elevation + soil__depth`. Before the next
event, the driver must rerun flow routing and any hydrology tied to the changed
terrain, then call `acknowledge_external_state_updated()`.

### Experimental post-failure cohesion memory

Set `failed_material_cohesion` to a value no greater than `cohesion_eff` to
track weaker material after runout. The component creates the persistent node
field `soil__failed_material_fraction`. Newly transported deposits are marked
as failed material; erosion removes the pre-existing failed fraction in
proportion to the eroded soil thickness. Effective node cohesion is then

```text
C_eff = (1 - f_failed) * C_intact + f_failed * C_failed
```

and is exposed as `soil__effective_cohesion`. Both fields persist between
events, so deposited material can remain more susceptible after hydrologic or
seismic forcing has relaxed. The default `failed_material_cohesion=None`
disables this experiment and exactly preserves scalar cohesion.

External sediment-transport components can update the same strength memory
with `update_failed_material_after_transport`. Erosion removes the local
depth-averaged mixture proportionally. The coseismic sequence uses a deposited
failed fraction of zero for SPACE, so fluvial deposition is treated as intact
sediment and dilutes previously failed material; landslide-runout deposition
continues to use a deposited failed fraction of one.

This is a depth-averaged one-layer closure, not a layered failure-plane or
strength-recovery model. The failed cohesion must be calibrated or sampled in
a sensitivity analysis. Remoulding may also alter friction, density,
permeability, and water retention; those effects are not represented here.

The latest runout diagnostics are available at `ls.results["runout"]`:

| Key | Meaning |
|---|---|
| `source_nodes` | Nodes that supplied mobile material in the latest runout step |
| `failed_nodes` | Compatibility alias for `source_nodes` |
| `paths` | Terminated multiflow paths, including their source and endpoint |
| `path_proportions` | Quinn branch weight corresponding to each path |
| `path_details` | Paths and weights grouped by initiating source |
| `source_proportion_sums` | Sum of terminated branch weights per source |
| `source_path_counts` | Number of terminated branches per source |
| `erosion` | Soil thickness removed at source nodes in the latest step |
| `deposition` | Soil thickness deposited at endpoints in the latest step |
| `soil_depth_change` | Net deposition minus erosion at every node |

## **Quick start**
```python
from components.shallow_landslider import ShallowLandslider

from utils import (
    get_topo,
    apply_soil_depth,
    pickle_or_not_to_pickle,
    calculate_terrain_attribute,
    generate_acceleration_grid,
)

from landlab.components import PriorityFloodFlowRouter

# 0. Load measured data and build the KDE cache from CSVs.
file_name_dict = {
    "file1": "input_data/nepal/measuredLandslides_all.csv",
    "file2": "input_data/nepal/measuredLandslides_all_ZonalStats.csv",
}

bundle = pickle_or_not_to_pickle(
    file_name_dict,
    pickle_path="input_data/nepal/measured_data.pkl",
    min_area=900,
    verbose=True,
)

# Access KDE for recursive split
kde_dict = {
    "kde_data": bundle["kde_data"],
    "kde_transform": bundle["kde_transform"],
}

# 1. Build a Landlab grid from the bundled DEM.
grid, z, nodata_mask = get_topo(
    buffer=0.01,
    dem_type="SRTMGL1",
    load_dem="input_data/dem/SRTMGL1_28.169999999999998_85.03_28.3_85.21000000000001.asc",
)

# 2. Initialize and run flow router
pf = PriorityFloodFlowRouter(
    grid,
    flow_metric="D8",
    separate_hill_flow=True,  # required for optional runout
    hill_flow_metric="Quinn",  # multiflow proportions split runout paths
    depression_handler="fill",
    update_hill_depressions=True,
    accumulate_flow=True,
)
pf.run_one_step()

# 3. Apply soil depth
curv = calculate_terrain_attribute(
    grid=grid,
    field_name="topographic__elevation",
    attrib="planform_curvature",
)
soil_depth = apply_soil_depth(grid, max_soil_depth=1.5, distribution="curvature")

# 4. Generate earthquake PGA grids
pga_h, pga_v = generate_acceleration_grid(grid, horizontal_max=0.6, vertical_max=0.2)

# 5. Instantiate and run the component.
ls = ShallowLandslider(
    grid,
    cohesion_eff=20e3, # Pa
    angle_int_frict=30.0,  # degrees
    submerged_soil_proportion=0.5,
    pga_h=pga_h,
    pga_v=pga_v,
    selection_method="probabilistic",  # or "pga_weighted" for seismic runs
    proportion_method="conservative",
    random_seed=5000,
    compute_displacement=True,
    time_shaking=5.0,
    displacement_threshold=0.0,
    enable_runout=True,
    update_soil=True,
    verbose=True,  # optional
    split_by_width_config={
        "kde_data": kde_dict["kde_data"],
        "kde_transform": kde_dict["kde_transform"],
        "convergence_threshold": 0.75,
        "min_region_size": 10, # minimum number of pixels a region must have to be a split candidate
        "max_iterations": 10, # max number of recursive iterations to prevent infinite loops
        "width_threshold": 1.5, # Ratio of actual width / expected width beyond which a region is flagged for splitting
    }
)

ls.run_one_step()

# 6. Access results
print(ls.results["group_properties"].head())
print(ls.results["runout"]["source_path_counts"])
```

For a faster first run, use
[`ShallowLandslider_quickstart.ipynb`](ShallowLandslider_quickstart.ipynb). It
crops the bundled DEM to a small domain, enables Quinn runout, and writes an
analysis-ready directory beneath `runs/`.

## ShallowLandslider 2.0 hydrologic foundation

The 2.0 development interface allows the established stability equations to
consume relative wetness from a live Landlab node field. This is the foundation
for simulations in which rainfall events and earthquakes act on the same
evolving landscape.

Two wetness sources are supported:

```python
# Existing fixed-wetness behavior.
ls = ShallowLandslider(
    grid,
    submerged_soil_proportion=0.4,
    wetness_source="constant",
)
```

```python
# Time-varying wetness supplied by an external hydrology model.
m = grid.add_zeros("soil__relative_wetness", at="node")
m[:] = 0.2

ls = ShallowLandslider(grid, wetness_source="field")
ls.run_one_step()

# A later storm updates the same field. ShallowLandslider rereads it.
m[:] = storm_relative_wetness
ls.run_one_step()
```

`soil__relative_wetness` is the saturated thickness divided by the potentially
unstable soil thickness, not necessarily volumetric/root-zone saturation.
Field values at core nodes must be finite and within `[0, 1]`. Field mode fails
immediately when the field is missing and never silently clips invalid values.

If PGA arguments and earthquake PGA fields are absent, PGA is now zero.
Earthquake simulations must provide shaking explicitly. The old `pga_h_max`
and `pga_v_max` fallback arguments have been removed so an omitted input cannot
create an implicit earthquake.

After stability calculation, these new diagnostics are available:

- `ls.results["relative_wetness"]`: the node values used in that evaluation;
- `ls.results["critical_relative_wetness"]`: the wetness `m_c` at which the
  unchanged ShallowLandslider factor of safety equals one;
- `ls.results["selection_weight"]`: the nodal field used to weight candidate
  selection (not necessarily a calibrated occurrence probability).

The first hydrologic stochastic selector mirrors the simple critical-threshold
ranking used by the coseismic path:

```python
ls = ShallowLandslider(
    grid,
    wetness_source="field",
    selection_method="hydrologic",
    random_seed=5000,
)
```

For each current candidate group it calculates mean critical relative wetness,
then min-max normalizes and inverts those group means, so groups requiring less
wetting receive greater weight. Every node in a group receives that common
weight before the existing stochastic weighted group sampler is applied. The
field is an uncalibrated selection weight, not an observed rainfall-event
probability.

At zero PGA, the existing equations satisfy
`a_c = g sin(slope) (FoS - 1)`. Consequently, the existing acceleration-based
instability comparison identifies static hydrologic failure when `FoS < 1`.
No second stability equation is introduced, and SINMAP does not replace the
ShallowLandslider equation.

Three interchangeable wetness couplers are available for direct comparison:

```python
from components.hydrology import create_wetness_coupler

hydrology = create_wetness_coupler(grid, "gdp", **gdp_parameters)
# or, using the same soil__relative_wetness output contract:
hydrology = create_wetness_coupler(grid, "sinmap", **sinmap_parameters)
# or transient vertical infiltration pressure:
hydrology = create_wetness_coupler(grid, "iverson", **iverson_parameters)
```

GDP evolves groundwater storage and recession through time. The SINMAP-style
option evaluates the steady-state index
`m = min((R / T) (a / sin(beta)), 1)` and therefore has no antecedent storage:
wetness changes immediately with recharge. The Iverson option evaluates the
transient one-dimensional pressure response to surface infiltration at the
modelled failure depth and converts pressure head to effective wetness with
`m = clip(psi / soil__depth, 0, 1)`. It retains storm and recession memory but
does not calculate lateral flow. All three options supply hydrology only and
continue to use the unchanged ShallowLandslider factor-of-safety, coseismic,
candidate-selection, and runout calculations.

The YAML CLI can construct and advance the same couplers before stability is
evaluated:

```yaml
hydrology:
  enabled: true
  model: iverson
  duration_seconds: 86400
  parameters:
    iverson:
      hydraulic_diffusivity: 1.0e-4
      vertical_hydraulic_conductivity: 1.0e-5
      infiltration_rate: 5.0e-6

simulation:
  trigger_mode: hydrologic  # use combined to retain earthquake forcing too
```

Hydrology-enabled CLI runs currently require `chunking.mode: never`.
Hydrologic-only mode skips PGA generation and omits coseismic acceleration,
PGA, and Newmark rasters. Combined mode saves both forcing families.
The model choice can be overridden from the command line; this also enables
hydrology and defaults to hydrologic-only forcing unless the YAML explicitly
sets `trigger_mode: combined`:

```bash
python run_landslide_model_cli.py --config ShallowLandslider_config.yaml \
  --hydrology-model iverson
```

Iverson inputs are surface infiltration, vertical saturated conductivity,
hydraulic diffusivity, initial water-table depth, and the steady background
pressure profile. Infiltration is not raw rainfall. The component retains raw
and beta-line-limited pressure-head fields; negative pressure (suction) is
omitted only when converting to ShallowLandslider's bounded wetness field.

The research narrative, equations, validation rules, implementation plan, and
current limitations are maintained together in the ShallowLandslider Research
Obsidian vault. That separate repository also contains the Nepal three-model
experiment, its executable runner, and all generated artifacts. See the
[research-notes pointer](docs/README.md) for its local location; the exact
software-facing contract is note 09 in that vault.

### Nepal DEM demonstration

The field interface can be exercised on a central crop of the bundled Nepal
SRTM DEM:

```bash
python examples/plot_nepal_hydrologic_foundation.py
```

The example uses the Nepal configuration's elevation-based soil-depth model,
zero PGA, a uniform background wetness, and a prescribed Gaussian storm
wetness footprint. It writes an eight-panel diagnostic figure to
`analysis_output/nepal_hydrologic_foundation.png` showing elevation, soil depth,
critical wetness, storm wetness, background/storm factor of safety, and unstable
masks.

The configured soil depth is a synthetic model input, not an observed Nepal
soil-thickness dataset. For core nodes, the linear elevation rule is
`h = h_max * (1 - (z - z_min) / (z_max - z_min))`: the lowest core elevation
receives `h_max` (1.5 m by default), the highest receives zero, and intermediate
elevations are linearly interpolated.

For the complete bundled DEM and the repository's standard spatial-analysis
plot, run:

```bash
python examples/plot_nepal_hydrologic_foundation.py \
  --rows 468 --cols 648 \
  --output analysis_output/nepal_hydrologic_foundation_full.png \
  --analysis-output analysis_output/nepal_terrain_analysis_full.png \
  --pipeline-output analysis_output/nepal_pipeline_stages_full.png
```

The analysis figure is produced by `analysis.plot_run_maps`, not a separate
example-specific plotter. Optional curvature and hydrologic rasters extend the
same adaptive analysis used for normal saved model runs.

The pipeline diagnostic uses `analysis.plot_pipeline_stages` to show raw
instability, connected components, hole filling, aspect splitting, KDE-informed
width splitting, and probabilistic selection. Supplying `--pipeline-output`
loads the measured Nepal length-width KDE configured in
`hpc/configs/nepal_config.yaml`; use `--disable-kde` to show the physics-only
pipeline and an explicitly skipped KDE panel.

The prescribed footprint tests the coupling interface but is not presented as
a rainfall-to-saturation model. Useful options include `--rows`, `--cols`,
`--row-offset`, `--col-offset`, `--cohesion`, `--background-wetness`,
`--storm-peak-wetness`, and `--output`; run with `--help` for the complete list.

To pass every zero-PGA storm-unstable node through the existing Quinn runout
calculation on the complete Nepal subregion, using a diagnostic 60 m mobility
distance, run:

```bash
python examples/plot_nepal_hydrologic_runout.py \
  --rows 468 --cols 648 \
  --output analysis_output/nepal_hydrologic_runout_full.png \
  --pipeline-output analysis_output/nepal_runout_pipeline_stages_full.png
```

This integration example retains aspect and measured-width KDE splitting,
uses `selection_method="all"`, verifies erosion/deposition mass balance, and
plots elevation, slope, planform curvature, wetness, stability, source,
erosion, deposition, net soil-depth change, and separate input and
post-failure soil-depth states. Profile curvature is omitted because it is not
used in this model setup. The prescribed distance is not a calibrated
rainfall-runout mobility law.

## CLI outputs and analysis (v1.2)

Validate a YAML file without loading its DEM or starting a model run:

```bash
python run_landslide_model_cli.py \
  --config ShallowLandslider_config.yaml \
  --validate-only
```

`chunking.mode` accepts `auto`, `always`, or `never`; the command-line
`--chunking` option can override it for a particular job. Curvature soil models
automatically increase an undersized tile overlap. Drainage-area soil depth and
runout require global flow-routing fields and therefore fail early if chunked
execution is selected. A non-null `simulation.custom_proportion` overrides
`proportion_method`; leave it as `null` to use the named method.

Each CLI execution writes a unique, self-describing directory beneath
`output_dir`:

```text
runs/<timestamp>_<parameter-name>/
├── manifest.json
├── parameters.json
├── summary.json
├── regions.csv
├── regions.parquet       # when pyarrow is available
├── rasters.zarr/         # when xarray/zarr are available
└── rasters/              # .npy fallback when Zarr is unavailable
```

The manifest records the complete configuration, Git revision, package
versions, grid metadata, execution mode, and an output inventory.
`parameters.json` repeats the complete configured inputs and adds resolved
component values, including the landscape-derived Claessens threshold and the
deposition critical slope in both degrees and gradient form. The summary stores
domain and maximum per-source mass-balance errors, failed-material balance, and
the active deposition rule. The region table keeps the model label as an
explicit column and includes selection status plus summary statistics from the
raster fields.

Load one run without reading its large rasters:

```python
from analysis import load_run

run = load_run("runs/<run-directory>")
selected = run["regions"].query("selected")
print(run["summary"])
```

Open raster output lazily and plot both the principal region distributions and
the spatial diagnostics:

```python
from analysis import load_run, plot_run, plot_run_maps

run = load_run("runs/<run-directory>", load_rasters=True)
plot_run(run, selected_only=True, output_path="selected_distributions.png")
plot_run_maps(run, output_path="spatial_diagnostics.png")
```

Combine all selected regions from an HPC parameter ensemble:

```python
from analysis import load_region_ensemble

regions = load_region_ensemble("runs", selected_only=True)
regions.groupby(["cohesion_eff", "soil_distribution"])["area"].describe()
```

### Parameter ensembles

[`run_landslide_ensemble.py`](run_landslide_ensemble.py) reads the optional
`ensemble` block in an ordinary model configuration, expands its Cartesian
parameter grid into member YAML files, and launches the existing CLI once per
combination. The model and ensemble therefore have one source configuration:

```bash
python run_landslide_ensemble.py \
  --config ShallowLandslider_config.yaml \
  --dry-run
```

The dry run validates the base configuration and every generated member, but
does not load the DEM or start a model. Remove `--dry-run` to execute it:

```bash
python run_landslide_ensemble.py \
  --config ShallowLandslider_config.yaml
```

The top-level `ensemble` mapping is an explicit mode marker. This is safer than
interpreting every YAML list as a sweep because normal settings such as
`chunking.tile_size`, `outputs.zarr_chunks`, and coordinate pairs are also
lists. Sweep values are keyed by dotted paths in the same model YAML:

```yaml
random_seed: 5000
output_dir: runs/soil_sensitivity

soil_params:
  cohesion_eff: 15000
  angle_int_frict: 30

ensemble:
  enabled: true
  name: soil_sensitivity
  jobs: 1
  parameters:
    soil_params.cohesion_eff: [10000, 15000, 20000]
    soil_params.angle_int_frict: [25, 30, 35]
```

This example creates nine members while keeping `random_seed: 5000` in every
member. Sweeping `random_seed` or `pga.seed` under `ensemble.parameters` is
intentionally rejected so parameter comparisons use the same stochastic
realization. A fixed explicit `pga.seed` in the model configuration is
preserved; a null `pga.seed` uses the top-level fixed seed as usual.

Use `ensemble.parameter_sets` for named, targeted scenarios that should be
crossed with the Cartesian grid without forming every combination of their
parameters:

```yaml
ensemble:
  enabled: true
  parameters:
    pga.horizontal_max: [0.1, 0.5]
  parameter_sets:
    - scenario: baseline
      soil_params.cohesion_eff: 15000
      soil_params.angle_int_frict: 30
    - scenario: susceptible_corner
      soil_params.cohesion_eff: 10000
      soil_params.angle_int_frict: 25
```

Setting `pga.vertical_to_horizontal_ratio` derives `vertical_max` after each
horizontal-PGA sweep value is applied, avoiding an unintended independent
horizontal-by-vertical Cartesian grid.

The output root contains an `ensemble_manifest.json` index and one directory per
member beneath `members/`. Each member directory keeps its generated
`config.yaml`, `run.log`, and timestamped model-run directories together. A
forced rerun therefore adds another timestamped attempt without overwriting the
member configuration or previous results. Analysis discovers run manifests
recursively, and completed members are skipped when the launcher is restarted.
Use `--force` to rerun them.

```text
runs/soil_sensitivity/
├── ensemble_manifest.json
└── members/
    └── member-0000-<digest>/
        ├── config.yaml
        ├── run.log
        └── <timestamp>_SL_<parameters>/
            ├── manifest.json
            ├── summary.json
            ├── regions.csv
            └── rasters.zarr  # or rasters/*.npy
```

Set `jobs` in the YAML or pass `--jobs N` to run members concurrently. Each
member is a separate process, so account for the memory use of a full model per
worker.

The command-line analysis wrapper recursively discovers completed run
directories beneath `--runs`. It creates these products in `--output`:

| Product | Contents |
|---|---|
| `region_ensemble.csv` | Combined selected-region table, or all candidates with `--include-candidates` |
| `distribution_summary.csv` | Count, mean, median, standard deviation, and 5th/95th percentiles by run, source, and metric |
| `<run-id>.png` | Histograms and ECDFs for region area, terrain statistics, length, and width |
| `<run-id>_maps.png` | Multi-panel spatial inputs, stability results, selected footprints, and available runout fields |
| `distribution_comparison.csv` | KS, Kuiper, and Wasserstein results; written only when measured data are supplied |
| `parameter_comparisons/<parameter>/*.png` | Controlled ECDF comparisons for each fixed combination of the other swept parameters, with measured reference curves when supplied |
| `parameter_sensitivity_<parameter>.csv` | Values, fixed controls, counts, and distribution summaries behind the controlled plots |

Ensemble parameters are detected automatically. For the bundled stability
ensemble, the ordinary analysis command creates controlled comparisons for
cohesion, friction angle, soil depth, and PGA:

```bash
python analyse_landslide_outputs.py \
  --runs runs/synthetic_stability \
  --output analysis_output/synthetic_stability \
  --jobs 4
```

`--jobs` parallelizes the independent per-run distribution plots, spatial
maps, summaries, and observed-distribution comparisons. Each worker loads one
complete raster bundle and constructs large Matplotlib figures, so choose the
worker count from both available CPUs and memory. Parameter-sensitivity plots
reuse one in-memory load of the region tables instead of rereading the full
ensemble for every swept parameter. The default remains one worker.

Use `--vary soil_params.cohesion_eff` only when you want to limit output to one
effect. The shorter `--vary cohesion_eff` is accepted when that leaf name
identifies only one swept parameter, and `--vary` can be repeated for a subset.
Each figure uses ordered ECDF curves rather than overlaid histograms, making
shifts in the whole distribution visible without hiding curves behind bars.
When measured inventory arguments are supplied, compatible panels also include
a black dashed measured ECDF so every parameter response can be judged against
the same reference distribution.
The corresponding CSV records the fixed controls for auditability. Forced
reruns with the same configuration digest are deduplicated in these sensitivity
plots, with the latest completed run retained. Non-ensemble runs have no swept
parameters and simply skip these products.

Run model-only analysis by omitting both observed arguments. Supply the measured
inventory files to overlay observed histograms and ECDFs and calculate the
comparison statistics:

```bash
python analyse_landslide_outputs.py \
  --runs runs \
  --output analysis_output \
  --observed-inventory input_data/nepal/measuredLandslides_all.csv \
  --observed-zonal-stats input_data/nepal/measuredLandslides_all_ZonalStats.csv \
  --min-observed-area 900
```

Area, slope, elevation, length, and width are compared when present. Local
relief remains model-only because it is not included in the bundled measured
inventories. The command also writes a large spatial-diagnostics figure for
each run. Depending on the available outputs, it includes elevation, soil
depth, terrain slope, PGA, factor of safety, unstable and selected cells,
Newmark displacement, erosion, deposition, net soil-depth change, and the
combined affected footprint.

When measured data are supplied, `distribution_comparison.csv` reports the
two-sample Kolmogorov–Smirnov statistic and p-value, the two-sample Kuiper
statistic and approximate p-value, and the Wasserstein distance for every
shared metric. Wasserstein distances retain each metric's displayed units.
KS is most sensitive to the largest CDF separation, whereas Kuiper adds the
largest positive and negative separations and is equally sensitive across the
CDF. Their p-values test equality of the sampled marginal distributions; they
do not measure spatial coincidence. Large inventories can produce tiny
p-values for modest differences, so inspect the ECDFs and Wasserstein magnitude
alongside them. The reported Kuiper p-value is an asymptotic approximation.

### HPC execution

Tracked Slurm launchers and production Nepal/Japan configurations live in
[`hpc/`](hpc/README.md). The HPC workflow runs the same source tree as local
jobs while keeping large inputs, run bundles, analysis products, and scheduler
logs in a separate ignored workspace. This is also the canonical home of the
coseismic-magnitude factorial submission workflow; `EQShallowLandslider_HPC`
is the linked data/output workspace, not a separate code checkout.

For an interactive workflow, open
[`ShallowLandslider_output_analysis.ipynb`](ShallowLandslider_output_analysis.ipynb).
The notebook discovers run directories, builds run and region summaries,
compares parameter groups, saves distribution plots, and loads large raster
outputs only when requested. It writes tables as both CSV and indented JSON and
separately reports:

- selected initiation nodes;
- excavated source nodes;
- deposition endpoints;
- all runout-affected nodes;
- runout-only nodes outside the selected footprint;
- selected/runout overlap and the combined affected footprint;
- terminated path counts, branch-proportion checks, mass balance, and final
  soil-depth checks.

The intended small-model workflow is:

1. Run `ShallowLandslider_quickstart.ipynb` from top to bottom.
2. Leave `RUNS_ROOT = Path("runs")` and `RUN_INDEX = -1` in the analysis
   notebook to select the newest run.
3. Run `ShallowLandslider_output_analysis.ipynb` from top to bottom.
4. Inspect the readable JSON summaries, CSV tables, and figures in
   `analysis_output/`.

As an end-to-end check, the current 80 × 80 quick-start configuration produced
490 threshold-qualified sources, 487 moving/excavated sources, and 5,616
terminated Quinn branches. All per-source branch sums were one within floating-
point tolerance, erosion equalled deposition exactly, and no final soil depth
was negative. These counts are a reproducibility snapshot for the bundled DEM
and current example parameters, not fixed model constants.

See [CHANGELOG.md](CHANGELOG.md) for scientific-output implications and a
reverse-chronological description of every commit in the repository.

## Synthetic Landlab mountain range and ensembles

The repository includes a deterministic 600 × 800 node, 30 m synthetic
mountain range at `input_data/dem/synthetic_landlab_600x800_30m.asc`. Its 24 × 18 km
footprint and 480,000 nodes are larger than both bundled subregional DEMs. It
uses a Landlab-tutorial-based landscape-evolution setup. A low-relief source
grid is evolved for 250 kyr: `PriorityFloodFlowRouter` provides D8 routing,
`SpaceLargeScaleEroder` co-evolves bedrock and sediment, and an elongated axial
uplift field produces a mountain belt with an emergent divide and multiple
drainage basins. The bundled 150 × 200 realization was cubically resampled from
120 m to the final 30 m 600 × 800 grid (`refinement_factor: 4` in its metadata);
the current default evolves 300 × 400 nodes at 60 m and resamples to 30 m
(`--refinement-factor 2`). The
adjacent JSON file records the seed, evolution parameters, relief, slopes, soil
thickness, and drainage area.

Each generation run now writes a matched terrain triplet plus provenance:

| File | Purpose |
|---|---|
| `synthetic_landlab_600x800_30m.asc` | Elevation input consumed by the model CLI |
| `synthetic_landlab_600x800_30m_soil_depth.asc` | Process-derived soil/sediment thickness paired with the elevation |
| `synthetic_landlab_600x800_30m_bedrock_elevation.asc` | Bedrock elevation satisfying surface = bedrock + soil |
| `synthetic_landlab_600x800_30m_uplift_rate.asc` | Spatial tectonic uplift-rate field used by the generator |
| `synthetic_landlab_600x800_30m_preview.png` | Headless four-panel preview of elevation, soil depth, slope, and drainage area |
| `synthetic_landlab_600x800_30m.json` | Generator settings, provenance, dimensions, relief, slope, soil, and drainage diagnostics |

Regenerate it, inspect all generator options, or request a different size or
realization with:

```bash
python generate_synthetic_topography.py --help
python generate_synthetic_topography.py
python generate_synthetic_topography.py --nrows 700 --ncols 900 --seed 42
python generate_synthetic_topography.py --uplift-pattern southern_alps \
  --uplift-background-rate 0.0001
```

To create separate SPACE-only and nonlinear weathering–creep realizations with
the same seed and geomorphic forcing:

```bash
python generate_synthetic_topography.py \
  --regolith-model space \
  --output input_data/dem/synthetic_space_600x800_30m.asc

python generate_synthetic_topography.py \
  --regolith-model weathering_taylor \
  --output input_data/dem/synthetic_weathering_taylor_600x800_30m.asc
```

The nonlinear realization retains SPACE for fluvial erosion and sediment
routing, and adds `ExponentialWeatherer` plus
`DepthDependentTaylorDiffuser` for explicit hillslope soil production and
nonlinear creep. Its weathering and transport parameters are recorded in the
JSON file and exposed by `--help`.

Use a process-derived soil layer in a landslide configuration by pairing the
two paths from the same generation run:

```yaml
dem_path: input_data/dem/synthetic_space_600x800_30m.asc
soil_params:
  distribution: raster
  soil_depth_path: input_data/dem/synthetic_space_600x800_30m_soil_depth.asc
  cohesion_eff: 15000
  angle_int_frict: 30
  submerged_soil_proportion: 0.5
```

For the nonlinear alternative, change both paths to the
`synthetic_weathering_taylor_600x800_30m` pair. The CLI checks raster shape,
spacing, finiteness, and non-negative thickness before running. Uniform,
elevation-, curvature-, drainage-area-, and composite hypotheses remain
available unchanged.

The final row and column counts must be divisible by `--refinement-factor`.
Increasing iterations, grid dimensions, or reducing the refinement factor
increases generation time. Reusing an output path replaces its ASC and JSON
products, so choose a new basename when retaining multiple realizations.

Two configurations with deliberately small optional factorial ensembles are
provided. The stability ensemble has 16 members and the runout ensemble has 9:

```bash
python run_landslide_model_cli.py --config Synthetic_stability_config.yaml
python run_landslide_ensemble.py --config Synthetic_stability_config.yaml --dry-run
python run_landslide_ensemble.py --config Synthetic_stability_config.yaml

python run_landslide_model_cli.py --config Synthetic_runout_config.yaml
python run_landslide_ensemble.py --config Synthetic_runout_config.yaml --dry-run
python run_landslide_ensemble.py --config Synthetic_runout_config.yaml
```

Runout is intentionally separated because it requires full-grid Quinn routing
and is substantially more expensive. Start with one runout member before
increasing `jobs`; simultaneous full-grid members multiply memory use.

### Analysing synthetic runs

The complete map and model-only distribution analysis works with synthetic
topography and requires no measured inventory:

```bash
python analyse_landslide_outputs.py \
  --runs runs/synthetic_stability \
  --output analysis_output/synthetic_stability
```

There are three distinct ways to use the Nepal inventory, and they should not
be given the same interpretation:

1. With `split_by_width.enabled: false`, comparing synthetic area, length, and
   width against Nepal is an external morphological benchmark. It may show
   whether outputs occupy a plausible range, but it is not validation because
   the synthetic landscape and event are not Nepal.
2. With `split_by_width.enabled: true`, the Nepal length–width KDE influences
   the modeled regions. Comparing area, length, or width back to Nepal is then a
   calibration/consistency check and is partly circular. It is still useful for
   confirming that splitting behaves as intended, but it is not independent
   evidence of predictive skill.
3. Nepal elevation and slope distributions should not be compared as if they
   validate a generic synthetic landscape. Those variables describe a specific
   real terrain. Only use them if the synthetic experiment was explicitly
   designed to reproduce Nepal topography, and state that assumption.

To show Nepal geometry as a reference without adding its terrain statistics,
pass only the inventory CSV:

```bash
python analyse_landslide_outputs.py \
  --runs runs/synthetic_stability \
  --output analysis_output/synthetic_nepal_geometry_reference \
  --observed-inventory input_data/nepal/measuredLandslides_all.csv \
  --min-observed-area 900
```

For independent validation, reserve a measured inventory that was not used to
fit the splitting KDE, or define synthetic ground-truth landslides from a known
generative experiment. Parameter-ensemble comparisons and internal checks such
as mass balance remain valid regardless of whether measured data are supplied.



## **Configuration**
You can control simulation parameters via:
- **Component arguments** (e.g., `selection_method`, `random_seed`, `verbose`, etc.).
- **YAML config files** for reproducible CLI runs (see `ShallowLandslider_config.yaml`).

### **Main Parameters**
| Parameter                | Description                                      |
|-------------------------|--------------------------------------------------|
| `cohesion_eff`         | Soil effective cohesion (Pa)                     |
| `failed_material_cohesion` | Optional cohesion of failed and redeposited material (Pa) |
| `angle_int_frict`      | Internal friction angle (degrees)               |
| `submerged_soil_proportion` | Fraction of soil saturated                   |
| `wetness_source`       | `"constant"` or live `"field"` relative wetness |
| `pga_h`, `pga_v`       | Horizontal & vertical PGA arrays                |
| `selection_method`     | `"all"`, `"probabilistic"`, `"hydrologic"`, or `"pga_weighted"` |
| `proportion_method`    | `"empirical"`, `"conservative"`, etc.           |
| `random_seed`          | For reproducibility                             |
| `compute_displacement` | Calculate Newmark displacement for selected nodes |
| `displacement_threshold` | Minimum displacement for a node to become a runout source |
| `enable_runout`        | Enable the optional multiflow runout subcomponent |
| `update_soil`          | Allow runout to update source and endpoint soil depth |
| `runout_source_mode`   | `"newmark"` or trigger-neutral `"selected"` sources |
| `runout_distance_model` | `"prescribed"` or group-level `"claessens"` distance criterion |
| `runout_distance`      | Prescribed selected-source distance provider       |
| `runout_claessens_parameters` | Fraction and minimum movement slope |
| `runout_deposition_model` | `"endpoint"` or nonlinear `"bedrock"` path deposition |
| `runout_deposition_parameters` | Critical slope for nonlinear deposition |
| `evolve_landscape`     | Enforce rerouting/hydrology refresh between events |
| `verbose`              | Print progress and info (default: False)        |

---

## **Outputs**
After `run_one_step()`, the component adds only its public output field:
- `landslide__selected_labels`

Intermediate and diagnostic arrays are exposed through `ls.results` instead
of being copied into grid fields. These include factor of safety, critical and
driving acceleration, relative wetness, critical relative wetness, the unstable
mask, each label stage, and optional Newmark displacement. This keeps large
model grids lean while retaining all diagnostics for saving and analysis.
Empirical runout additionally exposes and saves the group median and sampled
distance, log residual, failed volume, and mean relative wetness as audit
rasters; the same group-level quantities are added to the region table.

When runout is enabled, its own state-changing output fields are also present:
- `landslide__erosion` when runout is enabled
- `landslide__deposition` when runout is enabled
- `landslide__soil_depth_change` when runout is enabled
- updated `soil__depth` when runout is enabled
- `soil__failed_material_fraction` when post-failure cohesion memory is enabled
- `soil__effective_cohesion` when post-failure cohesion memory is enabled
- `ls.results["group_properties"]` (DataFrame with region metrics)
- `ls.results["runout"]` (multiflow sources, paths, proportions, and mass-change diagnostics)

The candidate-region pipeline preserves both the physical stability result and
the morphologically completed footprint. `ls.results["labels"]` contains raw
connected components of `unstable_mask`; `filled_labels` contains those same
labels after enclosed background holes are filled; and `hole_fill_mask` marks
only the cells introduced by filling. Aspect and KDE splitting operate on
`filled_labels`. Within an enclosed cavity, only background cells are filled;
nodata, closed nodes, and separate unstable-component labels are preserved.

---

## **Repository Structure**
```
ShallowLandslider/
├─ __init__.py
├─ components/
│  └─ shallow_landslider/
│     ├─ __init__.py
│     ├─ shallow_landslide_component.py # Main component
│     └─ shallow_landslide_runout.py    # Optional runout subcomponent
├─ utils/                               
│   ├─ __init__.py
│   ├─ utilities.py                     # Optional helpers (get_topo, generate_acceleration_grid, etc.)
├─ input_data/                          # Example DEMs and measured landslide data
│  ├─ dem/                              # Bundled example DEMs
│  ├─ nepal/, nz/, png/, japan/         # Example measured-landslide CSVs
├─ tests/                               # Pytest suite
├─ analysis/                            # Lazy run loading and ensemble analysis
├─ hpc/                                 # Tracked Slurm jobs and production configs
├─ generate_synthetic_topography.py     # Reproducible Landlab terrain generator
├─ run_landslide_ensemble.py            # Restartable Cartesian ensemble launcher
├─ run_landslide_model_cli.py           # YAML-driven command line runner
├─ analyse_landslide_outputs.py         # Command-line output analysis
├─ ShallowLandslider_config.yaml        # Example CLI configuration
├─ Synthetic_stability_config.yaml      # Synthetic initiation/displacement run
├─ Synthetic_runout_config.yaml         # Full-domain synthetic runout run
├─ ShallowLandslider_quickstart.ipynb   # Tutorial notebook
├─ ShallowLandslider_output_analysis.ipynb # Interactive output analysis
├─ CHANGELOG.md                         # Release, compatibility, and complete commit history
└─ README.md
```

---

## **Contributing**
1. Fork the repo and create a feature branch.
2. Follow PEP8 and use `ruff` for linting.
3. Add tests for new functionality (`pytest`).
4. Submit a pull request with a clear description.

---

## **License**
GNU GPLv3. See [LICENSE](LICENSE) for details.
