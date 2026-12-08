#!/usr/bin/env python3
"""Download the eastern Gorkha SRTMGL1 DEM from OpenTopography."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import requests


ENDPOINT = "https://portal.opentopography.org/API/globaldem"
BOUNDS = {"south": 27.81, "north": 27.95, "west": 85.81, "east": 85.99}
DEFAULT_NAME = "SRTMGL1_27.81_85.81_27.95_85.99.asc"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("hpc/workspace/input_data/dem") / DEFAULT_NAME,
    )
    parser.add_argument(
        "--api-key-environment",
        default="OPENTOPO_API_KEY",
        help="Environment variable holding the OpenTopography API key",
    )
    return parser.parse_args()


def _validate_ascii(path: Path) -> dict[str, float]:
    header: dict[str, float] = {}
    with path.open(encoding="ascii") as stream:
        for _ in range(8):
            parts = stream.readline().split()
            if len(parts) != 2:
                continue
            try:
                header[parts[0].lower()] = float(parts[1])
            except ValueError:
                continue
    required = {"ncols", "nrows", "cellsize"}
    if not required <= set(header):
        raise ValueError(f"OpenTopography response lacks an AAIGrid header: {header}")
    if header["ncols"] <= 0 or header["nrows"] <= 0:
        raise ValueError(f"Invalid raster shape: {header}")
    if not 0.0002 < header["cellsize"] < 0.0004:
        raise ValueError(f"Unexpected SRTMGL1 cell size: {header['cellsize']}")
    return header


def main() -> None:
    args = _parse_args()
    api_key = os.environ.get(args.api_key_environment)
    if not api_key:
        raise RuntimeError(
            f"Set {args.api_key_environment} to a personal OpenTopography API key."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    params = {
        "demtype": "SRTMGL1",
        **BOUNDS,
        "outputFormat": "AAIGrid",
        "API_Key": api_key,
    }
    with requests.get(ENDPOINT, params=params, stream=True, timeout=300) as response:
        response.raise_for_status()
        with tempfile.NamedTemporaryFile(
            dir=args.output.parent, prefix=f".{args.output.name}.", delete=False
        ) as stream:
            temporary = Path(stream.name)
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                stream.write(chunk)
    try:
        header = _validate_ascii(temporary)
        project_root = Path(__file__).resolve().parents[1]
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        from utils.utilities import get_topo

        grid, elevation, nodata = get_topo(
            buffer=0.0,
            dem_type="SRTMGL1",
            load_dem=str(temporary),
            grid_spacing=30.0,
        )
        expected_shape = (int(header["nrows"]), int(header["ncols"]))
        if grid.shape != expected_shape or elevation.size != grid.number_of_nodes:
            raise ValueError(
                f"get_topo returned {grid.shape}, expected {expected_shape}"
            )
        temporary.replace(args.output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Downloaded {args.output.resolve()}")
    print(
        f"Grid: {int(header['nrows'])} rows x {int(header['ncols'])} columns; "
        f"cellsize={header['cellsize']} degrees"
    )
    print(f"get_topo validation: {int(nodata.sum())} nodata nodes")


if __name__ == "__main__":
    main()
