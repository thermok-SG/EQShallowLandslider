#!/usr/bin/env python3
"""Build or validate the Nepal KDE bundle before the factorial array."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--zonal-stats", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--min-area", type=float, default=900.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    for path in (args.inventory, args.zonal_stats):
        if not path.exists():
            raise FileNotFoundError(path)
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from utils.utilities import pickle_or_not_to_pickle
    import pandas as pd

    args.bundle.parent.mkdir(parents=True, exist_ok=True)
    result = pickle_or_not_to_pickle(
        {"file1": str(args.inventory), "file2": str(args.zonal_stats)},
        pickle_path=str(args.bundle),
        min_area=args.min_area,
        verbose=True,
    )
    required = {"kde_data", "kde_transform", "measured_data"}
    missing = sorted(required - set(result))
    if missing:
        raise KeyError(f"KDE bundle is missing required entries: {missing}")
    expected_inventory = pd.read_csv(args.inventory)
    expected_zonal = pd.read_csv(args.zonal_stats)
    pd.testing.assert_frame_equal(
        result["measured_data"].reset_index(drop=True),
        expected_inventory.reset_index(drop=True),
        check_dtype=False,
        check_column_type=False,
        check_index_type=False,
    )
    pd.testing.assert_frame_equal(
        result["measured_spatial_stats"].reset_index(drop=True),
        expected_zonal.reset_index(drop=True),
        check_dtype=False,
        check_column_type=False,
        check_index_type=False,
    )
    print(f"KDE bundle ready: {args.bundle.resolve()}")


if __name__ == "__main__":
    main()
