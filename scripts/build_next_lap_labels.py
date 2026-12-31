"""Rebuild pure next-lap pit-stop labels (y_v2_pure_next_lap.npy).

The multi-driver extraction script (scripts/build_dataset_all_drivers.py) saves
v1 "this lap or next lap" labels inside data/pitsense_ALLDRIVERS_Bahrain_2024.npz
(84 positives across 43 pit events: 41 standard two-window pairs + HUL lap 1
with no prior lap + SAR lap 9 whose in-lap 10 was excluded as NaT).

The benchmark scripts in src/ evaluate on v2 "pure next-lap" labels (42 positives),
where label = 1 strictly on the pre-pit lap immediately before a pit-in lap.
This script deterministically reconstructs data/y_v2_pure_next_lap.npy from:
  - data/pitsense_ALLDRIVERS_Bahrain_2024.npz (driver and lap_number arrays)
  - experiments/pit_event_reconciliation.csv (verified pit-event mapping)

Usage:
    python scripts/build_next_lap_labels.py
"""

import os
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NPZ_PATH = os.path.join(PROJECT_ROOT, "data", "pitsense_ALLDRIVERS_Bahrain_2024.npz")
RECON_PATH = os.path.join(PROJECT_ROOT, "experiments", "pit_event_reconciliation.csv")
OUT_PATH = os.path.join(PROJECT_ROOT, "data", "y_v2_pure_next_lap.npy")


def build_pure_next_lap_labels(npz_path=NPZ_PATH, recon_path=RECON_PATH):
    data = np.load(npz_path, allow_pickle=True)
    drivers = data["driver"]
    lap_numbers = data["lap_number"]
    y_v1 = data["y"]

    recon = pd.read_csv(recon_path)
    positive_rows = recon.loc[recon["PosWindows_v2_PrimaryPureNext"] == 1]
    pre_pit_pairs = {
        (str(row["Driver"]), float(row["PrePitLap"]))
        for _, row in positive_rows.iterrows()
    }

    y_v2 = np.array(
        [
            1 if (str(drivers[i]), float(lap_numbers[i])) in pre_pit_pairs else 0
            for i in range(len(drivers))
        ],
        dtype=np.int64,
    )

    # Sanity checks against v1 labels and expected counts
    assert y_v2.shape == y_v1.shape, f"Shape mismatch: {y_v2.shape} vs {y_v1.shape}"
    assert np.all((y_v2 == 1) <= (y_v1 == 1)), "Every v2 positive must also be a v1 positive."
    assert int(y_v2.sum()) == len(pre_pit_pairs), (
        f"Expected {len(pre_pit_pairs)} v2 positives, matched {int(y_v2.sum())}."
    )
    return y_v2


def main():
    existing = np.load(OUT_PATH) if os.path.exists(OUT_PATH) else None
    y_v2 = build_pure_next_lap_labels()

    if existing is not None:
        exact_match = np.array_equal(y_v2, existing)
        print(f"Matches existing {os.path.relpath(OUT_PATH, PROJECT_ROOT)}: {exact_match}")
        if not exact_match:
            raise ValueError("Rebuilt labels differ from existing y_v2_pure_next_lap.npy!")

    np.save(OUT_PATH, y_v2)
    print(
        f"Saved {os.path.relpath(OUT_PATH, PROJECT_ROOT)} "
        f"(shape={y_v2.shape}, dtype={y_v2.dtype}, positives={int(y_v2.sum())}/{len(y_v2)})"
    )


if __name__ == "__main__":
    main()
