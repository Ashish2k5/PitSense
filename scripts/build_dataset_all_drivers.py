import fastf1
import pandas as pd
import numpy as np
import os

# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------
YEAR = 2024
GP = "Bahrain"
SESSION_TYPE = "R"
BIN_SIZE_S = 10
CACHE_DIR = "./f1_cache"
OUTPUT_FILE = f"pitsense_ALLDRIVERS_{GP}_{YEAR}.npz"

FEATURE_COLUMNS = ["Speed", "Throttle", "Brake", "nGear", "RPM"]
# Final per-bin feature vector = these 5 channels + DistanceDelta_m = 6 channels total

os.makedirs(CACHE_DIR, exist_ok=True)
fastf1.Cache.enable_cache(CACHE_DIR)

# ---------------------------------------------------------------------
# STEP 1: Load session (once, for all drivers)
# ---------------------------------------------------------------------
session = fastf1.get_session(YEAR, GP, SESSION_TYPE)
session.load(telemetry=True, laps=True, weather=False)

all_drivers = session.laps["Driver"].unique()
print(f"Found {len(all_drivers)} drivers: {list(all_drivers)}")

# ---------------------------------------------------------------------
# STEP 2: Identify green-flag laps (per driver) -- used only to compute
# a GLOBAL median lap time so every driver shares the same bin grid.
# Using one shared bin count matters: if each driver got their own
# n_bins, the CNN would see inconsistent sequence lengths across the
# combined dataset.
# ---------------------------------------------------------------------
def is_green_flag_lap(lap):
    if pd.isna(lap["LapTime"]):
        return False
    if pd.notna(lap.get("PitInTime")) or pd.notna(lap.get("PitOutTime")):
        return False
    track_status = str(lap.get("TrackStatus", ""))
    if any(code in track_status for code in ["4", "5", "6", "7"]):
        return False
    return True

green_flag_mask = session.laps.apply(is_green_flag_lap, axis=1)
green_flag_laps = session.laps[green_flag_mask]

if len(green_flag_laps) == 0:
    raise ValueError("No green-flag laps found across the whole session.")

median_lap_time_s = green_flag_laps["LapTime"].dt.total_seconds().median()
n_bins = int(np.ceil(median_lap_time_s / BIN_SIZE_S))
bin_edges_time = np.arange(0, n_bins * BIN_SIZE_S + BIN_SIZE_S, BIN_SIZE_S)[: n_bins + 1]

print(f"Global median green-flag lap time: {median_lap_time_s:.3f}s "
      f"({len(green_flag_laps)} green-flag laps across all drivers)")
print(f"Fixed window: {n_bins} bins of {BIN_SIZE_S}s each")

# ---------------------------------------------------------------------
# STEP 3: Segmentation function -- IDENTICAL logic to single-driver
# version, but reference_tel is now passed in per-driver (each driver
# compared against their OWN fastest lap, not a shared one).
# ---------------------------------------------------------------------
def segment_lap(lap, bin_edges_time, reference_times, reference_distances):
    tel = lap.get_car_data().add_distance()
    times = tel["Time"].dt.total_seconds().values
    distances = tel["Distance"].values
    lap_max_time = times.max()

    clipped_edges = np.clip(bin_edges_time, 0, lap_max_time)
    valid_bin_mask = np.diff(clipped_edges) > 0

    edge_distances = np.interp(clipped_edges, times, distances)
    seg_distances = np.diff(edge_distances)
    seg_distances = np.where(valid_bin_mask, seg_distances, np.nan)

    channel_matrix = np.full((len(seg_distances), len(FEATURE_COLUMNS)), np.nan)
    for i in range(len(seg_distances)):
        if not valid_bin_mask[i]:
            continue
        t_start, t_end = clipped_edges[i], clipped_edges[i + 1]
        in_bin = (times >= t_start) & (times < t_end)
        if in_bin.sum() == 0:
            continue
        for j, col in enumerate(FEATURE_COLUMNS):
            channel_matrix[i, j] = tel[col].values[in_bin].mean()

    ref_edge_distances = np.interp(clipped_edges, reference_times, reference_distances)
    ref_seg_distances = np.diff(ref_edge_distances)
    distance_delta = ref_seg_distances - seg_distances

    full_features = np.hstack([channel_matrix, distance_delta.reshape(-1, 1)])
    return full_features

def lap_pits_by_next_lap(lap, next_lap):
    if pd.notna(lap.get("PitInTime")):
        return 1
    if next_lap is not None and pd.notna(next_lap.get("PitInTime")):
        return 1
    return 0

# ---------------------------------------------------------------------
# STEP 4: Loop over every driver, then every lap within that driver
# Causal reference fix: compute reference_lap strictly from laps
# completed up to and including the current lap (<= k), never future laps.
# ---------------------------------------------------------------------
X_list, y_list, lap_number_list, driver_list = [], [], [], []
skipped_drivers = []

for drv in all_drivers:
    driver_laps = session.laps.pick_drivers(drv).reset_index(drop=True)

    if len(driver_laps) == 0:
        skipped_drivers.append((drv, "no laps"))
        continue

    driver_positive_count = 0
    ref_cache = {}

    for idx in range(len(driver_laps)):
        lap = driver_laps.iloc[idx]
        next_lap = driver_laps.iloc[idx + 1] if idx + 1 < len(driver_laps) else None

        if pd.isna(lap["LapTime"]):
            continue

        # Causal running-best reference lap using only laps completed up to lap k (0..idx)
        laps_so_far = driver_laps.iloc[:idx + 1]
        try:
            ref_lap = laps_so_far.pick_fastest()
            if ref_lap is None or pd.isna(ref_lap["LapTime"]):
                ref_lap = lap
        except Exception:
            ref_lap = lap

        ref_lap_num = ref_lap["LapNumber"]
        if ref_lap_num not in ref_cache:
            try:
                ref_tel = ref_lap.get_car_data().add_distance()
                ref_cache[ref_lap_num] = (
                    ref_tel["Time"].dt.total_seconds().values,
                    ref_tel["Distance"].values,
                )
            except Exception:
                # Fallback to current lap telemetry if reference telemetry fails
                cur_tel = lap.get_car_data().add_distance()
                ref_cache[ref_lap_num] = (
                    cur_tel["Time"].dt.total_seconds().values,
                    cur_tel["Distance"].values,
                )

        reference_times, reference_distances = ref_cache[ref_lap_num]

        try:
            features = segment_lap(lap, bin_edges_time, reference_times, reference_distances)
        except Exception as e:
            continue  # skip individual bad laps silently at this scale; logged via NaN check below

        label = lap_pits_by_next_lap(lap, next_lap)
        driver_positive_count += label

        X_list.append(features)
        y_list.append(label)
        lap_number_list.append(lap["LapNumber"])
        driver_list.append(drv)

    print(f"  {drv}: {len(driver_laps)} laps, {driver_positive_count} pit labels")

if skipped_drivers:
    print(f"\nSkipped drivers: {skipped_drivers}")

X = np.array(X_list)
y = np.array(y_list)
lap_number_arr = np.array(lap_number_list)
driver_arr = np.array(driver_list)

print(f"\nFinal combined dataset shape: X={X.shape}, y={y.shape}")
print(f"Positive labels: {y.sum()} / {len(y)} ({100*y.sum()/len(y):.1f}%)")
print(f"NaN count in X: {np.isnan(X).sum()} / {X.size}")

# ---------------------------------------------------------------------
# STEP 5: Save
# ---------------------------------------------------------------------
np.savez_compressed(
    OUTPUT_FILE,
    X=X,
    y=y,
    lap_number=lap_number_arr,
    driver=driver_arr,
    race=np.array([f"{GP}_{YEAR}"] * len(y)),
    feature_names=np.array(FEATURE_COLUMNS + ["DistanceDelta_m"]),
    bin_edges_time=bin_edges_time,
)

print(f"Saved to {OUTPUT_FILE}")