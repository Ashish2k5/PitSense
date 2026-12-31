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
DRIVER = "VER"
BIN_SIZE_S = 10
CACHE_DIR = "./f1_cache"
OUTPUT_FILE = f"pitsense_{DRIVER}_{GP}_{YEAR}.npz"

FEATURE_COLUMNS = ["Speed", "Throttle", "Brake", "nGear", "RPM"]
# Final per-bin feature vector = these 5 channels + DistanceDelta_m = 6 channels total

os.makedirs(CACHE_DIR, exist_ok=True)
fastf1.Cache.enable_cache(CACHE_DIR)

# ---------------------------------------------------------------------
# STEP 1: Load session
# ---------------------------------------------------------------------
session = fastf1.get_session(YEAR, GP, SESSION_TYPE)
session.load(telemetry=True, laps=True, weather=False)

driver_laps = session.laps.pick_drivers(DRIVER).reset_index(drop=True)

# ---------------------------------------------------------------------
# STEP 2: Identify green-flag laps (exclude SC/VSC/pit in/out laps)
# used ONLY to compute the median lap time for fixed bin count.
# Pit laps themselves are NOT excluded from the final dataset --
# we need them to build labels.
# ---------------------------------------------------------------------
def is_green_flag_lap(lap):
    if pd.isna(lap["LapTime"]):
        return False
    if pd.notna(lap.get("PitInTime")) or pd.notna(lap.get("PitOutTime")):
        return False
    track_status = str(lap.get("TrackStatus", ""))
    if any(code in track_status for code in ["4", "5", "6", "7"]):  # SC/VSC/red/yellow codes
        return False
    return True

green_flag_mask = driver_laps.apply(is_green_flag_lap, axis=1)
green_flag_laps = driver_laps[green_flag_mask]

if len(green_flag_laps) == 0:
    raise ValueError("No green-flag laps found for this driver/session -- cannot compute median lap time.")

median_lap_time_s = green_flag_laps["LapTime"].dt.total_seconds().median()
n_bins = int(np.ceil(median_lap_time_s / BIN_SIZE_S))
bin_edges_time = np.arange(0, n_bins * BIN_SIZE_S + BIN_SIZE_S, BIN_SIZE_S)[: n_bins + 1]

print(f"Median green-flag lap time: {median_lap_time_s:.3f}s "
      f"({len(green_flag_laps)} green-flag laps used)")
print(f"Fixed window: {n_bins} bins of {BIN_SIZE_S}s each "
      f"(covers {n_bins * BIN_SIZE_S}s; laps longer than this are truncated, "
      f"laps shorter are NaN-padded at the tail)")

# ---------------------------------------------------------------------
# STEP 3: Segmentation function -- pulls all 5 telemetry channels +
# computes DistanceDelta_m vs each lap's own reference (fastest lap),
# with the NaN-masking fix applied to distance (not just speed).
# ---------------------------------------------------------------------
reference_lap = driver_laps.pick_fastest()
reference_tel = reference_lap.get_car_data().add_distance()
reference_times = reference_tel["Time"].dt.total_seconds().values
reference_distances = reference_tel["Distance"].values

def segment_lap(lap, bin_edges_time):
    tel = lap.get_car_data().add_distance()
    times = tel["Time"].dt.total_seconds().values
    distances = tel["Distance"].values
    lap_max_time = times.max()

    clipped_edges = np.clip(bin_edges_time, 0, lap_max_time)
    valid_bin_mask = np.diff(clipped_edges) > 0  # bins fully past lap end -> False

    # --- distance & channel features per bin (mean value in bin) ---
    edge_distances = np.interp(clipped_edges, times, distances)
    seg_distances = np.diff(edge_distances)
    seg_distances = np.where(valid_bin_mask, seg_distances, np.nan)  # <-- the fix

    bin_centers_time = (clipped_edges[:-1] + clipped_edges[1:]) / 2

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

    # --- reference distance delta (own-lap vs session fastest lap, same time axis) ---
    ref_edge_distances = np.interp(clipped_edges, reference_times, reference_distances)
    ref_seg_distances = np.diff(ref_edge_distances)
    distance_delta = ref_seg_distances - seg_distances  # positive = this lap lagging

    full_features = np.hstack([channel_matrix, distance_delta.reshape(-1, 1)])
    return full_features  # shape (n_bins, 6)

# ---------------------------------------------------------------------
# STEP 4: Build "pits before end of next lap" label per lap.
# label = 1 if a pit stop occurs on THIS lap OR on the very next lap.
# This is deliberately NOT a fixed-seconds window -- it scales with
# lap length by construction, and maps directly to a strategist's
# actionable question: "do I need to prep the box for the upcoming lap?"
# ---------------------------------------------------------------------
def lap_pits_by_next_lap(lap, next_lap):
    if pd.notna(lap.get("PitInTime")):
        return 1
    if next_lap is not None and pd.notna(next_lap.get("PitInTime")):
        return 1
    return 0

# ---------------------------------------------------------------------
# STEP 5: Loop over every lap, build X and y
# ---------------------------------------------------------------------
X_list, y_list, lap_number_list, driver_list = [], [], [], []

for idx in range(len(driver_laps)):
    lap = driver_laps.iloc[idx]
    next_lap = driver_laps.iloc[idx + 1] if idx + 1 < len(driver_laps) else None

    if pd.isna(lap["LapTime"]):  # unrecorded/incomplete lap, skip
        continue

    try:
        features = segment_lap(lap, bin_edges_time)
    except Exception as e:
        print(f"Skipping lap {lap['LapNumber']}: {e}")
        continue

    label = lap_pits_by_next_lap(lap, next_lap)

    X_list.append(features)
    y_list.append(label)
    lap_number_list.append(lap["LapNumber"])
    driver_list.append(DRIVER)

X = np.array(X_list)          # shape (num_laps, n_bins, 6)
y = np.array(y_list)          # shape (num_laps,)
lap_number_arr = np.array(lap_number_list)
driver_arr = np.array(driver_list)

print(f"\nFinal dataset shape: X={X.shape}, y={y.shape}")
print(f"Positive labels (pits this lap or next lap): {y.sum()} / {len(y)}")

# ---------------------------------------------------------------------
# STEP 6: Save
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
