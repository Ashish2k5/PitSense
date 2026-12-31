import fastf1
import pandas as pd
import numpy as np
import json
import os

# ---------------------------------------------------------------------
# CONFIG - same session as singlesegment.py, so T_max matches the
# laps you're actually going to compare against it.
# ---------------------------------------------------------------------
YEAR = 2024
GP = "Bahrain"
SESSION_TYPE = "R"
CACHE_DIR = "./f1_cache"
LOOKUP_FILE = "tmax_lookup.json"   # shared across all circuits

# ---------------------------------------------------------------------
# STEP 1: Load session
# ---------------------------------------------------------------------
os.makedirs(CACHE_DIR, exist_ok=True)
fastf1.Cache.enable_cache(CACHE_DIR)

session = fastf1.get_session(YEAR, GP, SESSION_TYPE)
session.load(telemetry=True, laps=True, weather=False)

print(f"Loaded {YEAR} {GP} {SESSION_TYPE} session.")

circuit_key = f"{GP}_{YEAR}_{SESSION_TYPE}"

# ---------------------------------------------------------------------
# STEP 2: Filter to green-flag laps, field-wide (all drivers)
#
# TrackStatus is a per-lap string of status codes active during that
# lap (can be multiple, e.g. "12" if status changed mid-lap). '1' is
# green. Requiring TrackStatus == '1' exactly excludes laps that were
# even partially under SC/VSC/red/yellow.
#
# Also drop:
#   - in/out laps (PitInTime / PitOutTime not null) - these aren't
#     representative racing laps regardless of flag status.
#   - laps with no recorded LapTime (incomplete/invalid laps).
# ---------------------------------------------------------------------
all_laps = session.laps

green_mask = all_laps["TrackStatus"] == "1"
no_pit_mask = all_laps["PitInTime"].isna() & all_laps["PitOutTime"].isna()
valid_time_mask = all_laps["LapTime"].notna()

green_laps = all_laps[green_mask & no_pit_mask & valid_time_mask]

print(f"Total laps in session: {len(all_laps)}")
print(f"Green-flag, non-pit, valid-time laps: {len(green_laps)}")

if len(green_laps) == 0:
    raise ValueError(
        "No qualifying green-flag laps found - check TrackStatus filter "
        "or session data before trusting any T_max computed here."
    )

# ---------------------------------------------------------------------
# STEP 3: Compute T_max from telemetry, not from the LapTime column.
#
# T_max = max end-of-lap timestamp across ALL qualifying laps' own
# telemetry streams (get_car_data()), field-wide. This keeps T_max
# consistent with the same interpolation source singlesegment.py will
# bin against, rather than a metadata field that could disagree with
# what the telemetry stream actually contains.
# ---------------------------------------------------------------------
lap_durations = []
failed_laps = []

for idx, lap in green_laps.iterrows():
    try:
        tel = lap.get_car_data()
        if tel.empty:
            failed_laps.append((lap["Driver"], lap["LapNumber"]))
            continue
        duration = tel["Time"].dt.total_seconds().max()
        lap_durations.append({
            "Driver": lap["Driver"],
            "LapNumber": lap["LapNumber"],
            "Duration_s": duration,
        })
    except Exception as e:
        failed_laps.append((lap["Driver"], lap["LapNumber"]))
        print(f"  Skipped {lap['Driver']} Lap {lap['LapNumber']}: {e}")

if failed_laps:
    print(f"\n{len(failed_laps)} laps skipped due to missing/bad telemetry: {failed_laps}")

if not lap_durations:
    raise ValueError(
        "No lap durations could be computed from telemetry - "
        "T_max cannot be trusted, do not proceed to singlesegment.py."
    )

durations_df = pd.DataFrame(lap_durations)
t_max_row = durations_df.loc[durations_df["Duration_s"].idxmax()]
t_max = float(t_max_row["Duration_s"])

print(f"\nT_max (slowest green-flag lap, field-wide): {t_max:.3f}s")
print(f"  Set by: {t_max_row['Driver']} Lap {int(t_max_row['LapNumber'])}")

# ---------------------------------------------------------------------
# STEP 4: Write/update shared lookup file
# ---------------------------------------------------------------------
if os.path.exists(LOOKUP_FILE):
    with open(LOOKUP_FILE, "r") as f:
        lookup = json.load(f)
else:
    lookup = {}

lookup[circuit_key] = {
    "t_max_s": t_max,
    "set_by_driver": t_max_row["Driver"],
    "set_by_lap": int(t_max_row["LapNumber"]),
    "n_green_laps_considered": len(lap_durations),
    "n_laps_skipped": len(failed_laps),
}

with open(LOOKUP_FILE, "w") as f:
    json.dump(lookup, f, indent=2)

print(f"\nSaved T_max for '{circuit_key}' to {LOOKUP_FILE}")
