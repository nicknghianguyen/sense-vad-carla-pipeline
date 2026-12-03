#!/usr/bin/env bash
# Test set (seed rules): per label 3 anomaly + 1 nominal clip on seeds 10-14, unseen in training (0-9 / 0-4).
# 14 training labels + 2 test-only labels (person_being_carried, bike_collision: open-set types) = 64 clips.
# Label k gets anomaly seeds 10+((k+j) % 5), j = 0..2, so the 5 maps (map = seed % 5) rotate across labels; its
# nominal is the twin of its first anomaly seed. Then the 20-frame start trim, the checks and the annotation file.
# Re-running resumes (existing clips skipped). Needs a running CARLA server.
# Usage: [OUT=dir] ./run_test_set.sh     (default OUT = <repo>/dataset_test)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-$HERE/../dataset_test}"
cd "$HERE"
LABELS=(abnormal_person_behavior av_dead_end bag_theft child_chase_game child_running_from_guardian crowd_chaos
        cyclist_bag_abandonment cyclist_hazard multi_scene object_drop child_abduction police_chase
        unattended_bag vehicle_pedestrian_collision
        person_being_carried bike_collision)   # test-only labels (open set), not in training
# child_chase_game / av_dead_end pick their own site: site by seed % 5 (as in run_new_dataset.sh), weather by seed % 10
CC_SITES=(town01_road1 town02_road7 town03_road3 town05_road24 town10hd_road5)
CC_W=(WetCloudyNoon ClearSunset MidRainyNoon FoggyNoon ClearNight CloudyNoon SoftRainSunset WetNoon ClearNoon HardRainSunset)
AV_SITES=(town02_road1 town01_road3 town03_road19 town04_road29 town10hd_road12)
AV_W=(ClearNoon CloudySunset WetNoon FoggyMorning ClearNight SoftRainNoon ClearSunset MidRainyNoon CloudyNoon WetSunset)
FILTER="pkg_resources|resource_stream|pygame community|^pygame |^  frame |mpeg4|libx264"
for k in "${!LABELS[@]}"; do
  scene=${LABELS[$k]}
  seeds=($((10 + (k % 5))) $((10 + ((k + 1) % 5))) $((10 + ((k + 2) % 5))))
  for job in "anomaly ${seeds[0]}" "anomaly ${seeds[1]}" "anomaly ${seeds[2]}" "nominal ${seeds[0]}"; do
    set -- $job; variant=$1; seed=$2
    [ -f "$OUT/$scene/${variant}_$(printf %03d "$seed")/labels.json" ] && { echo "--- skip $scene $variant $seed"; continue; }
    extra=()
    if [ "$scene" = child_chase_game ]; then extra=(--site "${CC_SITES[$((seed % 5))]}" --weather "${CC_W[$((seed % 10))]}");
    elif [ "$scene" = av_dead_end ]; then extra=(--site "${AV_SITES[$((seed % 5))]}" --weather "${AV_W[$((seed % 10))]}");
    elif [ "$scene" = person_being_carried ]; then   # its seeds 11 / 14 drew night presets: day weather instead
      case $seed in 11) extra=(--weather CloudyNoon);; 14) extra=(--weather ClearNoon);; 12) extra=(--weather WetNoon);; esac;
    elif [ "$scene" = bike_collision ]; then   # seed 10 drew night, seed 11 strong sun glare
      case $seed in 10|11) extra=(--weather CloudyNoon);; esac; fi
    echo "=== $scene $variant seed $seed ${extra[*]}"
    python3 "$HERE/$scene.py" --seed "$seed" --variant "$variant" --view both --frames none --out "$OUT" \
        --no-display "${extra[@]}" < /dev/null 2>&1 | grep -vE "$FILTER"
    [ "${PIPESTATUS[0]}" -ne 0 ] && echo "!!! FAILED $scene $variant seed $seed"
  done
done
python3 trim_start.py "$OUT" | tail -1
python3 cctv_check.py "$OUT" -v
python3 stuck_check.py "$OUT"
python3 make_annotations.py "$OUT" "$OUT/temporal_annotation_test.txt"
echo "TEST_SET_DONE -> $OUT"
