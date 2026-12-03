#!/usr/bin/env bash
# Training set (seed rules): for each of the 14 training labels, 10 anomaly clips (seeds 0-9) + 5 nominal twins
# (seeds 0-4) = 210 clips, then the 20-frame start trim, the checks and the temporal annotation file.
# Re-running resumes (clips whose labels.json exists are skipped). For the closest match to the released clips
# (per-clip exceptions included) use render_manifest.py ../manifests/train.csv instead; see docs/REPRODUCE.md.
# Needs a running CARLA server. Usage: [OUT=dir] ./run_train_set.sh     (default OUT = <repo>/dataset_train)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-$HERE/../dataset_train}"
COMMON=(--view both --frames none --out "$OUT" --skip-existing)
cd "$HERE"

# 11 ported classes + multi_scene (kit-based: site and weather follow the seed)
for scenes in ALL_PORTED multi_scene; do
  ./run_batch.sh 0 9 --scenes "$scenes" --variants anomaly "${COMMON[@]}"
  ./run_batch.sh 0 4 --scenes "$scenes" --variants nominal "${COMMON[@]}"
done

# child_chase_game / av_dead_end pick their own site: pass site + weather per seed (5 maps, 10 weathers)
CC_SITES=(town01_road1 town02_road7 town03_road3 town05_road24 town10hd_road5)
CC_W=(WetCloudyNoon ClearSunset MidRainyNoon FoggyNoon ClearNight CloudyNoon SoftRainSunset WetNoon ClearNoon HardRainSunset)
AV_SITES=(town02_road1 town01_road3 town03_road19 town04_road29 town10hd_road12)
AV_W=(ClearNoon CloudySunset WetNoon FoggyMorning ClearNight SoftRainNoon ClearSunset MidRainyNoon CloudyNoon WetSunset)
for scene in child_chase_game av_dead_end; do
  for seed in $(seq 0 9); do
    for variant in anomaly nominal; do
      [ "$variant" = nominal ] && [ "$seed" -gt 4 ] && continue
      if [ "$scene" = child_chase_game ]; then site=${CC_SITES[$((seed % 5))]}; w=${CC_W[$seed]};
      else site=${AV_SITES[$((seed % 5))]}; w=${AV_W[$seed]}; fi
      [ -f "$OUT/$scene/${variant}_$(printf %03d "$seed")/labels.json" ] && { echo "--- skip $scene $variant $seed"; continue; }
      echo "=== $scene $variant seed $seed $site $w"
      python3 "$HERE/$scene.py" --seed "$seed" --variant "$variant" --site "$site" --weather "$w" \
          --view both --frames none --out "$OUT" --no-display < /dev/null 2>&1 \
          | grep -vE "pkg_resources|resource_stream|pygame community|^pygame |^  frame |mpeg4|libx264"
      [ "${PIPESTATUS[0]}" -ne 0 ] && echo "!!! FAILED $scene $variant seed $seed"
    done
  done
done
python3 trim_start.py "$OUT" | tail -1
python3 cctv_check.py "$OUT" -v
python3 stuck_check.py "$OUT"
python3 make_annotations.py "$OUT" "$OUT/temporal_annotation_train.txt"
echo "TRAIN_SET_DONE -> $OUT"
