#!/usr/bin/env bash
# Render seeds START..END for a list of scenes x {anomaly, nominal}.
# Usage: ./run_batch.sh START END [--scenes a,b,c] [--variants anomaly,nominal] [--out DIR] [extra args for every scene]
#   --skip-existing: skip runs whose labels.json already exists (resume after a server crash)
#   --out: output root (default <repo>/out)
#   default scenes: av_dead_end,child_chase_game
#   ALL_PORTED = the 11 kit-based training labels except multi_scene (see README.md)
# Needs a running CARLA server (./CarlaUE4.sh -RenderOffScreen). Runs headless (--no-display).
set -u
ALL_PORTED="unattended_bag,bag_theft,object_drop,cyclist_bag_abandonment,cyclist_hazard,child_running_from_guardian,child_abduction,police_chase,crowd_chaos,vehicle_pedestrian_collision,abnormal_person_behavior"
START=${1:-0}
END=${2:-4}
shift $(( $# >= 2 ? 2 : $# ))
SCENES="av_dead_end,child_chase_game"
VARIANTS="anomaly,nominal"
OUT=""
SKIP=0
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --scenes) SCENES="$2"; shift 2 ;;
    --variants) VARIANTS="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --skip-existing) SKIP=1; shift ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done
[ "$SCENES" = "ALL_PORTED" ] && SCENES="$ALL_PORTED"
HERE="$(cd "$(dirname "$0")" && pwd)"
[ -z "$OUT" ] && OUT="$HERE/../out"
LOG="$OUT/batch_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$OUT"

for scene in ${SCENES//,/ }; do
  for seed in $(seq "$START" "$END"); do
    for variant in ${VARIANTS//,/ }; do
      if [ "$SKIP" = 1 ] && [ -f "$OUT/$scene/${variant}_$(printf %03d "$seed")/labels.json" ]; then
        echo "--- skip $scene $variant seed $seed (exists)" | tee -a "$LOG"; continue
      fi
      echo "=== $scene $variant seed $seed" | tee -a "$LOG"
      python3 "$HERE/$scene.py" --seed "$seed" --variant "$variant" --out "$OUT" --no-display "${EXTRA[@]}" < /dev/null \
          2>&1 | grep -vE "pkg_resources|resource_stream|pygame community|^pygame |^  frame |mpeg4|libx264" | tee -a "$LOG"
      if [ "${PIPESTATUS[0]}" -ne 0 ]; then
        echo "!!! FAILED $scene $variant seed $seed" | tee -a "$LOG"
      fi
    done
  done
done
echo "ALL_DONE -> $OUT  (log: $LOG)" | tee -a "$LOG"
