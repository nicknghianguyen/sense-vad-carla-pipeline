# Reproducing the SENSE-VAD synthetic train and test sets

## What "reproduce" means here
The released clips were rendered over several passes while the code was still being fixed; some clips were kept
from earlier code on purpose. So the current code renders **the same labels, seeds, sites, weathers and settings**,
and in most clips the same events, but:
- **CARLA re-renders are close, not bit-identical**, even with the same code: walker positions can differ by a few
  centimetres and a frame or two, and video re-encoding adds pixel noise.
- **Server state matters.** The same clip rendered twice right after a fresh map load gave identical tracks
  (0.00 m); the same command on a server that had run other jobs (replays, light and layer changes) matched until
  a walker collision late in the chase, then drifted up to 12 m. For the closest match, restart the server (or
  load another town first) before a reproduction batch.
- **Some released clips came from older code** (rows with a `note` in the manifests; list below). For those the
  current code gives a cleaner but different version of the event (timing, impact, spacing).

The temporal annotation files of the released clips are in `annotations/` for comparison.
The public SENSE-VAD release reorganises the dashcam (`ego`) videos into its own flat layout and also contains
real-world videos; neither step is part of this repo.

## The two sets
| Set | Labels | Clips per label | Seeds | Total |
|---|---|---|---|---|
| Train | 14 | 10 anomaly + 5 nominal twins | anomaly 0-9, nominal 0-4 | 210 |
| Test | 14 + 2 test-only (`person_being_carried`, `bike_collision`) | 3 anomaly + 1 nominal twin | 10-14 (rotated per label) | 64 |

Training labels: abnormal_person_behavior, av_dead_end, bag_theft, child_abduction, child_chase_game,
child_running_from_guardian, crowd_chaos, cyclist_bag_abandonment, cyclist_hazard, multi_scene, object_drop,
police_chase, unattended_bag, vehicle_pedestrian_collision.

**Test seed rotation** (`scenes/run_test_set.sh`): label number k in the script's `LABELS` list gets anomaly seeds
`10 + ((k + j) % 5)` for j = 0, 1, 2; its nominal clip is the twin of the first. Since the site is `seed % 5`, the
5 sites rotate across labels. Append new labels at the end of `LABELS` so the others keep their seeds.

## Sites and weathers (all derived from the seed)
- **Kit scenes** (everything except av_dead_end and child_chase_game): site = `kit.SITE_ORDER[seed % 5]` =
  town10hd_road5, town01_road1, town02_road7, town03_road3, town05_road24. Weather = the class's own
  `WEATHERS[seed]` for seeds 0-4; for seeds 5+, a preset drawn from `random.Random("<SEED_NAME>:weather:<seed>")`.
  The event side and mirroring come from the seed too.
- **child_chase_game / av_dead_end** pick a site and weather themselves unless given. The datasets always passed
  them explicitly (site by `seed % 5`, weather from fixed lists by seed); see the arrays in `run_train_set.sh` and
  `run_test_set.sh`. Passing them matters: letting these two scripts draw the weather themselves uses one extra
  random draw and changes the rest of the clip.
- Every clip: `--view both --frames none`, `--sim-dt 0.039` at 20 fps (1.28x slow motion), 1280x720, 90 deg
  dashcam, CCTV aimed automatically at the event (`--cctv-mode auto`), then the first 20 frames trimmed.

## Path A: the manifests (closest to the released clips)
`manifests/train.csv` and `manifests/test.csv` have one row per released clip: label, variant, seed, site, weather,
extra flags, released frame count and anomaly interval (after trimming), trims, and a note.
```bash
cd scenes
python3 render_manifest.py ../manifests/train.csv --out ../dataset_train      # ~9 h; resumable
python3 render_manifest.py ../manifests/test.csv  --out ../dataset_test       # ~3 h
python3 render_manifest.py ../manifests/train.csv --dry-run | head            # see the commands
python3 render_manifest.py ../manifests/test.csv --out /tmp/t --only bag_theft/anomaly_012   # one clip
```
After rendering it runs `trim_start.py`, `trim_end.py` (one clip) and `make_annotations.py`.

## Path B: the seed rules
```bash
cd scenes
./run_train_set.sh            # OUT=../dataset_train by default; renders, trims, checks, writes annotations
./run_test_set.sh             # OUT=../dataset_test
```
Same seeds, sites and weathers as the manifests except the per-clip exceptions below.

## Per-clip exceptions (already in the manifests)
| Clip(s) | Flags | Why |
|---|---|---|
| train: all of abnormal_person_behavior (except anomaly_009), crowd_chaos, object_drop, multi_scene (except anomaly_004) - 58 clips | `--cctv-mode legacy` | Rendered before the CCTV was aimed at the event; kept |
| train abnormal_person_behavior/anomaly_009 | `--weather WetCloudyNoon` | The seed's night preset was too dark |
| train vehicle_pedestrian_collision/anomaly_005 | `--cctv-back 10` | Impact was cut off at the image edge |
| unattended_bag: every clip except train anomaly_003 | `--drop-earlier 0` | Old bag-drop timing (the default is now 2 s earlier) |
| test unattended_bag/anomaly_014 | `--weather WetCloudyNoon --drop-earlier 0` | Too dark |
| test child_running_from_guardian/anomaly_014 | `--weather CloudyNoon` | Too dark (its nominal twin kept ClearNight) |
| test person_being_carried 011 / 014 | `--weather CloudyNoon` / `ClearNoon` | The seeds drew night presets |
| test bike_collision 010 (both variants) / 011 | `--weather CloudyNoon` | Night / strong sun glare |
| train multi_scene/nominal_000 | `trim_end.py --frames 40` | The only end trim |

## Released clips that came from older code (manifest `note` column)
The current code renders these differently and no flag restores the old behaviour:
- **cyclist_bag_abandonment:** all except train 003/005/008 and test 013 used the older drop timing (train
  nominal_003 is therefore out of step with its anomaly twin in the release).
- **vehicle_pedestrian_collision:** all except train anomaly 001/005 used the older impact model.
- **child_chase_game:** train anomaly 000-003 and 006-009 and all test anomalies predate the kerb step-up and
  stopped-ego fixes; train nominal 002-004 predate the scripted stroll.
- **multi_scene:** all except train anomaly_004 predate the minimum spacing between components.
- **av_dead_end:** all except test anomaly_013 predate walker braking and the collision sensors.
- `child_abduction` was earlier called `person_being_carried` (renamed twice); its code keeps
  `SEED_NAME = 'person_being_carried'` so its random draws are unchanged. The current `person_being_carried.py`
  is a different, test-only scene (two people carrying a third).

## Output layout and formats
```
dataset_train/<label>/<variant>_NNN/
  ego/video.mp4        dashcam, H.264, 20 fps, 1280x720
  cctv/video.mp4       pole camera
  labels.json          per-frame labels, tracks, cameras, timing, site, weather, seed
dataset_train/temporal_annotation_train.txt
```
- `labels.json`: `anomaly_start_frame` / `anomaly_end_frame` (null for nominal), `frame_labels` (0/1 per frame),
  `tracks` (`[role, x, y, z, speed]` per tracked actor per frame for kit scenes; `track_columns` for the two
  standalone scenes), `cameras` (intrinsics `K`, `world_to_camera`), `seed`, `site`, `weather`, `fps`, `sim_dt`,
  `trim_start_frames`, plus scene-specific fields. All frame indices are after the trim.
- Temporal annotations (`make_annotations.py`), one line per video, UCF-Crime style:
  ```
  bag_theft/anomaly_003/ego/video.mp4 bag_theft 301 862 -1 -1
  bag_theft/nominal_003/cctv/video.mp4 Normal -1 -1 -1 -1
  ```
  0-based frames of the trimmed video, end inclusive; a multi_scene clip can have two intervals.

## Checking a reproduced set
```bash
cd scenes
python3 stuck_check.py ../dataset_train          # nobody stuck / lifted / frozen before the trigger
python3 cctv_check.py ../dataset_train -v        # share of the anomaly inside the CCTV field of view (not occlusion)
diff <(cut -d' ' -f1,2 ../annotations/temporal_annotation_train.txt) <(cut -d' ' -f1,2 ../dataset_train/temporal_annotation_train.txt)
```
Then compare the intervals per clip with `annotations/` or the manifest's `anomaly_start` / `anomaly_end`: most
clips should be within a few frames; the noted clips can differ more.
