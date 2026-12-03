# SENSE-VAD synthetic video pipeline (CARLA 0.9.16)

Code and instructions to render the synthetic part of the SENSE-VAD video anomaly detection dataset with the
CARLA simulator, and to make more clips like it. Every scene renders an **anomaly** clip and a **nominal twin**
(same seed, people, places and timing; the unusual thing doesn't happen). Each clip has:
- `ego/video.mp4`: a dashcam on a car that drives past the event (1280x720, 20 fps);
- `cctv/video.mp4`: a fixed pole camera aimed at the event;
- `labels.json`: per-frame anomaly labels, actor tracks, camera intrinsics/extrinsics, site, weather, seed.

Videos and the simulator are not in this repo. Rendering needs a CARLA 0.9.16 install and an NVIDIA GPU.

**Using a coding agent?** Point it at this folder; it starts from [AGENTS.md](AGENTS.md) (Claude Code reads it via
`CLAUDE.md`).

## Quick start
```bash
export CARLA_ROOT=~/CARLA_0.9.16                       # CARLA 0.9.16 prebuilt (docs/SETUP.md)
pip install -r requirements.txt && sudo apt install ffmpeg
cd $CARLA_ROOT && ./CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=2000 &
cd <this repo>/scenes
python3 bag_theft.py --seed 0 --variant anomaly                       # live dashcam window (ESC quits)
python3 bag_theft.py --seed 0 --variant nominal --view both --frames none --no-display   # -> ../out/bag_theft/nominal_000/
```

| I want to... | Go to |
|---|---|
| install everything | [docs/SETUP.md](docs/SETUP.md) |
| reproduce the train (210 clips) and test (64 clips) sets | [docs/REPRODUCE.md](docs/REPRODUCE.md) |
| write a new anomaly scene | [docs/HOW_TO_CREATE_SCENES.md](docs/HOW_TO_CREATE_SCENES.md), [docs/workflows/new_scene.md](docs/workflows/new_scene.md) |
| fix a clip | [docs/workflows/fix_clip.md](docs/workflows/fix_clip.md) |
| add sensors (LiDAR, depth, segmentation, optical flow, ...), 2D boxes, cameras, lighting, weather, sites, replays | [docs/CUSTOMIZE.md](docs/CUSTOMIZE.md) |
| make Cosmos-Transfer inputs | [docs/COSMOS.md](docs/COSMOS.md) |
| know why things are done this way | [docs/LESSONS.md](docs/LESSONS.md) |

## Labels
| Script (`scenes/`) | Anomaly | Nominal twin |
|---|---|---|
| `unattended_bag.py` | a bag is set down, the owner walks away | same walk and pause, keeps the bag |
| `bag_theft.py` | a thief sprints, snatches a bag, the victim chases | a second walker overtakes |
| `object_drop.py` | stacked boxes tumble and are left behind | boxes carried through |
| `cyclist_bag_abandonment.py` | a cyclist leaves a bag at the kerb | same stop, bag stays |
| `cyclist_hazard.py` | an oncoming cyclist weaves and swerves into the road | rides straight |
| `child_running_from_guardian.py` | a child bolts (sidewalk or street), the parent chases | they walk together |
| `child_abduction.py` | an adult grabs a child and runs, the guardian chases | the adult walks past |
| `police_chase.py` | a suspect sprints and cuts across, two police officers chase | the three walk |
| `crowd_chaos.py` | talking groups scatter in panic | groups keep talking |
| `vehicle_pedestrian_collision.py` | an oncoming car hits a crossing pedestrian, who falls | the car yields |
| `abnormal_person_behavior.py` | a person staggers and collapses, bystanders gather | normal walk |
| `child_chase_game.py` | two children play tag, darting between sidewalk and street | they chat and walk off |
| `av_dead_end.py` | a stream of automated cars enters a closed street and gridlocks | the fleet drives past |
| `multi_scene.py` | 2-3 of the kit labels above in one clip | their nominal twins |
| `person_being_carried.py` (test only) | two people carry a third horizontally | the three stop to chat |
| `bike_collision.py` (test only) | a cyclist hits a pedestrian, or a car rear-ends a cyclist | they yield / follow |

Seeds 0-4 cover five sites in Town10HD, Town01, Town02, Town03 and Town05 (site = seed % 5), each with its own
weather; any seed works.

## Layout
```
AGENTS.md, CLAUDE.md      instructions for coding agents
scenes/                   all code (run scripts from here)
  kit.py                  choreography toolkit + scene runner (Scene class, sites, ego car, walkers, props)
  scene_utils.py          CLI, sync session, cameras, recording, weather, labels, background traffic
  extras.py               optional sensors / boxes / lighting / layers / recorder (off by default)
  <label>.py              one script per label; scene_template.py = the example to copy
  run_batch.sh, run_train_set.sh, run_test_set.sh, render_manifest.py     batch rendering
  trim_start.py, trim_end.py, make_annotations.py                         post-processing
  stuck_check.py, cctv_check.py, view_check.py, ...                       quality checks
  list_options.py, site_scan.py, boxes_to_coco.py, replay_render.py, cosmos_prep.py, xodr_gen.py   tools
rigs/                     example sensor rigs (JSON)
manifests/                one row per released clip (seed, site, weather, flags, frames)
annotations/              temporal annotations of the released clips, for comparison
docs/                     setup, reproduction, scene guide, customization, lessons, workflows
```

## Common options (every scene)
`--seed N`, `--variant anomaly|nominal`, `--view ego|cctv|both`, `--weather <preset>`, `--site <name>`,
`--out DIR`, `--frames jpg|png|none`, `--no-display`, `--preview` (stills only), `--sim-dt` (0.039 = the dataset's
1.28x slow motion at `--fps 20`), `--width/--height/--fov`, `--cctv-*` (pole camera placement),
`--headlights`, `--ego-model`, `--bg-walkers/--bg-vehicles`. Run any script with `--help`; the full table is in
[docs/HOW_TO_CREATE_SCENES.md](docs/HOW_TO_CREATE_SCENES.md) section 8, the extras in [docs/CUSTOMIZE.md](docs/CUSTOMIZE.md).

## Requirements
Ubuntu 22.04, NVIDIA GPU with Vulkan, CARLA 0.9.16 prebuilt, Python 3.10, `requirements.txt`, ffmpeg.
