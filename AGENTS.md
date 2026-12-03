# Instructions for coding agents (Codex, Claude Code, Cursor, ...)

This repo renders synthetic video-anomaly clips with the CARLA 0.9.16 simulator for the SENSE-VAD dataset. Each
scene script renders an **anomaly** clip and its **nominal twin** (same seed, people, places and timing; the
unusual thing doesn't happen), each with a dashcam video (`ego`), a pole-camera video (`cctv`) and `labels.json`
(per-frame anomaly labels, actor tracks, camera parameters). The repo has code and docs only: no videos, no CARLA.

## First steps in a new session
1. Read `README.md` (labels, layout) and this file.
2. Check the environment; if anything is missing, follow `docs/SETUP.md` and tell the user what you installed:
   ```bash
   echo $CARLA_ROOT && ls $CARLA_ROOT/CarlaUE4.sh      # CARLA 0.9.16 install
   python3 -c "import carla, numpy, cv2, shapely, networkx; print(carla.__file__)"
   which ffmpeg ffprobe
   pgrep -l CarlaUE4                                   # server running?
   ```
3. Start the server if it isn't running (background; wait until `python3 scenes/list_options.py` connects):
   `cd $CARLA_ROOT && ./CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=2000 &`
4. Smoke test (`docs/SETUP.md` section 4) before any long job.

## Tasks and where to read
| The user wants to... | Read, then follow |
|---|---|
| reproduce the train / test sets | `docs/REPRODUCE.md` (`scenes/render_manifest.py` or `run_train_set.sh` / `run_test_set.sh`) |
| render clips of existing labels with other seeds | `docs/HOW_TO_CREATE_SCENES.md` sections 8-9, `scenes/run_batch.sh` |
| create a new anomaly scene (label) | `docs/workflows/new_scene.md` |
| fix specific clips | `docs/workflows/fix_clip.md` |
| add sensors, ground truth, other cameras, lighting, weather, sites, replays | `docs/CUSTOMIZE.md` |
| make Cosmos-Transfer inputs (photoreal restyling) | `docs/COSMOS.md` |
**New clips vs released clips.** A plain scene command (`python3 bag_theft.py --seed 3 ...`) uses the *current*
defaults. To match a released clip, use its manifest row (`render_manifest.py ... --only <label>/<variant>_NNN`):
some released clips need extra flags, e.g. every released unattended_bag clip except train anomaly_003 used
`--drop-earlier 0`, and 58 train clips used `--cctv-mode legacy` (full list in `docs/REPRODUCE.md`).

Always also read `docs/LESSONS.md` before changing scene code: it lists the CARLA 0.9.16 limits and the problems
already solved (stuck walkers, frozen people, props in hands, car-walker contact, dark night clips).

## Hard rules
- **One render at a time** per CARLA server (synchronous mode). Run long jobs in the background and report
  progress about every 20 minutes. Use `< /dev/null` for python calls inside shell loops.
- **Test before batches:** render tests into a scratch folder (`--out <scratch>`), show the user the numbers and
  frames, and render into `dataset_*` folders only after they agree.
- **Re-render only what was asked.** Report other clips with the same problem and ask before touching them. Back up
  a clip folder before overwriting it and say where.
- **Never run `trim_start.py` on a folder a render is writing into.**
- **Reproducibility:** never add, remove or reorder random draws in an existing scene (override values after the
  draw); keep `SEED_NAME` when renaming a scene; don't change `kit.SITE_ORDER`, a class's `WEATHERS`, the
  `LABELS` order in `run_test_set.sh` or `multi_scene.POOL` unless the user asks (they decide which clip a seed
  gives). New behaviour goes behind an option whose default keeps existing clips identical, or say clearly which
  future renders change.
- **Extras stay optional:** everything in `scenes/extras.py` must leave a render unchanged when its flags are not
  given.
- **Verify with evidence:** `stuck_check.py`, `cctv_check.py`, `view_check.py`, and frames extracted with ffmpeg
  that you actually look at. Report numbers plainly, including what failed.
  - `stuck_check.py <root>` and `cctv_check.py <root> -v` take an output root (the folder holding `<label>/`);
    both exit with an error if they find no clips. `cctv_check.py` is a field-of-view test (event inside the
    image, in front of the camera); it does **not** detect occlusion, so look at frames too.
  - `view_check.py --list <labels.json>` prints a clip's tracked roles; then `view_check.py <role> <labels.json>`
    for the main anomaly actor (e.g. `thief`, `bag`, `walker`, `child`). Good: >= ~20 m ahead, <= ~35 deg,
    >= 4 s in view. On a miss, see `docs/workflows/fix_clip.md`.
  - Frames: indices in `labels.json` and the annotation files are those of the trimmed video. Extract frame N with
    `ffmpeg -v error -y -i <clip>/ego/video.mp4 -vf "select=eq(n\,N)" -vsync 0 <scratch>/f_N.png`.
- **Git:** commit only when asked; never commit videos, frames, sensor data, datasets or recorder logs
  (`.gitignore` covers them).

## Scene conventions (details in docs/HOW_TO_CREATE_SCENES.md)
- Scenes subclass `kit.Scene` and end with `kit.run(Class)`; `kit.run` handles CLI, site and weather from the seed,
  ego car, traffic, cameras, recording and labels. `av_dead_end.py` and `child_chase_game.py` are older standalone
  scripts with their own loop.
- All randomness in `randomize()` from `self.rng`, same order for both variants; only `update()` branches on
  `self.anomaly`. Positions in the site frame `(a, d)`.
- Ego speed near events is 2/3 of cruise (no long stops). Pedestrians stay on the sidewalk except in scenes about
  the street (child_chase_game, vehicle_pedestrian_collision, bike_collision).
- CARLA 0.9.16 has no animals, no ragdoll and no walker bone control: use `PropOnHand`, `Lower`, `Carry`, `Fall`.

## What is not possible here
Exact pixel reproduction of the released clips (see `docs/REPRODUCE.md`); new 3D assets (animals, custom props)
without building CARLA from source; textured custom roads from OpenDRIVE files.
