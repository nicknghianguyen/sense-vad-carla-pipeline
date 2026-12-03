# Workflow: create a new anomaly scene (a new label)

Input: a scene name and what the anomaly is. Work in `scenes/`. The CARLA server must be running
([SETUP.md](../SETUP.md)). Follow the steps in order.

## 1. Pin down the spec
Ask at most 2 questions, only if essential. Write down, and show the user in 4-6 lines:
- `NAME` (snake_case; it becomes the label and the output folder);
- the anomaly story and the **nominal twin** (same people, same places, same timing, the ordinary version);
- where it happens (sidewalk / street / crossing), the people and props;
- the **key moment** (when the anomaly first becomes visible) and when the label ends.

Check that it doesn't duplicate an existing label (the table in [README.md](../../README.md)). Check that CARLA has
what it needs: `python3 list_options.py --blueprints` (walkers, props, vehicles). CARLA 0.9.16 has no animals and
no ragdoll or bone control (see [LESSONS.md](../LESSONS.md)).

## 2. Read
- [HOW_TO_CREATE_SCENES.md](../HOW_TO_CREATE_SCENES.md): concepts, the Scene class, the toolkit and the pitfalls,
  at least.
- `scenes/scene_template.py`.
- The 1-2 existing scenes closest to what you need (the guide lists which file shows which technique).
- [LESSONS.md](../LESSONS.md): the problems already solved (stuck walkers, frozen people, props in hands, ...).

## 3. Write `scenes/<NAME>.py`
Copy `scene_template.py` and adapt it. Non-negotiables:
- **Randomness and variants:** all random values in `randomize()` from `self.rng`, in the same order for both
  variants; only `update()` branches on `self.anomaly`.
- **Positions:** in the site frame `(a, d)`, inside `site.walk_w` unless `ALLOW_STREET = True`.
- **Before the trigger:** nobody stands frozen (`kit.Idler` / `kit.Fidget`).
- **`key()` and `cctv_focus()`:** `key()` returns the real time and place of the key moment; `cctv_focus()`
  covers the whole event.
- **Labels:** `mark_start(i)` at the key moment; `mark_end(i)` only if the anomaly really ends before the clip.
- **CARLA 0.9.16 limits:** no WalkerBoneControl or ragdoll, `get_bones()` is static: use `PropOnHand`, `Lower`,
  `Carry`, `Fall`.
- **Cars:** any car you drive brakes for walkers and never makes physics contact with a physics-off walker.
- **Shared code:** don't change other scenes. If `kit.py` needs something new, add it behind a default that keeps
  existing scenes identical.
- A docstring with the story (both variants), the label definition and run commands.

## 4. Test in a scratch folder (never in a dataset folder)
```bash
S=/tmp/newscene                                     # any scratch folder
python3 <NAME>.py --seed 0 --preview --out $S       # stills every 2 s: quick look first
for seed in 0 1 2 3 4; do for v in anomaly nominal; do
  python3 <NAME>.py --seed $seed --variant $v --view both --frames none --no-display --out $S < /dev/null
done; done
```
Seeds 0-4 cover the 5 sites (site = seed % 5). Run long loops in the background. One render at a time.

## 5. Check, and look at the results
- `python3 stuck_check.py $S` and `python3 cctv_check.py $S -v` (CCTV should see 100 % of the first 8 s).
- `python3 view_check.py <role> $S/<NAME>/anomaly_*/labels.json` (`--list` shows the roles): the event should start
  **>= ~20 m ahead, within ~35 deg**, and stay **>= 4 s in the dashcam view**.
- Every anomaly's `ego_route_trigger_s` in labels.json must be positive (negative = the walk-up is too long and the
  ego arrives too early).
- Extract frames at the key moment and +2 s from both views and **look at them**. Confirm the event is visible,
  not hidden behind a pole, tree or wall, not too dark, and that the nominal clip shows no anomaly:
  ```bash
  ffmpeg -v error -y -ss <seconds> -i $S/<NAME>/anomaly_000/ego/video.mp4 -frames:v 1 -vf scale=640:-1 $S/k.jpg
  ```
  Video time of frame i = i / 20 s (untrimmed scratch renders).
- Fix and re-test until the checks pass on all 5 sites. Show the user a short table (seed, site, anomaly frames,
  view_check numbers, CCTV %, stuck flags) and the frames you looked at.

## 6. Only after the user approves: add it to the datasets
1. **Register:** add it to `ALL_PORTED` in `scenes/run_batch.sh` (training label) and/or to `LABELS` in
   `scenes/run_test_set.sh` (append at the end, so the other labels keep their seeds). Add it to `POOL` in
   `multi_scene.py` only if asked (that changes future multi_scene renders).
2. **Render** (background; progress updates about every 20 min):
   ```bash
   ./run_batch.sh 0 9 --scenes <NAME> --variants anomaly --view both --frames none --out ../dataset_train --skip-existing
   ./run_batch.sh 0 4 --scenes <NAME> --variants nominal --view both --frames none --out ../dataset_train --skip-existing
   OUT=../dataset_test ./run_test_set.sh      # renders only what is missing
   ```
3. **Trim** after the renders have finished: `python3 trim_start.py ../dataset_train` (and test).
4. **Check:** `stuck_check.py`, `cctv_check.py`, `view_check.py` on the new clips; look at a sample.
5. **Annotations:** `python3 make_annotations.py ../dataset_train ../dataset_train/temporal_annotation_train.txt`
   (and test); diff against the old file: only the new label's lines may be added.
6. **Manifests:** append one row per new clip to `manifests/train.csv` / `test.csv` (label, variant, seed, site and
   weather from its labels.json; frame counts after trimming).
7. **Docs:** add the scene to the label table in `README.md`.

## Report
What the scene does, its options (scene CLI flags, `meta()` fields), the test numbers, what failed and how it was
fixed, and which files changed. Don't commit unless asked.
