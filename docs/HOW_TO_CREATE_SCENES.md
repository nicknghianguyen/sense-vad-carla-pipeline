# How to create new anomaly scenes (CARLA 0.9.16)

This guide is for someone who did not write this code and wants to add new scenes to the SENSE-VAD synthetic
dataset. It covers setup, the ideas behind the code, every setting, the output format, the checks, and a ready-made
prompt for asking an AI assistant to write a scene for you.

All paths are relative to `scenes/` unless they start with `<repo>/` or `$CARLA_ROOT/`.
The working example you copy is **`scene_template.py`**.

**Contents**
1. [What a scene is](#1-what-a-scene-is)
2. [Setup and first run](#2-setup-and-first-run)
3. [Files in this folder](#3-files-in-this-folder)
4. [Key concepts](#4-key-concepts)
5. [Create a new scene, step by step](#5-create-a-new-scene-step-by-step)
6. [The Scene class: attributes and methods](#6-the-scene-class-attributes-and-methods)
7. [Toolkit (kit.py) reference](#7-toolkit-kitpy-reference)
8. [All command-line parameters](#8-all-command-line-parameters)
9. [Sites, weathers and timing](#9-sites-weathers-and-timing)
10. [Output: videos and labels.json](#10-output-videos-and-labelsjson)
11. [Post-processing, checks and annotations](#11-post-processing-checks-and-annotations)
12. [Adding a scene to the dataset](#12-adding-a-scene-to-the-dataset)
13. [Rules and pitfalls (learned the hard way)](#13-rules-and-pitfalls-learned-the-hard-way)
14. [Prompt for an AI assistant](#14-prompt-for-an-ai-assistant)
15. [Troubleshooting](#15-troubleshooting)

---

## 1. What a scene is

A scene is one Python script that renders short driving clips for video anomaly detection.

- **Two variants per seed:**
  - the **anomaly** clip, where something unusual happens (a bag is abandoned, a child is grabbed, a car hits a
    pedestrian);
  - its **nominal twin**: same place, people, weather, speeds, timing and ego-car path, but the unusual thing
    doesn't happen.

  A model trained on the pair learns the event itself, not the background.
- **Two cameras per clip:**
  - `ego`: a dashcam on a car (the "ego") that drives past the event;
  - `cctv`: a fixed pole camera aimed automatically at the event area.
- **One `labels.json` per clip:** which frames are anomalous, plus tracks of every actor, camera parameters,
  site, weather, and so on.

A scene built on the toolkit only describes **who is there and what they do**. `kit.run()` does everything else:
CLI, site and weather from the seed, ego car, background traffic and pedestrians, cameras, recording and labels.

---

## 2. Setup and first run

**Requirements** (the versions this was built and tested with):
- Ubuntu 22.04;
- CARLA **0.9.16** prebuilt (UE 4.26) anywhere, with `CARLA_ROOT` pointing at it;
- Python 3.10 with `requirements.txt` (the `carla` 0.9.16 package, `numpy`, `opencv-python`, `pygame` for the live
  window, `networkx` and `shapely` for CARLA's navigation agents), and `ffmpeg` on the PATH.
  `scene_utils.py` adds `$CARLA_ROOT/PythonAPI/carla` to the path itself, for the BasicAgent navigation code.
Full instructions: [SETUP.md](SETUP.md).

**1. Start the CARLA server** in its own terminal. Keep it running; scenes connect to it:
```bash
cd $CARLA_ROOT
./CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=2000
pgrep -l CarlaUE4                 # check it is running
```
Without `-RenderOffScreen` you also get the spectator window.

**2. Run the example scene:**
```bash
cd <repo>/scenes
python3 scene_template.py --seed 0 --variant anomaly                 # live dashcam window; ESC quits cleanly
python3 scene_template.py --seed 0 --variant nominal --view both --frames none --no-display
python3 scene_template.py --seed 0 --preview                         # a still every 2 s, fast
```
Output goes to `<repo>/out/scene_template/<variant>_<seed>/` (change it with `--out`).

**3. Run an existing scene the same way**, e.g. `python3 unattended_bag.py --seed 3 --view both`.

---

## 3. Files in this folder

| File | What it is |
|---|---|
| `scene_template.py` | **Start here.** A working, commented example scene (a person follows a pedestrian) to copy. |
| `kit.py` | The toolkit: `Scene` base class, `run()`, site frame, ego car, walking/prop/fall/bike helpers. |
| `scene_utils.py` | Low-level infrastructure: CLI base options, sync session, cameras, recording, weather presets, labels, background traffic. |
| `unattended_bag.py` … `abnormal_person_behavior.py` | The kit-based scenes (table in the repo `README.md`); good examples of every technique. |
| `person_being_carried.py`, `bike_collision.py` | Kit-based test-only labels (open-set types). |
| `child_abduction.py` | Example of a renamed scene (`SEED_NAME` keeps its old random draws). |
| `multi_scene.py` | Combines 2–3 kit scenes in one clip. |
| `child_chase_game.py`, `av_dead_end.py` | Older **standalone** scripts (no kit). Use them only as references for road games and multi-car traffic. |
| `run_batch.sh` | Render many seeds × scenes × variants headless. |
| `run_train_set.sh`, `run_test_set.sh` | Build the train / test sets from the seed rules. |
| `render_manifest.py` | Render clips listed in `manifests/*.csv` (the released clips, exceptions included). |
| `extras.py` | Optional extras for every scene: sensor rigs, camera attributes, weather values, lights, map layers, 2D boxes, recorder logs ([CUSTOMIZE.md](CUSTOMIZE.md)). |
| `list_options.py`, `site_scan.py` | What the server offers; candidate street sites in a town. |
| `boxes_to_coco.py`, `replay_render.py` | boxes.json → COCO; re-render a recorded clip with other sensors. |
| `cosmos_prep.py` | Cosmos-Transfer2.5 inputs from a `--control-cams` render ([COSMOS.md](COSMOS.md)). |
| `trim_start.py`, `trim_end.py` | Cut frames off the start / end of rendered clips and shift the labels. |
| `make_annotations.py` | Build the UCF-Crime-style temporal annotation `.txt` for a dataset folder. |
| `stuck_check.py`, `cctv_check.py`, `view_check.py`, `multi_check.py`, `bike_check.py`, `swerve_check.py` | Quality checks that read `labels.json`. |
| `../docs/LESSONS.md` | Why things are the way they are: CARLA limits, solved bugs, per-scene notes. |

---

## 4. Key concepts

### 4.1 Seeds and the nominal twin
- **Same seed, same draws:**
  - every random number comes from `self.rng`, seeded by `"<NAME>:<seed>"`;
  - the scene draws them all in `randomize()`, before any actor exists, in the same order for both variants;
  - so both variants get identical people, positions, speeds and timing.
- **The only branch** is `if self.anomaly:` inside `update()`.
- **Overriding a drawn value:** override it *after* drawing it (as `--stalk-gap` does in the template). Never skip
  a draw, or every later draw shifts and the twin stops matching the anomaly clip.

### 4.2 Sites and the site frame `(a, d)`
Events happen on one of 5 tested road stretches (sites, §9). Inside a scene you never use world x/y directly; you use
the **site frame** `self.site`:

```
            ego drives this way  ──►   (+a, the "axis")
  ─────────────────────────────────────────────────────  far kerb
                 road  (d > 0, metres into the street)
  ═════════════════════════════════════════════════════  kerb  (d = 0)
     sidewalk  (d < 0)        ● a = 0 (site centre)
  ─────────────────────────────────────────────────────  building side (d ≈ -walk_w)
```
- `site.at(a, d)` turns a site point into a world `carla.Location`. `site.along(loc)` and `site.kerb_dist(loc)` go
  back the other way.
- `a` is metres along the road from the site centre; + is the ego's driving direction.
- `d` is metres from the kerb: negative is on the sidewalk, positive is in the street.
- **Layouts:** the same scene code runs on the near sidewalk (`side='right'`), on the far sidewalk (`'left'`), and
  **mirrored** (the `a` axis reversed, so people who walked toward the ego now walk away from it).
  - `Scene.LAYOUTS` lists which of these a scene allows.
  - Seeds cycle through them.
  - Write your scene in the plain frame and it works in all of them.
- **`site.walk_w`** is the clear walkway depth from the kerb. Behind it are café tables, planters, fences and walls.
  Keep people inside it: `d >= -(walk_w - 0.25)`.

### 4.3 Trigger, key moment and the ego car
- **Ego speed:** the ego drives the site road at 18–24 km/h. Near the event it slows to 2/3 of that and then keeps
  rolling past (no long stops).
- **`key()`** returns `(t, a)`: the anomaly's key moment happens `t` simulated seconds after the **trigger**, at
  along-position `a`.
- **Timing:** kit fires the trigger so that the ego is `VIEW_GAP` = 25 m before that spot at that moment. The
  event is then well inside the dashcam view.
- **Before the trigger**, `update()` gets `t = None`. Keep people busy with `Idler` / `Fidget`, not standing frozen.
- **Clip end:** the clip ends `AFTER` simulated seconds after the trigger.
- **`key()` must be honest.** If the real key moment happens later than `key()` says, the ego drives past before it
  happens. That was a real bug in cyclist_bag_abandonment.

### 4.4 Time and frames
- One tick = one video frame = `--sim-dt` simulated seconds. The default is 0.039 s at 20 fps, so the video plays
  1.28× slower than real time.
- Count durations in ticks with `self.ctx.ticks(seconds)`, never with `time.sleep`.
- `i` (frame index) and `t` (ticks since the trigger) are what `update()` receives.

### 4.5 The CCTV camera
- **Auto placement (`--cctv-mode auto`):** the pole camera goes on the opposite side of the road and backs off until
  the rectangle returned by `cctv_focus()` fits in 85 % of the view.
- **Your job:** return the area where the anomaly actually plays out, including where people run to or fall.
- **If an object blocks the view** (a tree, a pole), re-render with a different `--cctv-back` or `--cctv-yaw`.

---

## 5. Create a new scene, step by step

1. **Pick the idea** and write a story for both variants in 2–3 lines each. The nominal twin must use the same
   people and positions.
2. **Copy the template:**
   ```bash
   cp scene_template.py loitering.py
   ```
   Rename the class, then set `NAME = CATEGORY = 'loitering'`, `DESCRIPTION`, `WEATHERS` (5 presets for seeds 0–4)
   and `AFTER`. `NAME` is also the output folder and the label name.
3. **`randomize()`**: draw every random value (positions in `(a, d)`, speeds, durations, blueprints via
   `kit.pick_walkers`).
4. **`setup()`**: spawn actors with `kit.spawn_walker` / `kit.spawn_prop` at `self.site.at(a, d)`.
   - Fill `self.tracked` with `(role, actor)` pairs.
   - Create `Idler` / `Fidget` objects for the pre-trigger time.
5. **`update(i, t)`**: a small state machine (`self.phase`).
   - Wait while `t is None`, then run the timeline.
   - Call `self.mark_start(i)` when the anomaly becomes visible, and `self.mark_end(i)` if it ends before the clip
     does.
6. **`key()`**: return when and where the anomaly's key moment happens, computed from the drawn values.
7. **`cctv_focus()`**: return `(a_lo, a_hi, d_lo, d_hi)` covering the whole event.
8. **Optional extras:** `meta()` (extra label fields), `add_args()` (scene options), `hazards()` (what the ego
   brakes for), `ALLOW_STREET = True` (if people must enter the road).
9. **Test fast:** `--preview`, then one full headless run of each variant into a scratch folder:
   ```bash
   python3 loitering.py --seed 0 --variant anomaly --view both --frames none --no-display --out /tmp/try
   python3 loitering.py --seed 0 --variant nominal --view both --frames none --no-display --out /tmp/try
   ```
10. **Check**, using the tools in §11:
    - watch both videos;
    - run `stuck_check.py` and `cctv_check.py` on the scratch folder;
    - confirm the anomaly frames in `labels.json` match what you see.
11. **Try all 5 sites** (seeds 0–4) and a mirrored / far-side layout. Then batch-render (§12).

---

## 6. The Scene class: attributes and methods

**Class attributes** (defaults in `kit.Scene`):

| Attribute | Default | Meaning |
|---|---|---|
| `NAME`, `CATEGORY` | – | Output folder and label name; `CATEGORY` goes into labels.json. `NAME` seeds the RNG. |
| `SEED_NAME` | = `NAME` | Optional: the key used for the random draws. Set it to the old name when renaming a scene, so re-renders still match the existing clips. |
| `DESCRIPTION` | `{'anomaly': '', 'nominal': ''}` | One sentence per variant, written into labels.json. |
| `WEATHERS` | 5 presets | Weather for seeds 0–4 (`WEATHERS[seed % 5]`). Seeds ≥ 5 get another preset, drawn per seed. |
| `AFTER` | 30.0 | Clip length after the trigger (simulated s). |
| `VIEW_GAP` | 25.0 | Ego distance before the key spot at the key moment (m). |
| `LAYOUTS` | 4 layouts | `(side, mirrored)` options cycled per seed. Use `[('right', False), ('left', False)]` if your scene places traffic by OpenDRIVE s (can't be mirrored). |
| `S_MID` | (26, 34) | Range for the site centre along the road (m from the road start). |
| `KEEP_OUT` | 12.0 | No background walkers spawn within this radius of the site (m). |
| `ONCOMING` | 4 | Autopilot cars placed in the oncoming lane (0 when the event is on the far side). |
| `CLEAR_OPP_LANE` | False | True: no background car spawns in the oncoming lane (your scene drives its own car there). |
| `ALLOW_STREET` | False | True: scripted people may walk into the road (the sidewalk guard is off). |
| `STOP_BACK`, `HOLD`, `TRIGGER_DIST` | – | Legacy (phase 1). Kept for compatibility; you don't need to set them. |
| `CCTV_FROM` | `'lo'` | CCTV placed before the area's near end (`'lo'`) or beyond its far end looking back (`'hi'`). |

**Methods you write:**

| Method | Required | What it does |
|---|---|---|
| `randomize(self)` | yes | Draw all random values (`self.rng`). No actors yet. |
| `setup(self)` | yes | Spawn actors; set `self.tracked`. |
| `update(self, i, t)` | yes | Called every tick. `t` is None before the trigger. Return a status string. |
| `key(self)` | yes | `(seconds after trigger, a)` of the key moment. |
| `cctv_focus(self)` | recommended | `(a_lo, a_hi, d_lo, d_hi)` area for the CCTV. The default is ±8 m around `key()`'s spot, on the sidewalk. |
| `meta(self)` | optional | Dict of extra labels.json fields. |
| `hazards(self)` | optional | Actors the ego brakes for when they are in its lane (default: all tracked). |
| `add_args(ap)` (staticmethod) | optional | Add scene-specific CLI options; read them as `self.ctx.args.<name>`. |
| `after_s(self)` | optional | Override `AFTER` dynamically (used by multi_scene). |

**Things available inside a scene:**

| Name | What it is |
|---|---|
| `self.site` | Site frame (§4.2); may be mirrored. |
| `self.rng` | The seeded `random.Random`. |
| `self.anomaly` | True for the anomaly variant. |
| `self.kerb` | `KerbHelper`: lets walkers step up high kerbs. |
| `self.ego` | The `EgoCar`, set by `run()` after `setup()`. |
| `self.ctx` | Context: `ctx.world`, `ctx.cmap`, `ctx.sess`, `ctx.args`, `ctx.fps`, `ctx.ticks(s)`, `ctx.weather_p`. |
| `self.mark_start(i)`, `self.mark_end(i)` | Set the anomaly label's first and last frame. Only the first call of each counts; nominal runs ignore them. |
| `self.go(w, sign, d, speed)` | Walk along the (curved) sidewalk line `d`. `sign` -1 = toward the ego, +1 = away. |

---

## 7. Toolkit (kit.py) reference

**Spawning**

| Helper | Use |
|---|---|
| `kit.pick_walkers(ctx, 'adult' or 'child', n, exclude=())` | n distinct walker blueprints by age. `kit.POLICE_IDS` has the 2 police skins. |
| `kit.spawn_walker(ctx, bp, loc, yaw)` | Spawn a walker (nudges the spot if blocked) and register it for cleanup. |
| `kit.spawn_prop(ctx, 'static.prop.<id>', loc, yaw)` | Spawn a prop (bag, box, …) with collisions off. |
| `kit.car_pool(world)` / `kit.BIKES` | Car blueprints for scripted cars / the 3 bicycle blueprints. |
| `kit.yaw_of(vec)`, `su.unit2d(a, b)`, `su.dist2d(a, b)`, `su.look_at(src, dst)` | Geometry helpers. |

**Moving people**

| Helper | Use |
|---|---|
| `self.go(w, sign, d, spd)` | Walk along the sidewalk at kerb offset `d` (follows curves, stays inside `walk_w`). |
| `kit.walk(w, direction, spd)` | Walk in a direction, with obstacle avoidance and the sidewalk guard. |
| `kit.walk_to(w, target, spd, tol)` | Walk to a point; returns True on arrival (also when the spot is blocked). |
| `kit.stand(w, face=None)` | Stop, optionally turning to face a direction. |
| `kit.sway(direction, rng, amount)` | Random side-to-side wobble (drunk / staggering). |
| `kit.Idler(ctx, w, a, d, seed, followers=[(w2, da, d2)])` | Before the trigger: stroll back and forth around `(a, d)`. Followers keep formation. |
| `kit.Fidget(w, centre, seed, fps)` | Before the trigger: a person in a chatting group shifts and turns. |
| `kit.ring(centre, n, radius)` | n positions on a circle facing the centre (talking groups). |
| `kit.road_ahead(w, dir)`, `kit.sidewalk_heading(loc, ref)` | Stop before a block end; follow the cross street's sidewalk round a corner. |

Speeds: walk 1.0–1.4 m/s, jog 2.5, run 3.5–4.6. Anything above 6.5 m/s is reset by the launch guard.

**Props, falls, carrying**

| Helper | Use |
|---|---|
| `kit.PropOnHand(prop, walker, grip='hang'/'front'/'roll', lift=0.0, dt=ctx.args.sim_dt)` | Keep a prop in the hand; call `.update()` every tick. |
| `kit.PropOnVehicle(prop, bike)` | Prop on a bike's rear rack. |
| `kit.Lower(prop, dest, ticks, tumble_deg=0, ground_z=kit.ground_z_at(ctx, dest, site.ground_z))` | Put down or drop a prop so it rests on the ground; call `.update()` every tick. |
| `kit.Carry(carried, carrier)` | Carry a person (the child abduction). |
| `kit.Fall(ctx, walker, direction, ticks, slide, arc, slide_ticks)` | Scripted fall to lying. 0.9.16 has no ragdoll, so this replaces it. |

**Bikes and cars**

| Helper / example | Use |
|---|---|
| `kit.Rider(ctx, bike, kmh)` + `.drive(offset_m, kmh, brake, weave_steer, direction)` | A bike following the lane at an offset from the kerb. |
| `vehicle_pedestrian_collision.py` | A scripted car on an explicit path with speed control, braking kinematically at impact. |
| `self.ego.blocked(actors)`, `self.ego.route_s(loc)`, `self.ego.cap_s` | Ego queries. Set `cap_s` to hold the ego short of a route point until your event is ready (see `cyclist_bag_abandonment.py`). |

**Site frame (`self.site`)**: `at(a, d, z=0)`, `along(loc)`, `kerb_dist(loc)`, `follow(loc, sign, d)`,
`axis_at(loc)`, `to_road_at(loc)`, `lane_point(a)`, plus the attributes `walk_w`, `sw_width`, `lane_width`,
`road_width`, `ground_z`, `side`, `mirrored`.

---

## 8. All command-line parameters

**Common** (`scene_utils.base_argparser`; every scene has these):

| Option | Default | Meaning |
|---|---|---|
| `--seed N` | 0 | All randomisation. The same seed gives the same anomaly / nominal pair. |
| `--variant` | anomaly | `anomaly` or `nominal`. |
| `--view` | ego | `ego`, `cctv` or `both`. **The dataset uses `both`.** |
| `--out DIR` | `<repo>/out` | Output root. |
| `--weather` | random | `random` (from the seed) or a preset name (§9). |
| `--frames` | jpg | Per-frame images: `jpg`, `png` or `none`. **The dataset uses `none`** (mp4 only). |
| `--no-video` | off | Skip mp4 encoding (fast tests). |
| `--no-display` | off | No pygame window (batch / headless). |
| `--preview` | off | Only a still every 2 s into `<out>/<scene>/preview/`. |
| `--duration` | 120 (kit) | Upper bound in simulated seconds. Kit scenes end `AFTER` s after the trigger. |
| `--sim-dt` | 0.039 | Simulated seconds per frame (0.05 = real time at 20 fps). |
| `--fps` | 20 | Video frame rate. |
| `--width`, `--height`, `--fov` | 1280, 720, 90 | Camera resolution and field of view. |
| `--red-scale` | 0.333 | Shortens traffic-light red phases during the run (restored afterwards). |
| `--headlights` | auto | `auto` (low beams at dusk/night/fog), `low`, `high`, `off`. |
| `--control-cams` | off | Also record `ego_depth` + `ego_seg` (depth / semantic-segmentation cameras at the dashcam mount) as raw lossless PNG frames, for Cosmos-Transfer controls (`cosmos_prep.py`) or pixel ground truth. |
| `--xodr FILE` | – | Build the world from an OpenDRIVE file (CARLA standalone mode) instead of `--town`; see `xodr_gen.py`. Untextured road + sidewalk only, no background cars (no spawn points), and the generated meshes are **not visible to depth / segmentation cameras**. Supported by `child_chase_game.py --site custom`. |
| `--ego-model` | (from seed) | Force the ego blueprint, e.g. `vehicle.tesla.model3`. |
| `--cctv-mode` | auto | `auto` = aim at `cctv_focus()`; `legacy` = old fixed placement. |
| `--cctv-height`, `--cctv-back` | 6, 6 | CCTV height and starting set-back (m). |
| `--cctv-yaw`, `--cctv-pitch`, `--cctv-fov` | 0, 0, = fov | Manual CCTV adjustments. |
| `--host`, `--port`, `--tm-port` | localhost, 2000, 8000 | Server and Traffic Manager ports. |

**Kit scenes** (`kit.run`):

| Option | Default | Meaning |
|---|---|---|
| `--site` | auto | `auto` = `SITE_ORDER[seed % 5]`, or a site name (§9). |
| `--side` | auto | `right` (near sidewalk) / `left` (far sidewalk); auto = from the seed and `LAYOUTS`. |
| `--mirror` | auto | `1` = people move away from the ego; auto = from the seed. |
| `--bg-walkers` | 8 | Background pedestrians (AI, outside `KEEP_OUT`). |
| `--bg-vehicles` | 12 | Background autopilot cars near the site. |
| `--oncoming` | -1 | Cars placed in the oncoming lane (-1 = the scene's `ONCOMING`). |

**Scene-specific options** (from `add_args`):
- `--stalk-gap` (scene_template)
- `--drop-earlier` (unattended_bag)
- `--site`, `--street-flip`, `--edge-offset`, `--bg-walkers`, `--bg-vehicles` (child_chase_game)
- `--site`, `--list-sites`, `--bg-walkers` (av_dead_end)

Run `python3 <scene>.py --help` for the full list.

---

## 9. Sites, weathers and timing

**Sites** (`kit.SIDEWALK_SITES`; seeds cycle through them with `kit.SITE_ORDER`):

| seed % 5 | Site | Town | Far side usable | Clear walkway near / far (m) |
|---|---|---|---|---|
| 0 | `town10hd_road5` | Town10HD_Opt | no | 1.9 / 3.4 |
| 1 | `town01_road1` | Town01 | no | 2.2 / 3.7 |
| 2 | `town02_road7` | Town02 | yes | 3.4 / 3.4 |
| 3 | `town03_road3` | Town03 | yes (wide road: far side 18 m off-axis) | 1.9 / 1.9 |
| 4 | `town05_road24` | Town05 | yes (under an overpass; far walkway only 1.3 m before a wall) | 1.6 / 1.3 |

Adding a site: find a road whose lane −1 has a right-hand sidewalk, add an entry with `town`, `road`, `lane`,
`left_ok` and `walk_w`, and test every scene on it. Changing `SITE_ORDER` changes which site every existing seed uses.

**Weathers** (`scene_utils.WEATHER_PRESETS`, 18 presets):
- **Noon:** `ClearNoon`, `CloudyNoon`, `WetNoon`, `WetCloudyNoon`, `SoftRainNoon`, `MidRainyNoon`, `HardRainNoon`
- **Sunset:** `ClearSunset`, `CloudySunset`, `WetSunset`, `SoftRainSunset`, `HardRainSunset`
- **Night:** `ClearNight`, `CloudyNight`, `WetNight`, `SoftRainNight`
- **Fog:** `FoggyNoon`, `FoggyMorning`

**Night clips can be too dark to see the event,** especially on Town05 and on the far sidewalk. Headlights only
light ~15–20 m of the ego's own lane. Prefer day or sunset presets in `WEATHERS`. If a seed ≥ 5 draws a night
preset, re-render that clip with `--weather <day preset>`.

**Timing defaults:**
- 20 fps, `sim_dt` 0.039 (1.28× slow motion);
- ego cruise 18–24 km/h, 2/3 of that near the event;
- the trigger is set so the ego is 25 m before the key spot at the key moment;
- the first 20 frames (spawn settle) are trimmed afterwards.

---

## 10. Output: videos and labels.json

```
<out>/<NAME>/<variant>_<seed:03d>/
    ego/video.mp4        (+ ego/frames/ if --frames jpg|png)
    cctv/video.mp4
    labels.json
```

**labels.json** (the main fields):

| Field | Meaning |
|---|---|
| `scene`, `category`, `variant`, `seed`, `town`, `site`, `weather`, `description` | Identity. |
| `total_frames`, `fps`, `sim_dt`, `slowdown` | Frame `i` = simulated time `i × sim_dt`. |
| `anomaly_start_frame`, `anomaly_end_frame` | Inclusive frame range; null for nominal clips. |
| `frame_labels` | One 0/1 value per frame. |
| `tracks` | Per frame: `[role, x, y, z, speed_mps]` for every tracked actor plus `ego`. Standalone scripts use their own `track_columns`. |
| `cameras` | Per view: intrinsics `K`, `world_to_camera` matrix, location and rotation, size, fov (lets you project tracks to 2D boxes). |
| `trigger_frame`, `key_moment_s`, `key_moment_a` | Scene timing. |
| `event_side`, `event_mirrored`, `site_s_mid` | Layout. |
| `ego_*`, `cctv_*` | Ego model, speeds and planning; CCTV placement info. |
| `walker_launches_reset`, `walker_unstuck_steps` | How often the physics guards had to step in (high = check the video). |
| `trim_start_frames` (+ `trim_end_frames`) | Added by the trim scripts; all frame indices refer to the trimmed video. |
| …plus whatever your `meta()` returns. | |

---

## 11. Post-processing, checks and annotations

| Command | What it does |
|---|---|
| `python3 trim_start.py ROOT [--frames 20]` | Cuts the first 20 frames (spawn settle) from every clip under ROOT and shifts all frame indices. Idempotent (skips trimmed clips). **Don't run it while a render is writing into ROOT.** |
| `python3 trim_end.py RUN_DIR --frames 40` | Cuts the last N frames of one clip (e.g. 2 s) and its labels. |
| `python3 make_annotations.py ROOT OUT.txt` | Writes the temporal annotation file and checks every video's frame count against its labels. Name it `temporal_annotation_<train|test>.txt` for the datasets and `<ROOT>/temporal_annotation.txt` for scratch runs. Run it after `trim_start.py`. |
| `python3 stuck_check.py ROOT` | Flags walkers jammed against objects, lifted onto things, or standing frozen before the trigger. |
| `python3 cctv_check.py ROOT [-v]` | Share of the anomaly inside the CCTV field of view (whole anomaly and first 8 s). Aim for 100 % in the first 8 s. Does not detect occlusion: look at frames. |
| `python3 view_check.py ROLE LABELS.json ...` | Where actor ROLE is relative to the ego dashcam at the anomaly start (+2 s, +4 s), and the seconds it is in view. Aim for >= ~20 m ahead, <= ~35 deg, >= 4 s. `--list` shows the roles. |
| `multi_check.py`, `bike_check.py`, `swerve_check.py` | Scene-specific checks (multi_scene, cyclist_hazard). |

**Temporal annotation format** (UCF-Crime style, one line per video):
```
<label>/<variant>_NNN/<view>/video.mp4 <class> <start1> <end1> <start2> <end2>
child_abduction/anomaly_000/ego/video.mp4 child_abduction 311 905 -1 -1
child_abduction/nominal_000/cctv/video.mp4 Normal -1 -1 -1 -1
```
- `class` is the label for anomaly clips and `Normal` for nominal clips.
- Frames are 0-based in the trimmed video, end inclusive.
- `-1 -1` means "no interval" (padding).

**Occlusion check that isn't automated** (do it by eye): `view_check.py` tells you whether the event is in front
of the ego in time, but not whether a pole, tree or wall hides it. Extract a few frames and look at them.

---

## 12. Adding a scene to the dataset

Dataset layout: `<repo>/dataset_train/` and `<repo>/dataset_test/`, each `<label>/<variant>_NNN/` (see [REPRODUCE.md](REPRODUCE.md)).

| Set | Seeds |
|---|---|
| Train | anomaly 0–9, nominal 0–4 → 15 clips per label |
| Test | 3 anomaly + 1 nominal per label from unseen seeds 10–14 (rotated per label, see `run_test_set.sh`) |

1. **Add the scene name** to `ALL_PORTED` in `run_batch.sh`. Optionally also add it to `LABELS` in
   `run_test_set.sh` and to `POOL` in `multi_scene.py`.
   - Adding to `POOL` changes which components future multi_scene seeds draw. Existing multi_scene clips are
     unaffected until they are re-rendered.
2. **Render the train set:**
   ```bash
   ./run_batch.sh 0 9 --scenes loitering --variants anomaly --view both --frames none --out ../dataset_train --skip-existing
   ./run_batch.sh 0 4 --scenes loitering --variants nominal --view both --frames none --out ../dataset_train --skip-existing
   ```
3. **Render the test seeds** the same way into `../dataset_test`.
4. **Trim and check:**
   - `python3 trim_start.py ../dataset_train` (same for test);
   - then `stuck_check.py` and `cctv_check.py`;
   - then watch a sample.
5. **Regenerate the annotation files:**
   ```bash
   python3 make_annotations.py ../dataset_train ../dataset_train/temporal_annotation_train.txt
   python3 make_annotations.py ../dataset_test   ../dataset_test/temporal_annotation_test.txt
   ```
6. **Manifests:** append the new clips to `manifests/train.csv` / `test.csv` (one row per clip).

A clip takes about 40-90 s to render with both views on a fresh server; plan on 3–5 min per clip for long
batches (that is what the dataset runs averaged). `--skip-existing` lets you resume after a server crash.
To re-render a single clip: `python3 render_manifest.py ../manifests/<split>.csv --out <dir> --only <label>/<variant>_NNN`
(or run the scene with the seed, `--variant`, `--weather` and `--site` from its `labels.json`, then trim).

---

## 13. Rules and pitfalls (learned the hard way)

**Randomness and reproducibility**
- Draw all random numbers in `randomize()`, in the same order for both variants.
- Never add, remove or reorder a draw in an existing scene: every clip of that scene changes. Add new draws at the
  end, or override after drawing.
- Renaming a scene changes its RNG key; set `SEED_NAME` to the old name.

**People**
- **CARLA 0.9.16 has no `WalkerBoneControl`, no ragdoll, and `get_bones()` returns a static pose.** Never place props
  on bone positions; use `PropOnHand`. Use `Fall` for falls.
- Keep people inside `site.walk_w` (the clear walkway). Out of it they get stuck on furniture or end up behind walls.
  A parent once spawned behind a wall on Town05.
- Nobody should stand frozen before the trigger: use `Idler` (walkers, with `followers` for groups walking
  together) or `Fidget` (standing groups).
- Pedestrians stay on the sidewalk unless the scene needs the street (`ALLOW_STREET = True`). After a street event,
  walk them back to the sidewalk, or the ego waits behind them.
- Chasers must slow down and hold ~1 m behind; pushing into the person they chase causes jams.

**Cars**
- **BasicAgent, Traffic Manager autopilot and simple path followers ignore pedestrians.** Any car you drive must
  brake for walkers in its path (see `av_dead_end.py` and `walker_in_path`), or background pedestrians get run over.
- A car with physics on that drives into a walker with physics off (falling, carried) gets launched into the air.
  Make the car kinematic at impact (see `vehicle_pedestrian_collision.py`).
- Create a BasicAgent one tick *after* spawning its car (its location is (0,0,0) before that).
- `vehicle.audi.a2` has no working headlights in 0.9.16.

**Timing and visibility**
- `key()` must match when the event really happens. Bikes and cars accelerate and brake, so measure; don't assume
  constant speed. If the event can be late, hold the ego with `ego.cap_s`, or gate the event on the ego's distance.
- The far sidewalk of wide roads (Town03) is far off-axis: the event must happen ~35–40 m ahead to stay in view.
- If the scene's lead-up is longer than the ego's approach, `ego_route_trigger_s` comes out negative and the trigger
  fires at frame 0 (the ego arrives too early). Shorten the walk-up.
- Check every new scene on night and far-side layouts. Many dataset fixes were "too dark" or "hidden behind a
  pole".

**Rendering**
- Only one render at a time per CARLA server (synchronous mode).
- `< /dev/null` on python calls inside shell loops, otherwise the script swallows the loop's input.
- Don't run `trim_start.py` on a folder that is being rendered into.
- If the server dies (RPC time-out), restart it and resume with `--skip-existing`.

---

## 14. Prompt for an AI assistant

**With a coding agent in this repo you don't need to paste anything.** `AGENTS.md` (read by Codex and Cursor;
`CLAUDE.md` imports it for Claude Code) gives the agent the project rules and points it to the workflows:
- [workflows/new_scene.md](workflows/new_scene.md): build, test and check a new scene, and add it to the datasets
  only after you approve (Claude Code: `/new-scene <name> <what the anomaly is>`);
- [workflows/fix_clip.md](workflows/fix_clip.md): diagnose and fix specific clips, re-render only those, update the
  annotations (Claude Code: `/fix-clip <label>/<variant>_NNN in train|test: what is wrong>`).

For an assistant that doesn't read `AGENTS.md`, paste the block below and fill in the `{{…}}` slots.

````text
You are adding a new scene to a CARLA 0.9.16 synthetic video-anomaly dataset (SENSE-VAD). The code is in
scenes/ of this repo. A CARLA server runs on localhost:2000 (start it with
`cd $CARLA_ROOT && ./CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=2000` if `pgrep -l
CarlaUE4` shows nothing; setup in docs/SETUP.md).

## The scene I want
- Name (label / folder): {{scene_name, snake_case}}
- Anomaly: {{what unusual thing happens, who does it, roughly how long}}
- Nominal twin: {{the same people doing something ordinary}} (if empty, propose one)
- Where: {{sidewalk / street / crossing; near or far side; any constraint}}
- Anything else: {{props, number of people, speeds, must be visible in dashcam / CCTV, ...}}

## Read first
1. docs/HOW_TO_CREATE_SCENES.md (the whole guide; sections 4, 6, 7 and 13 are essential) and docs/LESSONS.md.
2. scenes/scene_template.py (the pattern to copy).
3. The closest existing scene(s) for the techniques you need, e.g. unattended_bag.py (props, put down),
   bag_theft.py (hand-over, chase), child_abduction.py (carry), abnormal_person_behavior.py (stagger, fall,
   bystanders), crowd_chaos.py (groups, scatter), cyclist_hazard.py (bikes), vehicle_pedestrian_collision.py
   (scripted car, impact), police_chase.py (chase along the sidewalk).

## Rules
- Build on kit.py: subclass kit.Scene, end with `kit.run(<Class>)`. Don't write your own sync loop, cameras,
  recording or labels.
- All random values in randomize() from self.rng, same order for both variants; only update() branches on
  self.anomaly. Positions in the site frame (a, d); keep people inside site.walk_w unless ALLOW_STREET.
- Durations in ticks via self.ctx.ticks(); no time.sleep.
- key() must return the real time and place of the key moment; cctv_focus() must cover the whole event.
- 0.9.16: no WalkerBoneControl, no ragdoll, static get_bones(): use PropOnHand, Lower, Carry, Fall.
- Any car you drive must brake for pedestrians; no physics contact between a moving car and a walker.
- Nobody stands frozen before the trigger (Idler / Fidget).
- Don't change other scenes or kit.py behaviour for existing scenes. If kit.py needs a new option, add it with a
  default that keeps existing scenes identical, and say so.

## Deliverables
1. scenes/{{scene_name}}.py with a docstring: story (anomaly + nominal), label definition, run commands.
2. Test renders into a scratch folder (not the dataset): seeds 0-4, both variants,
   `--view both --frames none --no-display --out <scratch>`.
3. Evidence that it works, from the outputs:
   - stuck_check.py and cctv_check.py on the scratch folder;
   - for each test: anomaly frame range, where the event is relative to the ego at its start (distance ahead,
     angle) and how long it is inside the dashcam's ±45° view;
   - a few frames extracted with ffmpeg from the ego and CCTV videos at the key moment, and say what they show.
4. A short summary: what the scene does, the parameters (scene-specific CLI options, meta() fields), anything
   that did not work and what you changed.
5. Don't render into dataset_train or dataset_test, or edit run_batch.sh / multi_scene.py, until
   I've seen the test results and said so.
````

---

## 15. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `time-out ... waiting for the simulator` | Server not running or crashed. Start it (§2), wait ~30 s, retry. |
| Render stops halfway, all later clips fail | The server crashed (e.g. Vulkan device lost). Restart it and resume with `--skip-existing`. |
| `RuntimeError: ... could not be spawned` | The spot is blocked (car, wall). Adjust `a`/`d` or use `kit.spawn_walker` (it nudges). |
| `site ...: no stretch where the event is inside the ego view` | That road can't show the event at this `S_MID`; widen `S_MID` or choose another site. |
| People stuck, sliding along walls or circling a spot | They are outside `walk_w`, pushing into each other, or the target is unreachable. Use `walk_to`, keep a gap, check `stuck_check.py`. |
| Ego passes before the event / event too small | `key()` is too early, or the event is far off-axis. Measure from the tracks; hold the ego with `cap_s`; increase `VIEW_GAP` or the event distance. |
| A car or person flies into the air | Physics contact with a physics-off walker. Make the car kinematic at contact; exempt scripted walkers. |
| Clip too dark | Night preset. Re-render with `--weather <day preset>` (and remove night presets from `WEATHERS`). |
| Script aborts at exit after "wrote ... frames" | A sensor was destroyed while still listening. Call `sensor.stop()` before the session ends. |
