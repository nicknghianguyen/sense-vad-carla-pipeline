# Lessons learned (CARLA 0.9.16 scene pipeline)

These are engineering notes for anyone who changes a scene, fixes a clip or writes a new scene: the problems that
were already solved, why the code looks the way it does, and what did not work. Read
[HOW_TO_CREATE_SCENES.md](HOW_TO_CREATE_SCENES.md) first. This file does not repeat its §13 "Rules and pitfalls"
or §15 "Troubleshooting". It adds the reasons and the numbers behind them.

Code is cited as `scenes/<file>.py` and by class/function name.

---

## 1. CARLA 0.9.16 limits and workarounds

**No skeleton control, no ragdoll**
- `carla.WalkerBoneControl` (used by the old notebooks for falls) does not exist in 0.9.16. Only
  `WalkerBoneControlIn` / `set_bones` / `blend_pose` / `show_pose` remain, and none of them is used here.
- No walker ragdoll. Falls, carries and bike crashes are scripted rigid-body poses (physics off, `set_transform`
  every tick):
  - `kit.Fall`: the whole walker pitches to about ±88° toward a direction while its origin drops to lying height.
    Optional `arc` (thrown up) and `slide_ticks` (a slide that decelerates to rest, for a car impact).
  - `kit.Carry`: one adult carries a child (child_abduction).
  - `TwoCarry` in `scenes/person_being_carried.py`: two porters hold a stiff horizontal body.
  - `BikeFall` in `scenes/bike_collision.py`: the bike and its rider tip over as one unit.
- The visible result: bodies are stiff and the carriers' arms keep the walking swing. This can't be fixed without
  a source build.

**`get_bones()` returns a static pose (why props use the walker's body frame)**
- A probe read `get_bones()` (`.world`, `.component`, `.relative`) from a walker at 1.3 m/s and at 4.5 m/s. The
  values were **identical every tick**: the API returns the reference pose, not the animated skeleton. The "hand"
  stays at capsule-centre height, 0.28 m out to the side, whatever the animation does.
- Props placed on the hand bone ended up at the walker's legs or feet.
- `kit.PropOnHand` therefore models the hand in the walker's own frame:
  - hand height = feet + 0.43 × walker height (about 0.80 m for an adult; children get a lower hand);
  - 0.17 m plus half the prop's width out to the side;
  - a small pendulum swing per 1.5 m of stride;
  - position taken one tick ahead (velocity × `dt`), so a running carrier doesn't leave the prop behind.
- Grips: `hang` (bag top at the hand, beside the thigh), `front` (box held in front of the chest; `lift` stacks
  boxes), `roll` (trolley case upright on its wheels with an 8° lean). An earlier `roll` tilted the 1.26 m case 50°
  and it lay almost flat on the ground.
- **Place props by bounding box, not origin.** Prop pivots are not consistent:

  | Prop | Size (m) | Pivot |
  |---|---|---|
  | briefcase | 0.54 × 0.18 × 0.43 | top of the handle |
  | shoppingbag | 0.47 × 0.24 × 0.60 | top |
  | plasticbag | 0.31 × 0.40 × 0.55 | top |
  | travelcase | 0.57 × 0.33 × 1.26 | top |
  | guitarcase | 1.24 × 0.13 × 0.49 | top |
  | box01/02/03 | ~0.65 cube | base |

  `_place` poses a prop by its bbox centre. `half_height` gives the vertical half-size of a rotated prop, so
  `kit.Lower` can rest it flat on the ground.
- `kit.spawn_prop` turns collisions off. A racked bag with collisions on hit the bike's body and threw the bike
  into the air. Because props have no collisions, they can also overlap each other (see object_drop in §8).
- The bike rack (`kit.PropOnVehicle`) takes the briefcase or shopping bag only. The travelcase hangs below the rack.

**Assets and rendering**
- No animal blueprints in the prebuilt 0.9.16, so a dog scene is impossible (§9).
- No dead-end streets in any stock OpenDRIVE map, so `scenes/av_dead_end.py` builds the closure from barrier props.
- No Waymo-like model: the AV fleet is a uniform white `vehicle.lincoln.mkz_2020`.
- **Police skins:** `walker.pedestrian.0030` and `0032` (cap and dark uniform) are the only police-looking
  walkers. They were found by eye on a portrait sheet of all 52 walkers. `kit.POLICE_IDS` holds them, and they are
  excluded from the generic walker pools so no other scene gets an accidental police officer. Police cars
  (`*police*` blueprints) are excluded from every car pool, ego and background, for the same reason: a model
  could learn "police = anomaly".
- **`vehicle.audi.a2` headlights render nothing.** Image brightness is the same with lights off, low or high. Lincoln
  MKZ 2020, Tesla Model 3 and Mercedes coupe 2020: low beams +40–60 %, high beams +70–110 % on the lower half of the
  image. `--ego-model` and `--headlights` exist for this. `--ego-model` is applied after the random draw, so the
  RNG stream doesn't change.
- **Night is often too dark.** Even with working low beams the light reaches only ~15–20 m along the ego's own
  lane. An event on the far sidewalk 24–30 m away at 27–37° off-axis stays invisible, even in a gamma-boosted crop.
  The fix that was used every time: re-render with a daylight preset (`--weather CloudyNoon`, `WetCloudyNoon`, …).
- `FoggyMorning` was first too dense (fog density 60, distance 5 m). Now 35 / 12 m.

---

## 2. Simulation and timing

- **Synchronous mode, fixed step.** `scene_utils.SyncSession` sets `synchronous_mode` and `fixed_delta_seconds =
  --sim-dt`, puts the Traffic Manager in sync mode and seeds it (`set_random_device_seed(seed)`), and seeds the
  pedestrian AI (`set_pedestrians_seed(seed)`). Everything is restored on exit. Sensor data is matched to the tick
  by frame id.
- **One tick = one video frame.** `--sim-dt` 0.039 at 20 fps gives a 1.28× slow-motion video.
  - History: 0.025 (2× slow, phase 1), then 0.03 (+20 % speed), then 0.039 (+30 % on top).
  - Changing `--sim-dt` changes every clip, so the released data is all at 0.039.
  - `fps` in ticks per simulated second is a float. Use `int(round(...))` for frame arithmetic (that was a crash).
- **Spawn settle and the 20-frame trim.** The first second shows actors dropping in and animations starting.
  `scenes/trim_start.py --frames 20` cuts it after rendering and shifts every frame index in labels.json. It refuses
  clips whose anomaly starts before frame 20 (the earliest in the data was 91). It is idempotent. See §11 of the
  guide.
- **Create a BasicAgent one tick after spawning its car.** Before the first tick the actor reports (0,0,0), and the
  route is planned from the map origin. That is why `EgoCar.start()` is separate and `av_dead_end` records
  `spawn_tick`.
- **Traffic lights:** lights at a junction cycle as a group. The red a car waits through is the *other* lights'
  green + yellow, and CARLA's own red time is only ~2 s, so scaling red alone does almost nothing.
  `SyncSession` scales green, yellow and red together by `--red-scale` (⅓): one measured red wait went from 47 s to
  16 s. It must tick once first, because right after `load_world` the actor list can still be empty and the scaling
  then silently does nothing. Check the `[lights] scaled N` line.
- **Background traffic:** 12 TM cars spawned near the site (`su.spawn_background(near=...)`, 30–250 m) plus
  `Scene.ONCOMING` = 4 autopilot cars in the oncoming lane (`kit.spawn_oncoming`).
  - With the earlier 3 cars at random map spawn points, almost no traffic passed the cameras.
  - Spawn points on the ego's lane before the site are skipped, so traffic doesn't block the approach.

**Ego slow roll: the history behind `kit.EgoCar`**
1. Phase 1: the ego parked ~20 m before the event and held until a fixed `HOLD`. That meant ~18 s simulated /
   ~36 s of video standing still in every clip. Rejected.
2. A crawl at 0.45–2.4 m/s with a 1–3 s pause. Still about a tenth of cruise speed. Rejected as too slow.
3. 1/3–1/2 of cruise, then 1/2–2/3. Settled on a fixed `SLOW_FACTOR` = 2/3 (12–16 km/h near the event; cruise is
   18–24 km/h). No scripted stops. The only stops are hazard braking (`EgoCar.blocked`, corridor ±1.7 m, 14 m
   ahead) for a person or bike actually in the lane.
- The corridor was ±2.2 m first. From the rightmost lane that reached people on the sidewalk edge and stopped the
  ego for ~3 s.
- After a street event, scripts walk people back to the sidewalk. Otherwise the ego waits behind them for 20–30 s
  (child_running, child_chase_game).

**Trigger timing (why `key()` exists)**
- Once the ego kept rolling, every timeline written for a parked ego fired too late: the ego passed before the
  boxes fell or the snatch happened.
- Each scene's `key()` returns (seconds after the trigger, along-position) of its key moment. `EgoCar.plan_key`
  fires the trigger so that the ego is `VIEW_GAP` = 25 m (route distance) before that spot at that moment.
  `VIEW_GAP` 12 m left only ~2 s before the ego passed. 25 m gives ~5–6 s of the event in the windshield.
- **All distances are measured along the ego's own planned route** (`EgoCar.route_s`, from the BasicAgent plan).
  The site frame's along-coordinate is wrong before the site road starts: Town01 road 1 begins at a junction, so the
  spawn already read as past the trigger point.
- Between the trigger and the key moment the ego paces itself: remaining distance / remaining time, clamped to
  [2/3, 1] × cruise, to make up for lights and traffic.
- Bug to avoid: looking up an arbitrary point's route position must not move the ego's own progress index (it
  made every clip trigger at frame 0).
- If the lead-up is longer than the ego's approach, the trigger time comes out negative and fires at frame 0.
  unattended_bag 003 dropped its bag 17 m ahead behind a street light for that reason.
- If the real event can be later than `key()` says (vehicles that start from rest, stop and wait), gate it on the
  ego's distance and/or hold the ego with `EgoCar.cap_s` (§8, cyclist_bag_abandonment).
- Far sidewalks on wide roads are 18–20 m off-axis. Plan the ego further back there (`FAR_EXTRA` = 13 m in
  `scenes/person_being_carried.py`), and use a view-angle limit of ≤ 32° instead of 25° for far-side sites.

---

## 3. Walkers

CARLA's `WalkerControl` has no obstacle avoidance, and walker–walker physics can fling people. All of the
following lives in `scenes/kit.py`.

- **Sidewalk guard in `walk()`.** Before each step it checks the map ahead
  (look-ahead `0.6 + 0.35 × speed` m, 0.25 m margin) and turns the heading up to ±100° to follow the sidewalk round
  bends and corners.
  - `in_road` projects to the nearest Driving/Parking/Biking/Bidirectional lane and tests the 2D distance against
    half the lane width. The first version used `get_waypoint(project_to_road=False)` at the walker origin (~1 m
    up). That lookup is height-sensitive and missed the road. It also counted Shoulder as road, so walkers that
    clipped the shoulder were treated as "already in the road" and left alone.
  - A walker that is in the road with no clear heading walks to the nearest sidewalk waypoint.
  - `Scene.ALLOW_STREET = True` turns the guard off (vehicle_pedestrian_collision, bike_collision).
    `scenes/child_chase_game.py` has its own walker code.
- **Knee-high obstacle avoidance.** Each candidate heading is probed with `world.cast_ray` 0.4 m above the feet,
  `0.5 + 0.3 × speed` m ahead, against buildings, fences, walls, poles, vegetation, signs, static/dynamic objects,
  guard rails. The guard picks the smallest rotation that is clear of road *and* obstacles. Scene props have
  collisions off, so the rays ignore them.
- **`_unstick`.** A walker that hasn't moved 0.25 m in 0.5 s with an obstacle or person in front (corridor ±0.65 m)
  side-steps at 75° (alternating sides, guard-checked) for 0.6 s. After 1.2 s without progress it side-steps
  whatever the cause. Counted as `walker_unstuck_steps`.
- **`KerbHelper`.** Walkers can't climb the high kerbs of Town03/05/10HD. After 0.75 s with less than 0.2 m of
  progress *along the commanded heading* (not plain displacement: walkers slide sideways along kerbs) it lifts the
  walker 0.3 m and moves it 0.35 m forward. It never lifts a walker that has an obstacle or person in front, or one
  that is side-stepping: it used to "climb" walkers onto café furniture (+0.33–0.58 m). It never lifts from the
  sidewalk into the road.
  - The same step-up in child_chase_game (`step_up_if_stuck`) once never fired because the start position was only
    stored after the first 0.2 m of progress. Store it on the first call.
- **`walk_w`, the clear walkway.** OpenDRIVE sidewalks are much wider than the walkable strip. A knee-high ray scan
  found Town10HD's 6 m sidewalk clear only 0.7–1.9 m from the kerb, and Town05's far side has a wall at 1.3 m.
  - `SIDEWALK_SITES[...]['walk_w']` (near, far) becomes `site.walk_w`, and `site.follow()` clamps walking lines to
    it.
  - Lines past it caused two bugs: a police chase wedged in café furniture for 15 s, and a parent who spawned
    *behind the Town05 wall* and walked the whole clip there (the guardian was invisible). Clamp every line, spawn
    point included.
- **Launch guard (in `kit.run`).** A walker faster than 6.5 m/s or rising faster than 1.5 m/s is put back at its last
  good position (`walker_launches_reset`). The fastest scripted run is ~6 m/s.
  - Crowd pile-ups had flung walkers at 14–31 m/s, several metres into the road.
  - Walkers moved by `set_transform` (`Fall`, `Carry`, `TwoCarry`) are in `_SCRIPTED` and exempt. Without that, the
    guard reset a falling pedestrian 255 times and left it lying 1.3 m up on a car hood.
  - There is no z-jump rule, because `KerbHelper` and `Carry` move walkers up on purpose.
- **Chasers don't ram.** Police ease off within 3 m and hold 1.3 m behind. Thief and victim do the same, and the
  child_chase_game chaser holds ~1 m. Pushing into the target jams both walkers and shoves the front one into the
  road.
- **Block ends.** `kit.road_ahead(w, dir, 2.5)` stops a runner before the kerb. A 4–5 m/s runner needs ~1 m to stop
  and otherwise slides into the junction, where people arriving behind push it further in. Options at a block end:
  the suspect is cornered (`suspect_cornered`), crowd members turn onto the cross street's sidewalk
  (`kit.sidewalk_heading`), the abductor waits at the corner.
- **`walk_to` gives up.** It slows down over the last metre and counts as arrived after 1.5 s without progress
  within 1.5 m (3 s further out). Bystanders used to circle a blocked spot for 20 s.
- **Nobody stands frozen before the trigger.** Before, walkers stood still in ~90 % of pre-trigger frames (very
  visible on the CCTV).
  - `kit.Idler`: strolls of ±1.5–3.5 m at 0.5–1.0 m/s around the planned spot, with 0.3–1.2 s pauses. `followers`
    keep companions in formation.
  - `kit.Fidget`: people in a chatting group shift a step and turn every 1.5–4 s.
  - Pre-trigger standing dropped to ~45 % of frames (most of the rest is fidgeting groups).
  - Idle RNGs use their own seed (`seed * 7919 + 17`, or seeds drawn last in `randomize()`), so adding them changed
    no existing draw.
- **Hand-off to the navmesh AI hugs sidewalk edges.** In the child_chase_game nominal, children handed to the AI
  split up and one walked on the kerb edge. The nominal now uses a scripted side-by-side stroll (`stroll_dir`) on
  lines ≥ 1.0 m from the kerb.
- `kit.spawn_walker` tries a fixed list of nudges (±0.6–2.4 m along, ±0.5–1 m across), the same in both variants,
  because spawn spots often land on planters or another walker.

---

## 4. Vehicles and collisions

- **BasicAgent, the TM autopilot and simple path followers ignore pedestrians.** Every scripted car must brake for
  walkers itself:
  - `EgoCar.blocked`;
  - child_chase_game's own check;
  - `walker_in_path` in `scenes/av_dead_end.py`: every AV, in any state, brakes for a walker within
    7 m + 1.5 × speed, |lat| < 1.6 m, and looks behind when reversing. Without it, a background walker was run over
    and the clip had a second, unintended anomaly.
- **Physics-off walkers must never be touched by a physics car.** A car that drives into a kinematic (falling,
  carried) walker climbs onto it: 2.3–2.8 m launches in vehicle_pedestrian_collision.
- **Impact model** (`scenes/vehicle_pedestrian_collision.py`, `scenes/bike_collision.py`):
  - At contact the car goes kinematic and brakes along its own path: `REACT` 0.35 s, then 7 m/s².
  - The pedestrian tumbles to lying in 0.6 s with a 0.4 m arc (`Fall(arc=, slide_ticks=)`) and is thrown along the
    car's heading at the car's speed, decelerating to rest at the car's stop distance + 1.5 m. It ends ~3 m in front
    of the bumper, and the car rises 0.00 m.
  - A first version threw the body 13 m in 0.8 s, which looked like flying.
  - car_bike: the bike is thrown at 1.3 × the car's speed (the car keeps full speed during its reaction time), so
    the car doesn't overrun it.
- **Hitting a moving target needs closed-loop timing.** Open-loop launch times were ~3 m off on wide curved roads.
  - The car drives an explicit path traced *back* from the impact point (following `next()[0]` drove off at
    junctions).
  - Pure pursuit for steering. Speed sync: v = remaining path / pedestrian ETA, clamped to 3–15 m/s.
  - Contact is tested in the car frame (0–3.2 m ahead, |lat| < 1.4 m).
  - Cap the run-up at `v_car × eta + 12 m`. A 55–70 m run-up forced 50 km/h and missed.
- **Bikes under throttle are unreliable.** They stand ~1.5 s and then need ~5 s to reach top speed.
  bike_collision sets velocities directly (`set_target_velocity`) from a speed the scene keeps itself, ramped
  +2.5/−4 m/s² (bike) and +4/−7 (car). Ramping the *measured* speed never got going, because friction ate each step.
  `kit.Rider(max_thr=...)` (default 0.7) is the throttle path used by the other bike scenes.
- **Heavy random car models stall with a fixed throttle** (0.35 barely moves `nissan.patrol_2021`). av_dead_end's
  K-turns use closed-loop crawl speed control.
- A finished BasicAgent only brakes. `agent.done()` can become true just outside a switch radius, so switch on
  `done()` too (av_dead_end).

---

## 5. Cameras

- **Dashcam:** `scene_utils.EGO_CAM` = x 0.6, z 1.7 m, pitch −5°, 90° FOV, 1280×720, no hood in view
  (`--ego-cam` overrides it). Effective visibility is ±45°. An event more than ~35° off-axis at its start leaves the
  view within seconds.
- **CCTV auto (default, `kit.cctv_transform_auto`).** The scene declares its anomaly area (`Scene.cctv_focus()`, or
  `cctv_points()` in multi_scene). The pole goes across the road from the area, starts `--cctv-back` m beyond it,
  and steps back 2 m at a time (up to 40 m) until every corner is inside 85 % of the FOV. `CCTV_FROM = 'hi'` films
  from beyond the far end, looking back, for runners heading toward the ego (they would otherwise pass under the
  camera).
- **Legacy CCTV** (`--cctv-mode legacy`) was one fixed spot per scene (across the road, 6 m behind the site centre).
  Measured share of the first 8 s of the anomaly in view (`scenes/cctv_check.py`):

  | Label | Legacy mean / min | Auto |
  |---|---|---|
  | cyclist_hazard | 35 % / 0 % | 100 % |
  | vehicle_pedestrian_collision | 60 % / 0 % | 100 % |
  | child_running_from_guardian | 69 % / 20 % | 100 % |
  | bag_theft | 82 % / 48 % | 100 % |
  | police_chase | 93 % / 72 % | 100 % |

  Over the *whole* anomaly, auto gives 68–100 % per label. The lowest are police_chase (53–68 %) and cyclist_hazard
  (55–80 %): a static camera can't follow a 60 m chase.
- **Focus rectangles need tuning by eye.** For the collision, −14 m cut the crash off and −24…+10 m made it tiny.
  If a tree or palm trunk covers the view, re-render with another `--cctv-back` / `--cctv-yaw`. One Town10HD clip
  needed `--cctv-back 10`.
- Town10HD's av_dead_end street has trees on both sidewalks, so its CCTV sits over the road centreline
  (`cctv_side=0`).
- `--control-cams` depth/segmentation cameras share the dashcam mount and are saved as lossless PNG frames.

---

## 6. Reproducibility rules

- **Never add, remove or reorder a random draw** in an existing scene. Every later draw shifts, and the clip stops
  matching the released one and its twin. New draws go *last* in `randomize()`. Overrides (e.g. `drop_a += 2 v` in
  unattended_bag, `--ego-model`) are applied after the draw. See the guide's §4.1.
- **`SEED_NAME` on rename.** The RNG, layout and weather keys use `SEED_NAME` if set. child_abduction keeps
  `'person_being_carried'` (its old name), and the newer two-porter `person_being_carried` uses `'two_person_carry'`
  so the two don't collide.
- **Seed → site follows `seed % 5` via `SITE_ORDER`.** Don't reorder it, and don't add new sites to it (add them to
  `SIDEWALK_SITES` and pass `--site`). Layouts and weathers for seeds 5–9 are shifted so they don't repeat seeds 0–4.
- **New kit options must default to the old behaviour,** so other scenes' clips stay identical. If a change does
  alter future renders (e.g. multi_scene spacing), say which clips would change.
- **Re-renders are close, not bit-identical.** With the same code and seed, actor paths match to within a few tens
  of cm. One check reproduced an old clip to within 0.27 m, with a 2-frame lag of the children. Physics and
  animation timing on the server are not fully deterministic. Use `manifests/*.csv` + `scenes/render_manifest.py`
  for the closest match: they carry the per-clip exceptions (weather overrides, `--drop-earlier 0`, `--cctv-back`).
- **Re-encode noise.** The trim scripts re-encode with libx264 CRF 18. Frame content shifts by ~1 grey level mean
  absolute difference, and files grow ~5 %. Don't compare videos byte-wise. Compare labels and tracks.
- Nominal twins of re-rendered anomaly clips: if only the anomaly clip gets a new weather, the twin's weather now
  differs. Re-render both when the pairing matters.

---

## 7. Operations

- **One CARLA server, one render at a time.** Sync mode means a second client fights the first for ticks. Don't
  query the server while a render is loading a world either: a probing client segfaulted mid-`load_world`.
- **Server crashes:** `VulkanRHI vkQueueSubmit … VK_ERROR_DEVICE_LOST`, then signal 11, after ~60+ clips in a
  batch. It is not a scene bug, and the GPU is healthy afterwards. All later clips fail with RPC time-outs. Restart
  the server and resume with `--skip-existing` (manifest rendering skips existing clips too). The server also died
  once when a session ended. If a script times out, check the server first.
- **Never trim during a render.** `trim_start.py` runs 6 ffmpeg jobs in parallel. Running it while a batch rendered
  into the same folder hung a render at 0 % CPU. Trim after the batch.
- **Shell loops:** use `< /dev/null` on the python call, or the script reads the rest of the loop's input.
  `pgrep -f <script>` also matches the waiting `bash -c` line itself.
- **Sensors:** call `sensor.stop()` before the session is destroyed, or the script aborts at exit after writing
  the videos.
- **Cost:** a clip takes roughly 3–5 min with both views. The server used ~31 GB of the RTX 5090's 32.6 GB VRAM
  during batches, so don't plan other GPU work alongside one. JPG frames are ~270 KB each (~300 MB per camera per
  minute). The dataset uses `--frames none`.
- **Evidence before declaring a fix:** `stuck_check.py`, `cctv_check.py`, `view_check.py` (aim ≥ ~20 m ahead,
  ≤ ~35°, ≥ 4 s in view), plus extracted frames looked at by eye. `view_check` can't see occlusion by poles or trees.

---

## 8. Per-scene notes

- **abnormal_person_behavior:** stagger (`kit.sway`), then a `Fall`. Bystanders keep strolling until their reaction
  delay. ClearNight on Town05 was too dark to see the collapse, so avoid night presets here.
- **av_dead_end** (standalone): closure built from barrier props, ego is the 4th AV. Overflow cars leave their
  BasicAgent within 14 m of the entry. Obstacles are filtered to the car's own side of the street, K-turns start
  only deep in the street (`along > 0.6 · span`), and inbound capacity = `span // 7 m − 1`. `Street` uses local
  frames along a centreline (curved roads). Town03 road 19 has `ignore_lights=True`: with ⅓ light cycles only ~2
  cars cleared each green and the ego never arrived. A missing pass-by destination raises instead of silently
  falling back.
- **bag_theft:** hand-held bags only (briefcase, shopping bag), via `PropOnHand`. The snatch triggers at < 0.9 m.
  `CCTV_FROM = 'hi'`. The thief tails the victim as an Idler follower, and the victim stops instead of ramming.
- **bike_collision** (test-only): mode by seed parity (`--mode` overrides): bike hits pedestrian / car rear-ends
  cyclist. The bike aims at the pedestrian's crossing line projected on its path: on curved Town10HD the lane point
  at the crossing was elsewhere, and the bike missed by 1.4 m. car_bike plans the ego 10 m further back, because
  the ego otherwise passed the sliding bike 2.2 s after impact. Remaining: the bike falls as a stiff unit.
- **child_abduction** (was person_being_carried, then kid_occlusion; `SEED_NAME` kept): `Carry` holds the child in
  front, or at the side/behind when the front position is over the road. The abductor runs off along the sidewalk
  and waits at corners, and the guardian stops 1.5 m short.
- **child_chase_game** (standalone, street by design): children dart between sidewalk and street (~45 % of frames
  in the street).
  - Street waypoints the ego is approaching (20 m before to 6 m past, |lat| < 3 m) become the same point on the
    sidewalk (`game_target` / `ego_near`), so the kids wait on the kerb (`ego_yields`). The ego once stopped on top
    of a waypoint and the kids ran into its bumper.
  - A waypoint is skipped after 2.5 s without progress.
  - At game end the children step back onto the sidewalk.
  - Nominal: scripted stroll ≥ 1.0 m from the kerb (§3).
- **child_running_from_guardian:** child 3.8–4.6 m/s, parent 3.0–3.6 m/s (overlapping speed ranges gave a catch
  after ~1 s). The child stops after 8–12 m. Parent line `max(d − 0.6, −(walk_w − 0.25))`, child within 0.6 m of
  it. `into_street` is forced False (the draw is kept). After the catch both return to the sidewalk.
- **crowd_chaos:** sidewalk route only (the street draw is kept but unused). Each person flees on their own line
  for its flee time + `EXTRA_RUN` (5 s), walks ~2.5 s, then stops and looks back. At intersections runners turn
  right onto the cross street's sidewalk (left if right is the street). The most launch/jam-prone scene: check
  `walker_launches_reset`.
- **cyclist_bag_abandonment:** right side (with the ego) or left + mirrored (toward the ego in the oncoming lane).
  - **Drop timing:** `key()` used to assume constant speed, but the bike starts from rest, rides the last 6 m at
    6 km/h, stops and waits. Real drops came 2.1–5.6 s late, with the ego beside or past the bike.
  - Now the bag goes down when the ego is within `view_dist()` of it along its route: ≥ 25 m, or far enough to put
    the bag within 25° of the dashcam axis (~38 m on Town03's far side). Fallback: 8 s after the stop. Until then
    the scene sets `ego.cap_s`, and `EgoCar` eases to a hold at that route point (2.1–3.5 s holds). `key()` +7 s,
    `AFTER` 31 s. Result: drop 25–40 m ahead, 6 s in view.
  - In multi_scene the components get no `self.ego`, so this gate and hold are off there.
- **cyclist_hazard:** oncoming cyclist on the far gutter line (outer edge of the *outermost* oncoming lane,
  0.55 m in; the inner lane put it 5–7 m from the kerb on 4-lane roads).
  - `_stumble` alternates between the kerb line and 1.2–2.3 m into the road. Each leg aims 2.5 m past its line,
    because pure pursuit eases in too slowly. Steering jerks, speed surges and a near-fall stop on top.
  - Street-lurch variant only for seeds % 10 in (3, 6), ~5 s on the road. Never in the ego's lane.
  - Cruise ×1.2, `max_thr` 0.8.
  - Checks: `bike_check.py`, `swerve_check.py`.
- **multi_scene:** 2 components (35 %: 3) from 9 sidewalk classes, each with its own side/mirror view, plus
  `ShiftedSite` (28 m) for a second event on the same sidewalk. `_space_out()` places each component ≥ `MIN_GAP`
  = 15 m past the previous one. Without it, a chase and a collapse 3.3 m apart played out together, the second beside
  the ego. Later components are delayed using `EGO_SPEED_EFF` = 0.8 (the ego averages ~80 % of its target between
  events). Check with `multi_check.py`. Adding a class to `POOL` changes future draws.
- **object_drop:** 3 boxes held `front` with `lift`, so the pile rises above the walker's head. The walker uses the
  road-side walking line, and the boxes fall into the gutter with a staggered drop. Along-road spacing −0.3–0,
  0.75–0.95, 1.75–2.1 m: closer spacing overlapped the 0.65 m boxes into one block (props don't collide). The
  boxes are not ego hazards, so the ego drives past them.
- **person_being_carried** (test-only, two porters; `SEED_NAME = 'two_person_carry'`): three adults stop, and the
  outer two lift the middle one to horizontal (pitch 0→88° in 0.9–1.3 s) and carry them at 0.8–1.05 m/s. Track
  roles must not start with `car` (`person_carried`, `porter_*`): `stuck_check.py` treats `car*` roles as vehicles
  and skipped them. Remaining: stiff body, swinging arms.
- **police_chase:** police skins from `POLICE_IDS`. Before the sprint, everyone strolls (Idler), then a 2–4 s `walk`
  phase, then the sprint; officers react 0.3–0.8 s later. This replaced 12–18 s of standing frozen. Sidewalk route
  only, with swerve lines inside `walk_w`. The suspect is cornered at the block end.
- **unattended_bag:** trolley case (`roll` grip), set down upright with `Lower`. Drop point 2 s of walking earlier
  (`--drop-earlier`, default 2.0) so the walk-up fits the ego's approach.
- **vehicle_pedestrian_collision:** crossing from either side, never mirrored; crosses kerb-to-kerb + 2 m, then
  walks on. `ONCOMING = 0`, `CLEAR_OPP_LANE = True`. Impact model as in §4. CCTV focus starts 10 m before the
  crossing. Remaining: the lying pedestrian vanishes ~14 s after impact, and impact speed (40–46 km/h) is above the
  drawn 25–35 km/h because of speed sync.

---

## 9. Tried and did not work

- **dog_leaving_owner:** the prebuilt 0.9.16 has no animal blueprints. The only route is a source build of CARLA
  + its Unreal Engine 4.26 fork with an imported, rigged dog registered as a walker blueprint (~200 GB of disk,
  Epic/GitHub access to the engine fork, a licensed animated model). That work was planned but not finished, so the
  label is not in the dataset.
- **Custom OpenDRIVE roads** (`--xodr`, an `xodr_gen` road generator, `child_chase_game.py --site custom`): CARLA
  builds a drivable world from the file, but it is untextured (road and sidewalk the same white, grey boundary
  walls). It has no spawn points (no background traffic), and the generated meshes are **invisible to the depth and
  semantic-segmentation cameras** (a seg frame was 96 % sky). That makes it useless as CARLA ground truth, so
  stock towns are used.
- **Cosmos-Transfer2.5 re-styling:** the prep path works (`--control-cams`, `scenes/cosmos_prep.py` writes input,
  depth, segmentation and edge videos, and the model runs on an RTX 5090). Inference was blocked because it needs
  a gated guardrail model whose licence had not been accepted on Hugging Face. On generated OpenDRIVE roads only edge
  or blur controls would work (see above).
- **Things that looked right but weren't:**
  - placing props on hand bones (§1);
  - scaling only the red light time (§2);
  - a ray-based ground probe for falls (it hit the walker's own capsule, and the body floated ~1.5 m up; the ground
    is now location z − capsule half-height);
  - jump-based kerb recovery (doesn't lift onto high kerbs);
  - a fixed trigger distance (`TRIGGER_DIST`, legacy);
  - 2.2 m hazard corridor;
  - crowd pile-ups at block ends without a launch guard.
