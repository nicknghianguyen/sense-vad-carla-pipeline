# Customizing renders

Everything here is **optional and off by default**: without these flags a clip renders exactly as before (checked:
same frame count, labels and tracks to the centimetre). When any is used, `labels.json` gets a `customization` block
with the flags, the final weather values, and a list of every extra output, and `trim_start.py` trims the extra
outputs along with the videos. The flags work on every scene, kit-based or standalone.

First ask the server what it has (names, attributes, defaults); nothing in this file needs to be guessed:
```bash
cd scenes
python3 list_options.py               # maps, weather presets, sensor types, blueprint counts, lights
python3 list_options.py --sensors     # every sensor type with its settable attributes and defaults
python3 list_options.py --blueprints  # every vehicle, walker (age, gender) and prop
```

## 1. Extra sensors: `--rig FILE.json` (repeatable)
A rig file lists sensors to add to a clip:
```json
{"sensors": [
  {"name": "ego_instance", "type": "camera.instance_segmentation", "mount": "ego", "format": "png"},
  {"name": "bev", "type": "camera.rgb", "mount": "ego", "transform": {"z": 35, "pitch": -90}, "attributes": {"fov": 70}},
  {"name": "cctv2", "type": "camera.rgb", "mount": "cctv", "transform": {"x": 12, "yaw": 160}},
  {"name": "lidar", "type": "lidar.ray_cast", "mount": "ego", "transform": {"z": 2.4}, "attributes": {"channels": 64}}
]}
```
- `name`: output folder in the clip (not `ego` / `cctv`); `type`: a sensor blueprint (with or without `sensor.`).
- `mount`: `ego` (attached to the ego car; a camera without `transform` sits at the dashcam pose), `cctv` (relative
  to the pole camera: x forward, y right, z up of the CCTV, angles added; no `transform` = same pose), or `world`
  (absolute map coordinates).
- `transform`: `x, y, z` (m), `pitch, yaw, roll` (deg). `attributes`: any blueprint attribute (`list_options.py
  --sensors`); image size and fov default to the scene's `--width/--height/--fov`.
- `format` (cameras): `video` (mp4) or `png` (raw lossless frames; the default for non-RGB cameras), `npy` for
  optical flow (raw float16 flow per frame + an mp4), `npz` for DVS (raw events per frame + an mp4).

| Type | Output in `<clip>/<name>/` | Notes |
|---|---|---|
| `camera.rgb` | `video.mp4` | extra views; any look via attributes |
| `camera.depth` | `frames/NNNNNN.png` (raw) or `video.mp4` (log depth) | metres = (R + 256 G + 65536 B) / (256^3 - 1) * 1000 |
| `camera.semantic_segmentation` | raw PNG (class tag in R) or `video.mp4` (Cityscapes palette) | |
| `camera.instance_segmentation` | raw PNG: R = class tag, G + 256 B = CARLA actor id | match against `boxes.json` / labels track ids |
| `camera.normals` | `video.mp4` or PNG | surface normals |
| `camera.optical_flow` | `video.mp4` (colour-coded) [+ `data/NNNNNN.npy`] | flow in pixels, float16 |
| `camera.dvs` | `video.mp4` (red = brighter, blue = darker) [+ `data/NNNNNN.npz`] | event camera |
| `camera.cosmos_visualization` | `video.mp4` | the control view CARLA made for NVIDIA Cosmos |
| `lidar.ray_cast` | `NNNNNN.npy` (N x 4: x, y, z, intensity; sensor frame) | `rotation_frequency` defaults to one sweep per frame |
| `lidar.ray_cast_semantic` | `NNNNNN.npy` (x, y, z, cos, obj_idx, obj_tag) | obj_idx = actor id |
| `other.radar` | `NNNNNN.npy` (N x 4: velocity, azimuth, altitude, depth) | |
| `other.imu`, `other.gnss` | `data.csv` (one row per frame) | the first frames after spawn have spikes (trimmed anyway) |
| `other.collision`, `other.lane_invasion`, `other.obstacle` | `events.json` (frame + details) | ego-mounted only |
Not supported: `other.rss`, `other.v2x*` (no use for video data).

Example rigs in `rigs/`:
| File | Contents |
|---|---|
| `gt_cameras.json` | dashcam depth, segmentation (raw + viewable), instance segmentation, normals, optical flow; CCTV segmentation |
| `surround.json` | rear and side cameras, a bird's-eye view above the ego, a second CCTV looking back |
| `lidar_imu.json` | 64-channel LiDAR, semantic LiDAR, radar, IMU, GNSS, collision, lane invasion, obstacle |
| `cctv_look.json` | a second, cheap-looking CCTV (wide lens, distortion, vignette, blur, overexposure) |
| `event_camera.json` | DVS event camera |

Cost, measured on one bag_theft clip (883 frames) with all five rigs plus `--boxes`: 4.5 min (vs 40-90 s plain),
1.7 GB. The large outputs are raw depth PNGs (~600 MB), LiDAR (~300-450 MB each) and DVS events (~180 MB); videos are
3-45 MB each. `--control-cams` (the older flag) is the same as a depth + segmentation rig named `ego_depth`,
`ego_seg`.

## 2. 2D boxes: `--boxes`
Writes `boxes.json`: for every RGB camera (main and rig) and every frame, `[actor_id, x1, y1, x2, y2, visible_px]`
for each walker, vehicle and prop within 80 m (`--boxes-max-dist`) whose 3D box is fully in front of the camera.
`visible_px` comes from a hidden instance-segmentation camera at the same pose (boxes with 0 visible pixels are
dropped, so fully hidden actors don't appear). `actors` maps ids to the blueprint and a role: kit scenes give the
scene's role names (thief, victim, bag, ego, ...); otherwise the actor's `role_name` (`ego`, `pedestrian`,
`autopilot`).
```bash
python3 bag_theft.py --seed 3 --view both --frames none --no-display --out /tmp/b --boxes
python3 boxes_to_coco.py /tmp/b/bag_theft/anomaly_003 --camera cctv --roles thief,victim,bag --anomaly-only --draw 3
```
`boxes_to_coco.py` writes COCO (`coco_<camera>.json`; categories pedestrian, vehicle, bicycle, motorcycle, prop) and
`--draw N` saves N frames with the boxes drawn into `<clip>/boxes_preview/`, to check by eye. Run `trim_start.py`
before the export (it trims `boxes.json` with the videos) so the COCO frame ids match the trimmed videos. Boxes partly behind the camera are skipped, and a
box covers the whole actor even when part of it is occluded (use `visible_px` to filter).

## 3. Camera look and mounts
- `--cam-attr NAME.key=value` (repeatable) sets a camera blueprint attribute. `NAME` = `ego`, `cctv`, a rig sensor
  name, or `all` (every camera that has that attribute). RGB attributes include `motion_blur_intensity`,
  `exposure_mode` / `exposure_compensation`, `shutter_speed`, `iso`, `fstop`, `gamma`, `bloom_intensity`,
  `lens_flare_intensity`, `chromatic_aberration_intensity`, `lens_k` / `lens_kcube` (distortion),
  `lens_circle_falloff` (vignette), `temp` / `tint` (white balance), `enable_postprocess_effects`.
  Example: `--cam-attr ego.motion_blur_intensity=0.8 --cam-attr cctv.lens_k=-0.4`.
- `--ego-cam x,y,z,pitch`: dashcam mount on the ego car (default `0.6,0,1.7,-5`).
- Already in every scene: `--width --height --fov`, `--cctv-mode auto|legacy`, `--cctv-height`, `--cctv-back`,
  `--cctv-yaw`, `--cctv-pitch`, `--cctv-fov`, `--ego-model`, `--headlights auto|low|high|off`, `--fps`, `--sim-dt`
  (slow motion), `--frames jpg|png|none`.

## 4. Weather, time of day, lights
- `--weather NAME`: the 18 presets of the random pool, or any `carla.WeatherParameters` preset (e.g. `DustStorm`,
  `MidRainSunset`, `WetCloudySunset`, the `*Night` variants).
- `--weather-param key=value` (repeatable) changes one value of the chosen preset: `sun_altitude_angle` (time of
  day: 90 noon, ~5 dusk, < 0 night), `sun_azimuth_angle`, `cloudiness`, `precipitation`, `precipitation_deposits`
  (puddles), `wetness`, `wind_intensity`, `fog_density`, `fog_distance`, `fog_falloff`, `scattering_intensity`,
  `mie_scattering_scale`, `rayleigh_scattering_scale`, `dust_storm`. The final values go into
  `labels.json` (`customization.weather_values`). Headlights follow the preset (`--headlights` to force them).
- Lights. CARLA switches street lamps on by itself when the weather is dark (default lamp intensities vary from
  20,000 to 600,000 lm).
  - `--light-scale X` multiplies every street lamp's own intensity (and building lights with
    `--building-lights on`). Measured at night on Town10HD: mean dashcam brightness 13 → 44 with `--light-scale 4`,
    pedestrians on the sidewalk clearly visible. The way to rescue night clips that are too dark.
  - `--street-lights on|off`, `--building-lights on|off` force a light group. `off` gives a near-black street at
    night (brightness 13 → 0.5).
  - After a clip that changed lights, the map is reloaded (~4 s): the light manager does not switch lamps back on
    by itself, so restoring saved on/off states would leave every lamp off for the next clip.
- Changing the weather of a seed does not change its random draws in kit scenes (people and timing stay the
  same). The two standalone scenes always need `--weather` given (letting them draw it changes the clip).

## 5. Maps, layers, traffic, new sites
- `--opt-map` loads the layered `<Town>_Opt` map (same roads); `--hide-layers ParkedVehicles,Foliage,...` unloads
  layers on it (`Buildings, Decals, Foliage, Ground, ParkedVehicles, Particles, Props, StreetLights, Walls`).
  Checked on Town10HD: `ParkedVehicles,Foliage,Props` removes the palm trees, hedges, planters and benches; the
  scene and traffic stay the same. After the clip the map is reloaded (~4 s) to bring the layers back, because
  reloading the `Props` layer through the API crashes the 0.9.16 server.
- Traffic: `--bg-walkers N`, `--bg-vehicles N`, `--oncoming N` (kit scenes) and `--bg-vehicle-filter 'vehicle.mini.*'`
  for the background car models. A filter changes which models are drawn, so the traffic differs from the
  unfiltered clip; the scene's people and timing (drawn before the traffic) don't change.
- New sites: `python3 site_scan.py Town04` ranks straight-ish roads with sidewalks in a town (offline, from its
  OpenDRIVE file) and prints `SIDEWALK_SITES` rows for `kit.py`. Add a row (not to `SITE_ORDER`, which defines the
  released seed-to-site rule), use it with `--site <name>`, check it with `--preview`, measure the clear walkway
  (`walk_w`) and run the checks. Installed towns: Town01-05 and Town10HD (and their `_Opt` versions); Town06, 07,
  11, 12, 13, 15 need CARLA's AdditionalMaps package.
- Custom roads (experimental): `xodr_gen.py OUT.xodr` writes a 3-road OpenDRIVE street; `child_chase_game.py
  --xodr OUT.xodr --site custom` renders on it. The generated world is untextured grey geometry, has no spawn points
  for traffic, and is invisible to depth / segmentation cameras. Fine for layout tests, not for dataset clips.

## 6. Recorder and replay (experimental): `--record-log`, `replay_render.py`
`--record-log` saves CARLA's recorder file `recording.log` next to the clip (~27 MB for a 45 s clip) and stores
`frame0_offset_s` (where frame 0 starts in the log) and `ego_actor_id` in `labels.json`. `replay_render.py` replays
it and renders new views of the same motion, without re-simulating:
```bash
python3 replay_render.py <clip> --out <new clip> --weather ClearNight --rig ../rigs/surround.json [--boxes]
```
The new clip gets its own `labels.json` (the original labels and tracks, the new cameras) and `replay_check.json`
(how far the replayed ego is from the original track). Measured on bag_theft seed 3: mean 4 mm, max 0.15 m over
883 frames; pedestrians, the stolen bag and traffic replay in place; a replay with 6 cameras took ~2 min. Limits:
nothing in the scene can change (only how it is observed); walker animation and held props follow the recorded
poses, so check a few frames; the first frame can be one tick off (`--lead-ticks`). The same log feeds CARLA's own
Cosmos exporter ([COSMOS.md](COSMOS.md)).

## 7. Not possible with the prebuilt CARLA 0.9.16
- New 3D assets (animals, custom props or vehicles): needs a CARLA source build and the Unreal editor.
- Ragdoll physics or posing walker bones (`get_bones()` is static): use the kit's `Fall`, `Carry`, `PropOnHand`.
- Textured custom roads from OpenDRIVE (see section 5).
