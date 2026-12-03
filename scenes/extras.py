"""Optional render extras for every scene (all off by default).

With none of these flags given, a render is the same as without this module: no extra actors, no extra random
draws, no change to labels.json. When any is used, labels.json gets a `customization` block that lists the flags,
the final weather values and every extra output, so a clip documents how it was made.

Flags (added to every scene by scene_utils.base_argparser):
  --rig FILE.json              (repeatable) extra sensors: cameras of any type, LiDAR, radar, IMU, GNSS, event sensors
                               (format in docs/CUSTOMIZE.md; examples in rigs/)
  --cam-attr NAME.key=value    set a camera blueprint attribute (repeatable). NAME = ego | cctv | all | a rig
                               sensor name. Example: --cam-attr ego.motion_blur_intensity=0.8
  --ego-cam x,y,z,pitch        dashcam mount relative to the ego car (default 0.6,0,1.7,-5)
  --weather-param key=value    change one value of the chosen weather preset (repeatable), e.g.
                               sun_altitude_angle=5 fog_density=40
  --street-lights on|off       force the street lights (default: CARLA's own day/night behaviour)
  --building-lights on|off     same for building lights
  --light-scale X              multiply every street lamp's own intensity (and building lights with
                               --building-lights on); 2-4 brightens night streets
  --hide-layers A,B            unload map layers (ParkedVehicles, Foliage, Props, Decals, StreetLights, Buildings,
                               Walls, Particles, Ground); works on the *_Opt maps only, so use with --opt-map
  --opt-map                    load the layered <Town>_Opt version of the scene's town
  --bg-vehicle-filter PATTERN  blueprint filter for background traffic (e.g. 'vehicle.tesla.*')
  --boxes                      write boxes.json: per-frame 2D boxes of walkers, vehicles and props in every RGB
                               camera, with visible-pixel counts from a hidden instance-segmentation camera
  --record-log                 save CARLA's recorder log (recording.log) next to the clip, for replay_render.py
"""

import csv
import json
import math
from pathlib import Path

import carla
import numpy as np

ARGS = None            # the parsed args of the current scene (set by scene_utils.base_argparser)
RUN_DIR = None         # the clip folder (set by scene_utils.run_dir)
CUSTOM_META = {}       # written to labels.json['customization'] when non-empty

CAMERA_KINDS = ('rgb', 'depth', 'semantic_segmentation', 'instance_segmentation', 'normals', 'optical_flow',
                'dvs', 'cosmos_visualization')
STREAM_KINDS = ('lidar.ray_cast', 'lidar.ray_cast_semantic', 'other.radar', 'other.imu', 'other.gnss')
EVENT_KINDS = ('other.collision', 'other.lane_invasion', 'other.obstacle')
LAYERS = ('Buildings', 'Decals', 'Foliage', 'Ground', 'ParkedVehicles', 'Particles', 'Props', 'StreetLights', 'Walls')
WEATHER_KEYS = ('cloudiness', 'precipitation', 'precipitation_deposits', 'wind_intensity', 'sun_azimuth_angle',
                'sun_altitude_angle', 'fog_density', 'fog_distance', 'fog_falloff', 'wetness', 'scattering_intensity',
                'mie_scattering_scale', 'rayleigh_scattering_scale', 'dust_storm')


# ── CLI ───────────────────────────────────────────────────────────────────────

def add_args(ap):
    g = ap.add_argument_group('extras (all off by default; see docs/CUSTOMIZE.md)')
    g.add_argument('--rig', action='append', default=[], help='JSON file with extra sensors (see rigs/; repeatable)')
    g.add_argument('--cam-attr', action='append', default=[], metavar='NAME.key=value',
                   help='camera blueprint attribute; NAME = ego | cctv | all | rig sensor name (repeatable)')
    g.add_argument('--ego-cam', default=None, metavar='x,y,z,pitch', help='dashcam mount (default 0.6,0,1.7,-5)')
    g.add_argument('--weather-param', action='append', default=[], metavar='key=value',
                   help='override one weather value, e.g. sun_altitude_angle=5 (repeatable)')
    g.add_argument('--street-lights', choices=['on', 'off'], default=None)
    g.add_argument('--building-lights', choices=['on', 'off'], default=None)
    g.add_argument('--light-scale', type=float, default=None,
                   help="multiply each street lamp's intensity (defaults vary 20k-600k lm per lamp)")
    g.add_argument('--hide-layers', default=None, help='comma list of map layers to unload (needs --opt-map): '
                   + ','.join(LAYERS))
    g.add_argument('--opt-map', action='store_true', help='load the layered <Town>_Opt map')
    g.add_argument('--bg-vehicle-filter', default=None, help="background traffic blueprint filter, e.g. 'vehicle.mini.*'")
    g.add_argument('--boxes', action='store_true', help='write boxes.json (2D boxes per RGB camera and frame)')
    g.add_argument('--boxes-max-dist', type=float, default=80.0, help='skip actors farther than this (m)')
    g.add_argument('--record-log', action='store_true', help='save the CARLA recorder log next to the clip')
    return ap


def arg(name, default=None):
    return getattr(ARGS, name, default) if ARGS is not None else default


def used_flags(args):
    """The extras flags that differ from their defaults."""
    out = {}
    for k, default in (('rig', []), ('cam_attr', []), ('ego_cam', None), ('weather_param', []),
                       ('street_lights', None), ('building_lights', None), ('light_scale', None),
                       ('hide_layers', None), ('opt_map', False), ('bg_vehicle_filter', None), ('boxes', False),
                       ('record_log', False)):
        v = getattr(args, k, default)
        if v != default:
            out[k] = [str(Path(x).resolve()) for x in v] if k == 'rig' else v
    return out


def _kv(items, what):
    out = {}
    for it in items:
        if '=' not in it:
            raise SystemExit(f'{what}: expected key=value, got {it!r}')
        k, v = it.split('=', 1)
        out[k.strip()] = v.strip()
    return out


# ── hooks called from scene_utils ────────────────────────────────────────────

def map_name(args):
    """--opt-map: the layered version of the town."""
    if getattr(args, 'opt_map', False) and not args.town.endswith('_Opt'):
        args.town = args.town + '_Opt'
    return args.town


def weather(name, w):
    """Apply --weather-param on top of the chosen preset. Returns the WeatherParameters to use."""
    over = _kv(arg('weather_param', []), '--weather-param')
    if not over:
        return w
    vals = {k: getattr(w, k) for k in WEATHER_KEYS if hasattr(w, k)}
    for k, v in over.items():
        if k not in vals:
            raise SystemExit(f'--weather-param: unknown key {k!r}; valid: {", ".join(vals)}')
        vals[k] = float(v)
    nw = carla.WeatherParameters(**vals)
    CUSTOM_META['weather_preset'] = name
    CUSTOM_META['weather_values'] = {k: round(float(v), 3) for k, v in vals.items()}
    return nw


def ego_cam(default):
    s = arg('ego_cam')
    if not s:
        return default
    p = [float(x) for x in s.split(',')]
    if len(p) != 4:
        raise SystemExit('--ego-cam: expected x,y,z,pitch')
    CUSTOM_META['ego_camera_mount'] = {'x': p[0], 'y': p[1], 'z': p[2], 'pitch': p[3]}
    return carla.Transform(carla.Location(x=p[0], y=p[1], z=p[2]), carla.Rotation(pitch=p[3]))


def camera_attrs(bp, name):
    """--cam-attr for camera `name`: 'all.' applies to every camera that has the attribute."""
    for item in arg('cam_attr', []):
        if '=' not in item or '.' not in item.split('=', 1)[0]:
            raise SystemExit(f'--cam-attr: expected NAME.key=value, got {item!r}')
        key, val = item.split('=', 1)
        target, attr = key.split('.', 1)
        if target not in ('all', name):
            continue
        if not bp.has_attribute(attr):
            if target == 'all':
                continue
            valid = sorted(a.id for a in bp if a.is_modifiable)
            raise SystemExit(f'--cam-attr {item}: {bp.id} has no attribute {attr!r}; valid: {", ".join(valid)}')
        bp.set_attribute(attr, val)


def on_enter(sess):
    """Inside SyncSession.__enter__: lights, map layers, recorder."""
    args, world = sess.args, sess.world
    sess._extras = {}
    flags = used_flags(args)
    if flags:
        CUSTOM_META['flags'] = flags
    layers = [l.strip() for l in (args.hide_layers or '').split(',') if l.strip()] if hasattr(args, 'hide_layers') else []
    if layers:
        if not world.get_map().name.endswith('_Opt'):
            print('WARNING: --hide-layers only works on *_Opt maps; add --opt-map')
        for l in layers:
            if l not in LAYERS:
                raise SystemExit(f'--hide-layers: unknown layer {l!r}; valid: {", ".join(LAYERS)}')
            world.unload_map_layer(getattr(carla.MapLayer, l))
        sess._extras['layers'] = layers
        world.tick()
    scale = getattr(args, 'light_scale', None)
    for group, flag in ((carla.LightGroup.Street, 'street_lights'), (carla.LightGroup.Building, 'building_lights')):
        mode = getattr(args, flag, None)
        scaled = bool(scale) and (group == carla.LightGroup.Street or mode == 'on')
        if mode is None and not scaled:
            continue
        lm = world.get_lightmanager()
        lights = lm.get_all_lights(group)
        inten = [l.intensity for l in lights]
        sess._extras['reload'] = True          # restored by reloading the map (after_exit)
        lm.set_day_night_cycle(False)
        if mode == 'on':
            lm.turn_on(lights)
        elif mode == 'off':
            lm.turn_off(lights)
        if scaled and mode != 'off':
            lm.set_intensities(lights, [i * scale for i in inten])
        CUSTOM_META.setdefault('lights', {})[flag] = {'mode': mode or 'default', 'scale': scale if scaled else None,
                                                      'n': len(lights)}
    if getattr(args, 'record_log', False) and RUN_DIR is not None:
        path = (Path(RUN_DIR) / 'recording.log').resolve()
        sess.client.start_recorder(str(path), True)
        sess._extras['recorder_t0'] = world.get_snapshot().timestamp.elapsed_seconds
        CUSTOM_META['record_log'] = {'file': path.name}


def on_exit(sess):
    ex = getattr(sess, '_extras', None)
    if not ex:
        return
    if 'recorder_t0' in ex:
        sess.client.stop_recorder()


def after_exit(sess):
    """At the very end of SyncSession.__exit__ (actors destroyed, settings restored): bring hidden map layers back
    and changed lights by reloading the map. load_map_layer(Props) segfaults the CARLA 0.9.16 server, and the light
    manager does not switch lamps back on by itself (restoring saved on/off states left every street lamp off at
    night), while a reload (~4 s) restores both, so the next clip starts from the default map."""
    ex = getattr(sess, '_extras', None)
    if ex and (ex.get('layers') or ex.get('reload')):
        name = sess.world.get_map().name.split('/')[-1]
        sess.client.load_world(name)
        print(f'[extras] reloaded {name} to restore the default map layers and lights')


# ── sensor rig ────────────────────────────────────────────────────────────────

def _tf(d, base=None):
    d = d or {}
    loc = carla.Location(x=d.get('x', 0.0), y=d.get('y', 0.0), z=d.get('z', 0.0))
    rot = carla.Rotation(pitch=d.get('pitch', 0.0), yaw=d.get('yaw', 0.0), roll=d.get('roll', 0.0))
    if base is None:
        return carla.Transform(loc, rot)
    # relative to a fixed pose (the CCTV): location in its frame, angles added
    return carla.Transform(base.transform(loc), carla.Rotation(pitch=base.rotation.pitch + rot.pitch,
                                                                yaw=base.rotation.yaw + rot.yaw,
                                                                roll=base.rotation.roll + rot.roll))


def load_rig(path):
    doc = json.loads(Path(path).read_text())
    sensors = doc['sensors'] if isinstance(doc, dict) else doc
    names = set()
    for s in sensors:
        if 'name' not in s or 'type' not in s:
            raise SystemExit(f'--rig {path}: every sensor needs "name" and "type"')
        if s['name'] in names or s['name'] in ('ego', 'cctv'):
            raise SystemExit(f'--rig {path}: duplicate or reserved sensor name {s["name"]!r}')
        names.add(s['name'])
    return sensors


def add_rig(sess, ego, cctv_tf, ego_tf):
    """Spawn the --rig sensors, plus the hidden instance cameras --boxes needs. Called at the end of add_views."""
    args = sess.args
    sess.converters, sess.streams, sess.events, sess.hidden = {}, {}, {}, set()
    outputs = {}
    sensors = [s for path in (getattr(args, 'rig', None) or []) for s in load_rig(path)]
    if len({s['name'] for s in sensors}) != len(sensors):
        raise SystemExit('--rig: the same sensor name appears in two rig files')
    for s in sensors:
        typ = s['type'] if s['type'].startswith('sensor.') else 'sensor.' + s['type']
        short = typ[len('sensor.'):]
        mount = s.get('mount', 'ego')
        attrs = {k: str(v) for k, v in (s.get('attributes') or {}).items()}
        fmt = s.get('format')
        if mount == 'ego':
            parent = ego
            tf = _tf(s['transform']) if 'transform' in s else (ego_tf if short.startswith('camera.') else carla.Transform())
        elif mount == 'cctv':
            parent, tf = None, _tf(s.get('transform'), base=cctv_tf)
        elif mount == 'world':
            parent, tf = None, _tf(s.get('transform'))
        else:
            raise SystemExit(f'rig sensor {s["name"]}: mount must be ego | cctv | world')
        name = s['name']
        if short.startswith('camera.'):
            kind = short[len('camera.'):]
            if kind not in CAMERA_KINDS:
                raise SystemExit(f'rig sensor {name}: unknown camera type {typ}')
            fov = attrs.pop('fov', None) or (getattr(args, 'cctv_fov', None) if mount == 'cctv' else None)
            fmt = fmt or ('video' if kind in ('rgb', 'optical_flow', 'dvs', 'cosmos_visualization') else 'png')
            raw = kind not in ('rgb',) and fmt == 'png'
            cam = sess.add_camera(name, tf, attach_to=parent, fov=float(fov) if fov else None, kind=kind,
                                  attrs=attrs, raw=raw)
            conv = _converter(kind, fmt, name)
            if conv is not None:
                sess.converters[name] = conv
            outputs[name] = {'type': typ, 'mount': mount, 'format': fmt,
                             'files': f'{name}/frames/NNNNNN.png' if raw else f'{name}/video.mp4'}
            if fmt in ('npy', 'npz'):
                outputs[name]['files'] = f'{name}/video.mp4 + {name}/data/NNNNNN.{fmt}'
        elif short in STREAM_KINDS:
            bp = sess.world.get_blueprint_library().find(typ)
            if short.startswith('lidar') and 'rotation_frequency' not in attrs:
                attrs['rotation_frequency'] = str(round(1.0 / args.sim_dt, 3))     # one full sweep per frame
            _set_attrs(bp, attrs, name)
            sensor = sess.register(sess.world.spawn_actor(bp, tf, attach_to=parent))
            import queue
            q = queue.Queue()
            sensor.listen(q.put)
            sess.streams[name] = (sensor, q, _StreamWriter(name, short))
            outputs[name] = {'type': typ, 'mount': mount,
                             'files': f'{name}/data.csv' if short in ('other.imu', 'other.gnss') else f'{name}/NNNNNN.npy'}
        elif short in EVENT_KINDS:
            if parent is None:
                raise SystemExit(f'rig sensor {name}: {typ} must be mounted on the ego')
            bp = sess.world.get_blueprint_library().find(typ)
            _set_attrs(bp, attrs, name)
            sensor = sess.register(sess.world.spawn_actor(bp, tf, attach_to=parent))
            log = []
            sensor.listen(lambda e, log=log, short=short: log.append(_event_row(e, short)))
            sess.events[name] = (sensor, log)
            outputs[name] = {'type': typ, 'mount': mount, 'files': f'{name}/events.json'}
        else:
            raise SystemExit(f'rig sensor {name}: {typ} is not supported (see docs/CUSTOMIZE.md)')
        print(f'[rig] {name}: {typ} on {mount}')
    if getattr(args, 'boxes', False):
        for cam_name in list(sess.cameras):
            if cam_name in sess.raw_cams or cam_name in sess.converters or cam_name in sess.hidden:
                continue
            tf, parent, fov = sess.cam_spawn[cam_name]
            sess.add_camera(cam_name + '__inst', tf, attach_to=parent, fov=fov, kind='instance_segmentation', raw=True)
            sess.hidden.add(cam_name + '__inst')
        sess.boxes = {}
    if outputs:
        CUSTOM_META['outputs'] = outputs


def _set_attrs(bp, attrs, name):
    for k, v in attrs.items():
        if not bp.has_attribute(k):
            valid = sorted(a.id for a in bp if a.is_modifiable)
            raise SystemExit(f'rig sensor {name}: {bp.id} has no attribute {k!r}; valid: {", ".join(valid)}')
        bp.set_attribute(k, v)


def _converter(kind, fmt, name):
    """carla sensor data -> BGR array for the mp4 (None = plain RGB image)."""
    if kind == 'rgb':
        return None
    if kind == 'optical_flow':
        def conv(img, i, run):
            if fmt == 'npy':
                a = np.frombuffer(img.raw_data, dtype=np.float32).reshape(img.height, img.width, 2)
                _save(run, name, i, 'npy', a.astype(np.float16))
            c = img.get_color_coded_flow()
            return np.frombuffer(c.raw_data, dtype=np.uint8).reshape(c.height, c.width, 4)[:, :, :3].copy()
        return conv
    if kind == 'dvs':
        def conv(ev, i, run):
            a = np.frombuffer(ev.raw_data, dtype=np.dtype([('x', np.uint16), ('y', np.uint16), ('t', np.int64),
                                                           ('pol', np.bool_)]))
            if fmt == 'npz':
                _save(run, name, i, 'npz', a)
            img = np.zeros((ev.height, ev.width, 3), dtype=np.uint8)
            img[a['y'], a['x'], np.where(a['pol'], 2, 0)] = 255          # + red, - blue (BGR)
            return img
        return conv
    if fmt == 'video':           # depth / segmentation / normals as a viewable mp4
        cc = {'depth': carla.ColorConverter.LogarithmicDepth,
              'semantic_segmentation': carla.ColorConverter.CityScapesPalette}.get(kind)
        def conv(img, i, run):
            if cc is not None:
                img.convert(cc)
            return np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)[:, :, :3].copy()
        return conv
    return None


def _save(run, name, i, ext, arr):
    d = Path(run) / name / 'data'
    d.mkdir(parents=True, exist_ok=True)
    if ext == 'npz':
        np.savez_compressed(d / f'{i:06d}.npz', events=arr)
    else:
        np.save(d / f'{i:06d}.npy', arr)


class _StreamWriter:
    """Per-tick sensors: LiDAR / radar -> one .npy per frame; IMU / GNSS -> one CSV row per frame."""

    def __init__(self, name, short):
        self.name, self.short = name, short
        self.rows, self.dir = [], None

    def write(self, run, i, data):
        if self.dir is None:
            self.dir = Path(run) / self.name
            self.dir.mkdir(parents=True, exist_ok=True)
        if self.short == 'lidar.ray_cast':
            a = np.frombuffer(data.raw_data, dtype=np.float32).reshape(-1, 4)            # x, y, z, intensity
            np.save(self.dir / f'{i:06d}.npy', a)
        elif self.short == 'lidar.ray_cast_semantic':
            a = np.frombuffer(data.raw_data, dtype=np.dtype([('x', np.float32), ('y', np.float32), ('z', np.float32),
                                                             ('cos', np.float32), ('obj_idx', np.uint32),
                                                             ('obj_tag', np.uint32)]))
            np.save(self.dir / f'{i:06d}.npy', a)
        elif self.short == 'other.radar':
            a = np.frombuffer(data.raw_data, dtype=np.float32).reshape(-1, 4)            # vel, azimuth, altitude, depth
            np.save(self.dir / f'{i:06d}.npy', a)
        elif self.short == 'other.imu':
            a, g = data.accelerometer, data.gyroscope
            self.rows.append([i, a.x, a.y, a.z, g.x, g.y, g.z, data.compass])
        elif self.short == 'other.gnss':
            self.rows.append([i, data.latitude, data.longitude, data.altitude])

    def close(self, run):
        if not self.rows:
            return
        head = {'other.imu': ['frame', 'acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z', 'compass'],
                'other.gnss': ['frame', 'lat', 'lon', 'alt']}[self.short]
        d = Path(run) / self.name
        d.mkdir(parents=True, exist_ok=True)
        with open(d / 'data.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(self.rows)


def _event_row(e, short):
    row = {'world_frame': e.frame}
    if short == 'other.collision':
        row.update(other_id=e.other_actor.id, other_type=e.other_actor.type_id,
                   impulse=round(math.sqrt(e.normal_impulse.x ** 2 + e.normal_impulse.y ** 2 + e.normal_impulse.z ** 2), 2))
    elif short == 'other.lane_invasion':
        row.update(markings=[str(m.type) for m in e.crossed_lane_markings])
    elif short == 'other.obstacle':
        row.update(other_id=e.other_actor.id if e.other_actor else None,
                   other_type=e.other_actor.type_id if e.other_actor else None, distance=round(e.distance, 2))
    return row


# ── per-frame work inside record_loop ────────────────────────────────────────

def on_frame(sess, run, i, frame_id, images, streams):
    if i == 0:
        sess._first_frame = frame_id
        ex = getattr(sess, '_extras', {})
        if 'recorder_t0' in ex:
            t = sess.world.get_snapshot().timestamp.elapsed_seconds
            CUSTOM_META['record_log']['frame0_offset_s'] = round(t - ex['recorder_t0'], 4)
            hero = [a.id for a in sess.actors if a.is_alive and a.attributes.get('role_name') == 'hero']
            CUSTOM_META['record_log']['ego_actor_id'] = hero[0] if hero else None   # -c for carla_cosmos_gen.py
    for name, data in streams.items():
        sess.streams[name][2].write(run, i, data)
    if getattr(sess, 'boxes', None) is not None:
        _boxes(sess, i, images)


def _project(K, w2c, pts):
    """World points (N,3) -> pixel (N,2) and depth (N,) for a CARLA camera (UE axes: x fwd, y right, z up)."""
    p = np.c_[pts, np.ones(len(pts))] @ np.asarray(w2c).T
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    u = K[0][0] * y / np.maximum(x, 1e-6) + K[0][2]
    v = -K[1][1] * z / np.maximum(x, 1e-6) + K[1][2]
    return np.c_[u, v], x


def _boxes(sess, i, images):
    args = sess.args
    actors = [a for a in sess.actors if a.is_alive and a.type_id.split('.')[0] in ('walker', 'vehicle', 'static')]
    for name, img in images.items():
        if name in sess.hidden or name in sess.raw_cams or name in sess.converters:
            continue
        cam = sess.cameras[name][0]
        W, H = img.width, img.height
        fov = float(cam.attributes.get('fov', args.fov))
        f = W / (2.0 * math.tan(fov * math.pi / 360.0))
        K = [[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1]]
        w2c = img.transform.get_inverse_matrix()
        loc = img.transform.location
        vis = None
        inst = images.get(name + '__inst')
        if inst is not None:
            a = np.frombuffer(inst.raw_data, dtype=np.uint8).reshape(inst.height, inst.width, 4)
            ids = a[:, :, 1].astype(np.int64) + 256 * a[:, :, 0].astype(np.int64)       # G + 256 B (BGRA order)
            vis = np.bincount(ids.ravel())
        rows = []
        for act in actors:
            t = act.get_transform()
            if t.location.distance(loc) > args.boxes_max_dist:
                continue
            verts = act.bounding_box.get_world_vertices(t)
            pts = np.array([[v.x, v.y, v.z] for v in verts])
            uv, depth = _project(K, w2c, pts)
            if (depth <= 0.2).any():
                continue
            x1, y1 = np.clip(uv.min(0), 0, [W - 1, H - 1])
            x2, y2 = np.clip(uv.max(0), 0, [W - 1, H - 1])
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            px = int(vis[act.id]) if vis is not None and act.id < len(vis) else None
            if px == 0:
                continue                         # fully hidden behind something
            rows.append([act.id, round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1), px])
        sess.boxes.setdefault(name, []).append(rows)
        if i == 0:
            sess.box_types = {}
        for act in actors:
            sess.box_types.setdefault(act.id, (act.type_id, act.attributes.get('role_name', '')))


def on_record_end(sess, run, n):
    """After record_loop: close writers, write events and boxes, drop the hidden cameras from sess.cameras."""
    first = getattr(sess, '_first_frame', None)
    for name, (_, _, w) in getattr(sess, 'streams', {}).items():
        w.close(run)
    for name, (_, log) in getattr(sess, 'events', {}).items():
        d = Path(run) / name
        d.mkdir(parents=True, exist_ok=True)
        for r in log:
            r['frame'] = r['world_frame'] - first if first is not None else None
        (d / 'events.json').write_text(json.dumps([r for r in log if r['frame'] is None or 0 <= r['frame'] < n],
                                                  indent=1))
    if getattr(sess, 'boxes', None) is not None:
        actors = {str(k): {'type': t, 'role': ('ego' if r == 'hero' else r)} for k, (t, r) in
                  getattr(sess, 'box_types', {}).items()}
        doc = {'format': 'cameras[name][frame] = [[actor_id, x1, y1, x2, y2, visible_px], ...] in pixels; '
                         'visible_px from an instance-segmentation camera at the same pose (null if unavailable)',
               'actors': actors, 'cameras': sess.boxes}
        (Path(run) / 'boxes.json').write_text(json.dumps(doc))
        CUSTOM_META.setdefault('outputs', {})['boxes'] = {'files': 'boxes.json'}
    for name in list(getattr(sess, 'hidden', ())):
        cam, _ = sess.cameras.pop(name)
        cam.stop()


def set_roles(run, roles):
    """Scene-level role names (e.g. thief, victim) for boxes.json actors: roles = {actor_id: role}."""
    p = Path(run) / 'boxes.json'
    if not p.exists():
        return
    doc = json.loads(p.read_text())
    for aid, role in roles.items():
        if str(aid) in doc['actors']:
            doc['actors'][str(aid)]['role'] = role
    p.write_text(json.dumps(doc))
