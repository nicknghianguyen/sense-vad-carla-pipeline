"""Shared helpers for the anomaly scenes (CARLA 0.9.16).

Every scene script follows the same pattern:

    args = base_argparser('scene', duration=30).parse_args()
    client, world = connect(args)
    with SyncSession(client, world, args) as sess:
        ... spawn actors, sess.register(actor) ...
        sess.add_camera(cam_transform)
        rec = Recorder(out_dir, args)
        for i in range(n_frames):
            ... apply controls for frame i ...
            frame, image = sess.tick()
            rec.write(image)
        rec.close()
    write_labels(...)

The sync wrapper matches sensor data to the tick by frame id (as CARLA's examples/synchronous_mode.py).
Background walkers follow PythonAPI/examples/generate_traffic.py.

Optional extras (sensor rigs, camera attributes, weather overrides, lights, map layers, 2D boxes, recorder logs)
live in extras.py; with none of their flags given, a render is exactly as without them.
"""

import argparse
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import time
from pathlib import Path

import carla
import numpy as np

import extras

REPO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_DIR / 'out'


def carla_root():
    """The CARLA 0.9.16 install: $CARLA_ROOT, else the old layout where this repo sat in <CARLA>/PythonAPI/<repo>."""
    env = os.environ.get('CARLA_ROOT')
    if env:
        return Path(env).expanduser().resolve()
    guess = REPO_DIR.parent.parent
    return guess if (guess / 'PythonAPI' / 'carla' / 'agents').is_dir() else None

# Weather pool for --weather random: day, dusk, rain, fog and night. Night/dusk turn vehicle lights on.
_W = carla.WeatherParameters
WEATHERS = {name: getattr(_W, name) for name in [
    'ClearNoon', 'CloudyNoon', 'WetNoon', 'WetCloudyNoon', 'SoftRainNoon', 'MidRainyNoon', 'HardRainNoon',
    'ClearSunset', 'CloudySunset', 'WetSunset', 'SoftRainSunset', 'HardRainSunset',
    'ClearNight', 'CloudyNight', 'WetNight', 'SoftRainNight'] if hasattr(_W, name)}
WEATHERS['FoggyNoon'] = carla.WeatherParameters(
    cloudiness=70.0, precipitation=0.0, precipitation_deposits=0.0, wind_intensity=10.0,
    sun_azimuth_angle=0.0, sun_altitude_angle=45.0, fog_density=45.0, fog_distance=8.0, fog_falloff=1.0, wetness=10.0)
WEATHERS['FoggyMorning'] = carla.WeatherParameters(
    cloudiness=50.0, precipitation=0.0, precipitation_deposits=10.0, wind_intensity=5.0,
    sun_azimuth_angle=90.0, sun_altitude_angle=12.0, fog_density=35.0, fog_distance=12.0, fog_falloff=0.8, wetness=30.0)
WEATHER_PRESETS = list(WEATHERS)


def add_agents_path():
    """Make `from agents.navigation.basic_agent import BasicAgent` importable (CARLA's PythonAPI/carla/agents)."""
    root = carla_root()
    if root is None or not (root / 'PythonAPI' / 'carla' / 'agents').is_dir():
        sys.exit('CARLA agents package not found: set CARLA_ROOT to your CARLA 0.9.16 folder '
                 '(the one with CarlaUE4.sh and PythonAPI/carla/agents), e.g. export CARLA_ROOT=~/CARLA_0.9.16')
    p = str(root / 'PythonAPI' / 'carla')
    if p not in sys.path:
        sys.path.insert(0, p)


# ── CLI ───────────────────────────────────────────────────────────────────────

def base_argparser(scene, duration, town='Town02'):
    ap = argparse.ArgumentParser(description=f'sense-vad scene: {scene}')
    ap.add_argument('--host', default='localhost')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--tm-port', type=int, default=8000)
    ap.add_argument('--town', default=town)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--variant', choices=['anomaly', 'nominal'], default='anomaly')
    ap.add_argument('--duration', type=float, default=duration, help='clip length in SIMULATED seconds')
    ap.add_argument('--fps', type=int, default=20, help='video / pygame playback frame rate')
    ap.add_argument('--sim-dt', type=float, default=0.039,
                    help='simulated seconds per tick (= per video frame). 1/fps = real time; '
                         'smaller = slower motion (default 0.039 at 20 fps = 1.28x slow motion; phase 1 used 0.025 = 2x)')
    ap.add_argument('--red-scale', type=float, default=1.0 / 3.0,
                    help='scale the traffic-light cycle (green+yellow+red) so the red wait is this fraction (restored after)')
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    ap.add_argument('--xodr', default=None,
                    help='build the world from this OpenDRIVE file (CARLA OpenDRIVE standalone mode: road + sidewalk '
                         'geometry only, untextured; experimental) instead of loading --town; see xodr_gen.py and docs/CUSTOMIZE.md')
    ap.add_argument('--weather', default='random', help='random | ' + ' | '.join(WEATHER_PRESETS))
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--fov', type=float, default=90.0)
    ap.add_argument('--frames', choices=['jpg', 'png', 'none'], default='jpg',
                    help='per-frame image format (jpg ~150 KB/frame, png ~1.5 MB/frame)')
    ap.add_argument('--no-video', action='store_true', help='skip mp4 encoding')
    ap.add_argument('--preview', action='store_true',
                    help='only save a still every 2 s to <out>/preview/ (fast site/camera check)')
    ap.add_argument('--view', choices=['ego', 'cctv', 'both'], default='ego',
                    help='ego = dashcam on the ego car (default); cctv = fixed pole camera; both = record both')
    ap.add_argument('--no-display', action='store_true', help='no live pygame window (batch / headless)')
    ap.add_argument('--control-cams', action='store_true',
                    help='also record ego_depth + ego_seg (depth / semantic-segmentation cameras at the dashcam mount) as '
                         'raw lossless PNG frames, for Cosmos Transfer controls or pixel ground truth (2026-10-24)')
    ap.add_argument('--headlights', choices=['auto', 'low', 'high', 'off'], default='auto',
                    help='ego headlights: auto = low beams at dusk/night/fog (default); high = high beams on')
    ap.add_argument('--ego-model', default=None,
                    help='override the ego blueprint (e.g. vehicle.tesla.model3); vehicle.audi.a2 has no working headlights')
    # CCTV pole camera (2026-10-21): 'auto' aims it at the area where the scene's anomaly plays out
    # (Scene.cctv_focus) and sets it back until all of that area is in the picture; 'legacy' = the fixed phase-1/2
    # placement (6 m behind the site centre, aimed at the near sidewalk). The offsets apply in both modes.
    ap.add_argument('--cctv-mode', choices=['auto', 'legacy'], default='auto',
                    help='auto = aim at the anomaly area (default); legacy = old fixed placement')
    ap.add_argument('--cctv-height', type=float, default=6.0, help='CCTV height above the sidewalk (m)')
    ap.add_argument('--cctv-back', type=float, default=6.0,
                    help='auto: start distance behind the anomaly area along the road (m); grows until it fits')
    ap.add_argument('--cctv-yaw', type=float, default=0.0, help='extra CCTV yaw (deg, + = clockwise from above)')
    ap.add_argument('--cctv-pitch', type=float, default=0.0, help='extra CCTV pitch (deg, + = up)')
    ap.add_argument('--cctv-fov', type=float, default=None, help='CCTV horizontal field of view (deg; default --fov)')
    extras.add_args(ap)
    _parse = ap.parse_args

    def parse_args(*a, **k):          # extras reads the parsed args (weather / traffic hooks have no args parameter)
        extras.ARGS = _parse(*a, **k)
        return extras.ARGS
    ap.parse_args = parse_args
    return ap


# Dashcam mount, after ped-scenario/scenario1.ipynb (x=0.3, z=1.5) moved slightly forward/up
# so the hood doesn't fill the lower third on larger cars.
EGO_CAM = carla.Transform(carla.Location(x=0.6, z=1.7), carla.Rotation(pitch=-5.0))


def ticks(args, seconds):
    """Simulated seconds -> number of ticks (frames)."""
    return int(round(seconds / args.sim_dt))


def timing_meta(args):
    return {'fps': args.fps, 'sim_dt': args.sim_dt, 'slowdown': round((1.0 / args.fps) / args.sim_dt, 3),
            'note': 'frame i = simulated time i*sim_dt; video plays at fps -> slowdown x slower than real time'}


def is_dark(weather):
    return weather.sun_altitude_angle < 15.0


def lights_for(vehicle, weather, mode='auto'):
    """Low beams + position lights at dusk/night/fog. mode (--headlights): auto | low | high (high beams too,
    whatever the weather) | off."""
    L = carla.VehicleLightState
    if mode == 'high':
        vehicle.set_light_state(L(L.Position | L.LowBeam | L.HighBeam))
    elif mode == 'low' or (mode == 'auto' and (is_dark(weather) or weather.fog_density > 30.0)):
        vehicle.set_light_state(L(L.Position | L.LowBeam))


def add_views(sess, ego, cctv_transform):
    """Spawn the cameras requested by --view. Returns the name of the camera shown live."""
    ego_tf = extras.ego_cam(EGO_CAM)
    if sess.args.view in ('ego', 'both'):
        sess.add_camera('ego', ego_tf, attach_to=ego)
        if getattr(sess.args, 'control_cams', False):
            sess.add_camera('ego_depth', ego_tf, attach_to=ego, kind='depth')
            sess.add_camera('ego_seg', ego_tf, attach_to=ego, kind='semantic_segmentation')
    if sess.args.view in ('cctv', 'both'):
        sess.add_camera('cctv', cctv_transform, fov=getattr(sess.args, 'cctv_fov', None))
    extras.add_rig(sess, ego, cctv_transform, ego_tf)
    return 'ego' if 'ego' in sess.cameras else 'cctv'


class LiveView:
    """pygame window showing one camera live .
    ESC or closing the window raises KeyboardInterrupt so SyncSession still cleans up."""

    def __init__(self, args, title):
        self.enabled = not args.no_display
        if not self.enabled:
            return
        import pygame
        self.pg = pygame
        pygame.init()
        self.display = pygame.display.set_mode((args.width, args.height), pygame.HWSURFACE | pygame.DOUBLEBUF)
        pygame.display.set_caption(title)
        self.font = pygame.font.Font(pygame.font.get_default_font(), 18)

    def show(self, bgr, text=None):
        if not self.enabled:
            return
        pg = self.pg
        surf = pg.surfarray.make_surface(bgr[:, :, ::-1].swapaxes(0, 1))
        self.display.blit(surf, (0, 0))
        if text:
            self.display.blit(self.font.render(text, True, (255, 255, 255)), (10, 10))
        pg.display.flip()
        for e in pg.event.get():
            if e.type == pg.QUIT or (e.type == pg.KEYUP and e.key == pg.K_ESCAPE):
                raise KeyboardInterrupt

    def close(self):
        if self.enabled:
            self.pg.quit()


def connect(args):
    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()
    if getattr(args, 'xodr', None):
        # OpenDRIVE standalone mode: always rebuilt (the generated map has no name to compare with)
        world = client.generate_opendrive_world(Path(args.xodr).read_text(), carla.OpendriveGenerationParameters(
            vertex_distance=2.0, max_road_length=50.0, wall_height=1.0, additional_width=0.6,
            smooth_junctions=True, enable_mesh_visibility=True, enable_pedestrian_navigation=True))
    else:
        want_opt = getattr(args, 'opt_map', False)
        town = extras.map_name(args)
        name = world.get_map().name
        if not (name.endswith(town) or (not want_opt and name.endswith(town + '_Opt'))):
            world = client.load_world(town)
    return client, world


def run_dir(args, scene):
    sub = 'preview' if args.preview else f'{args.variant}_{args.seed:03d}'
    d = Path(args.out) / scene / sub
    d.mkdir(parents=True, exist_ok=True)
    extras.RUN_DIR = d
    return d


# ── Sync session (settings + actor ownership + camera) ───────────────────────

class SyncSession:
    """Synchronous mode for the duration of a scene; owns and cleans up every actor it registers."""

    def __init__(self, client, world, args):
        self.client, self.world, self.args = client, world, args
        self.tm = client.get_trafficmanager(args.tm_port)
        self.actors = []          # destroyed on exit (reverse order)
        self.controllers = []     # walker AI controllers: stopped before destroy
        self.cameras = {}         # name -> (sensor, queue)
        self.raw_cams = set()     # non-RGB cameras: saved as raw lossless PNG frames, no mp4
        self.cam_spawn = {}       # name -> (transform, parent, fov) as spawned
        self.converters, self.streams, self.events, self.hidden = {}, {}, {}, set()   # extras (rig, boxes)
        self.last_streams = {}
        self._orig = None

    def __enter__(self):
        self._orig = self.world.get_settings()
        s = self.world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = self.args.sim_dt
        self.world.apply_settings(s)
        # Tick first: right after load_world the client's actor list may not contain the traffic lights yet,
        # and scaling an empty list silently did nothing.
        self.world.tick()
        # Shorter red lights. Lights at a junction cycle as a group, so the red a car actually waits through is
        # the OTHER lights' green + yellow (+ red); set_red_time() alone barely changes it (CARLA red is ~2 s).
        # Scaling green, yellow and red together scales the whole cycle -> the effective red becomes red_scale x.
        # Restored on exit (traffic lights persist in the world).
        self._red = {}
        k = self.args.red_scale
        for tl in self.world.get_actors().filter('traffic.traffic_light'):
            g, y, r = tl.get_green_time(), tl.get_yellow_time(), tl.get_red_time()
            self._red[tl.id] = (tl, (g, y, r))
            tl.set_green_time(max(2.0, g * k))
            tl.set_yellow_time(max(1.0, y * k))
            tl.set_red_time(max(0.5, r * k))
        self.lights_scaled = len(self._red)
        print(f'[lights] scaled {self.lights_scaled} traffic lights x{k:.2f}')
        self.tm.set_synchronous_mode(True)
        self.tm.set_random_device_seed(self.args.seed)
        if hasattr(self.world, 'set_pedestrians_seed'):     # CARLA >= 0.9.13 (0.9.12: walker AI unseeded)
            self.world.set_pedestrians_seed(self.args.seed)
        self.world.tick()
        extras.on_enter(self)
        return self

    def register(self, *actors):
        for a in actors:
            if a is not None:
                self.actors.append(a)
        return actors[0] if len(actors) == 1 else actors

    def add_camera(self, name, transform, attach_to=None, fov=None, kind='rgb', attrs=None, raw=None):
        """Camera of type sensor.camera.<kind> (rgb, depth, semantic_segmentation, ...); `attach_to` an ego vehicle
        for its point of view (dashcam), or None for a fixed CCTV. Non-RGB images are stored raw: depth as CARLA's
        24-bit encoding (m = (R + 256 G + 65536 B) / (256^3 - 1) * 1000), segmentation as the class tag in R."""
        bp = self.world.get_blueprint_library().find(f'sensor.camera.{kind}')
        if (kind != 'rgb') if raw is None else raw:
            self.raw_cams.add(name)
        bp.set_attribute('image_size_x', str(self.args.width))
        bp.set_attribute('image_size_y', str(self.args.height))
        bp.set_attribute('fov', str(fov or self.args.fov))
        if attrs:
            extras._set_attrs(bp, attrs, name)
        extras.camera_attrs(bp, name)
        cam = self.register(self.world.spawn_actor(bp, transform, attach_to=attach_to))
        self.cam_spawn[name] = (transform, attach_to, fov or self.args.fov)
        q = queue.Queue()
        cam.listen(q.put)
        self.cameras[name] = (cam, q)
        return cam

    def tick(self, timeout=10.0):
        """Advance one step; returns (frame_id, {camera_name: carla.Image})."""
        frame = self.world.tick()
        images = {}
        for name, (_, q) in self.cameras.items():
            while True:
                img = q.get(timeout=timeout)
                if img.frame == frame:
                    images[name] = img
                    break
        self.last_streams = {}
        for name, (_, q, _) in self.streams.items():
            while True:
                d = q.get(timeout=timeout)
                if d.frame == frame:
                    self.last_streams[name] = d
                    break
        self.last_frame = frame
        return frame, images

    def __exit__(self, *exc):
        try:
            for cam, _ in self.cameras.values():
                cam.stop()
            for s, *_ in list(self.streams.values()) + list(self.events.values()):
                s.stop()
            for c in self.controllers:
                try:
                    c.stop()
                except RuntimeError:
                    pass
        finally:
            try:
                extras.on_exit(self)
            except RuntimeError as e:
                print(f'[extras] restore failed: {e}')
            for tl, (g, y, r) in self._red.values():
                try:
                    tl.set_green_time(g)
                    tl.set_yellow_time(y)
                    tl.set_red_time(r)
                except RuntimeError:
                    pass
            self.tm.set_synchronous_mode(False)
            self.world.apply_settings(self._orig)
            ids = [a.id for a in reversed(self.controllers + self.actors)]
            self.client.apply_batch_sync([carla.command.DestroyActor(i) for i in ids])
            print(f'[cleanup] destroyed {len(ids)} actors, settings restored')
            extras.after_exit(self)
        return False


# ── Output ────────────────────────────────────────────────────────────────────

class Recorder:
    """Writes per-frame images and an mp4 (H.264 via ffmpeg when available, else mp4v)."""

    def __init__(self, out_dir, args, preview_every=None, lossless=False):
        import cv2
        self.cv2 = cv2
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.args = args
        self.preview_every = preview_every
        self.n = 0
        self.ext = 'png' if lossless else (None if args.frames == 'none' else args.frames)
        if self.ext or preview_every:
            (self.out_dir / 'frames').mkdir(exist_ok=True)
        self.writer = None
        if not args.no_video and not preview_every and not lossless:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self._raw = self.out_dir / 'video_raw.mp4'
            self.writer = cv2.VideoWriter(str(self._raw), fourcc, args.fps, (args.width, args.height))

    @staticmethod
    def to_bgr(image):
        a = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
        return a[:, :, :3].copy()

    def write(self, image, overlay=None):
        bgr = image if isinstance(image, np.ndarray) else self.to_bgr(image)
        if overlay:
            self.cv2.putText(bgr, overlay, (20, 40), self.cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        if self.preview_every:
            if self.n % self.preview_every == 0:
                self.cv2.imwrite(str(self.out_dir / 'frames' / f'{self.n:06d}.jpg'), bgr)
        else:
            if self.ext == 'jpg':
                self.cv2.imwrite(str(self.out_dir / 'frames' / f'{self.n:06d}.jpg'), bgr,
                                 [self.cv2.IMWRITE_JPEG_QUALITY, 95])
            elif self.ext == 'png':
                self.cv2.imwrite(str(self.out_dir / 'frames' / f'{self.n:06d}.png'), bgr)
            if self.writer is not None:
                self.writer.write(bgr)
        self.n += 1
        return bgr

    def close(self):
        if self.writer is None:
            return
        self.writer.release()
        final = self.out_dir / 'video.mp4'
        if shutil.which('ffmpeg'):
            r = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(self._raw),
                                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(final)])
            if r.returncode == 0:
                self._raw.unlink()
                return
            print(f'WARNING: ffmpeg H.264 encode failed for {final}; kept the mp4v video', file=sys.stderr)
        else:
            print('WARNING: ffmpeg not found; the video stays mp4v (install ffmpeg for H.264)', file=sys.stderr)
        self._raw.rename(final)


def record_loop(sess, args, out_dir, n_frames, step, title, should_stop=None):
    """Tick n_frames times. After each tick, step(i) sees the world state that matches image i, applies
    the controls for the next step and returns a status string for the live window.
    should_stop(i) -> True ends the clip early (n_frames is then only the upper bound).
    Each camera is written to <out_dir>/<camera_name>/{frames/, video.mp4}."""
    preview_every = ticks(args, 2.0) if args.preview else None
    recs = {name: Recorder(Path(out_dir) / name, args, preview_every, lossless=name in sess.raw_cams)
            for name in sess.cameras if name not in sess.hidden}
    live_name = 'ego' if 'ego' in sess.cameras else 'cctv'
    live = LiveView(args, title)
    n = 0
    period = 1.0 / args.fps
    t_next = time.perf_counter()
    try:
        for i in range(n_frames):
            frame_id, images = sess.tick()
            text = step(i)
            if not args.preview:
                extras.on_frame(sess, out_dir, i, frame_id, images, sess.last_streams)
            for name, img in images.items():
                if name in sess.hidden:
                    continue
                conv = sess.converters.get(name)
                bgr = recs[name].write(conv(img, i, out_dir) if conv else img)
                if name == live_name:
                    live.show(bgr, text)
            n = i + 1
            if should_stop is not None and should_stop(i):
                break
            if live.enabled:                 # play the live window at the video frame rate (same as the mp4)
                t_next += period
                time.sleep(max(0.0, t_next - time.perf_counter()))
            if i % ticks(args, 10.0) == 0:
                print(f'  frame {i}/{n_frames}  {text or ""}')
    finally:
        for r in recs.values():
            r.close()
        live.close()
        if not args.preview:
            extras.on_record_end(sess, out_dir, n)
    return n


def camera_meta(camera, args):
    """Intrinsics + extrinsics so 2D boxes can be projected later from the world-space tracks."""
    fov = float(camera.attributes.get('fov', args.fov))
    f = args.width / (2.0 * math.tan(fov * math.pi / 360.0))
    t = camera.get_transform()
    return {
        'K': [[f, 0, args.width / 2.0], [0, f, args.height / 2.0], [0, 0, 1]],
        'world_to_camera': np.array(t.get_inverse_matrix()).tolist(),
        'location': [t.location.x, t.location.y, t.location.z],
        'rotation_pyr': [t.rotation.pitch, t.rotation.yaw, t.rotation.roll],
        'width': args.width, 'height': args.height, 'fov': fov,
    }


def write_labels(out_dir, meta, n_frames, start, end, tracks=None):
    labels = [0] * n_frames
    if start is not None:
        for i in range(start, (end if end is not None else n_frames - 1) + 1):
            if 0 <= i < n_frames:
                labels[i] = 1
    doc = dict(meta)
    doc.update({'total_frames': n_frames, 'anomaly_start_frame': start,
                'anomaly_end_frame': end if start is not None else None,
                'frame_labels': labels})
    if tracks is not None:
        doc['tracks'] = tracks
    if extras.CUSTOM_META:
        doc['customization'] = extras.CUSTOM_META
    path = Path(out_dir) / 'labels.json'
    path.write_text(json.dumps(doc, indent=1))
    return path


# ── World helpers ─────────────────────────────────────────────────────────────

def pick_weather(world, rng, name):
    """Returns (name, carla.WeatherParameters)."""
    if name == 'random':
        name = rng.choice(WEATHER_PRESETS)
    w = WEATHERS.get(name) or getattr(carla.WeatherParameters, name, None)   # any CARLA preset, e.g. DustStorm
    if w is None or not isinstance(w, carla.WeatherParameters):
        raise SystemExit(f'--weather {name}: unknown; use one of {", ".join(WEATHER_PRESETS)} or a '
                         f'carla.WeatherParameters preset name')
    w = extras.weather(name, w)
    world.set_weather(w)
    return name, w


# CARLA < 0.9.13 blueprints have no 'base_type': classify by id (vans / trucks / bikes are not 'car')
_NOT_CARS = ('sprinter', 'ambulance', 'firetruck', 'carlacola', 'volkswagen.t2', 'cybertruck', 'european_hgv',
             'fusorosa', 'mitsubishi.fusorosa')


def base_type(bp):
    if bp.has_attribute('base_type'):
        return bp.get_attribute('base_type').as_str()
    if bp.has_attribute('number_of_wheels') and bp.get_attribute('number_of_wheels').as_int() == 2:
        return 'bicycle' if any(k in bp.id for k in ('century', 'omafiets', 'crossbike')) else 'motorcycle'
    return 'truck' if any(k in bp.id for k in _NOT_CARS) else 'car'


def walker_bps(world, age):
    """Walker blueprints filtered by the 'age' attribute ('adult' | 'child'), never by list index."""
    out = [bp for bp in world.get_blueprint_library().filter('walker.pedestrian.*')
           if bp.has_attribute('age') and bp.get_attribute('age').as_str() == age]
    for bp in out:
        if bp.has_attribute('is_invincible'):
            bp.set_attribute('is_invincible', 'false')
    return sorted(out, key=lambda b: b.id)


def look_at(src, dst):
    dx, dy, dz = dst.x - src.x, dst.y - src.y, dst.z - src.z
    yaw = math.degrees(math.atan2(dy, dx))
    pitch = math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    return carla.Rotation(pitch=pitch, yaw=yaw, roll=0.0)


def dist2d(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def unit2d(src, dst):
    dx, dy = dst.x - src.x, dst.y - src.y
    n = math.hypot(dx, dy) or 1.0
    return carla.Vector3D(dx / n, dy / n, 0.0)


def speed(actor):
    v = actor.get_velocity()
    return math.hypot(v.x, v.y)


def spawn_background(sess, rng, n_walkers=8, n_vehicles=0, keep_out=None, vehicle_filter=None, near=None,
                     near_range=(30.0, 250.0), avoid=None):
    """AI walkers on the navmesh (+ optional TM vehicles), outside keep_out=(location, radius).
    near: location the vehicles should be spawned around (nearest spawn points within near_range first, so the
    traffic actually passes the cameras; phase 2 - random points all over the map left the scenes empty).
    avoid: callable(location) -> True for spawn points to skip (e.g. the ego's own lane before the site)."""
    world = sess.world
    def outside(loc):
        return keep_out is None or dist2d(loc, keep_out[0]) > keep_out[1]

    adults = walker_bps(world, 'adult')
    walkers = []
    for _ in range(n_walkers * 6):
        if len(walkers) >= n_walkers:
            break
        loc = world.get_random_location_from_navigation()
        if loc is None or not outside(loc):
            continue
        loc.z += 1.0
        w = world.try_spawn_actor(rng.choice(adults), carla.Transform(loc))
        if w:
            walkers.append(sess.register(w))
    world.tick()
    ctrl_bp = world.get_blueprint_library().find('controller.ai.walker')
    for w in walkers:
        c = world.spawn_actor(ctrl_bp, carla.Transform(), attach_to=w)
        sess.controllers.append(c)
    world.tick()
    for c in sess.controllers:
        c.start()
        for _ in range(5):
            dst = world.get_random_location_from_navigation()
            if dst is not None and outside(dst):
                c.go_to_location(dst)
                break
        c.set_max_speed(rng.uniform(1.0, 1.6))

    vehicles = []
    if n_vehicles:
        bps = [b for b in world.get_blueprint_library().filter(vehicle_filter or extras.arg('bg_vehicle_filter')
                                                                or 'vehicle.*')
               if b.get_attribute('number_of_wheels').as_int() == 4 and base_type(b) == 'car'
               and 'police' not in b.id]              # a police car would be an unintended anomaly cue
        sps = [p for p in world.get_map().get_spawn_points()
               if outside(p.location) and not (avoid and avoid(p.location))]
        if near is not None:
            sps = [p for p in sps if near_range[0] <= dist2d(p.location, near) <= near_range[1]]
            sps.sort(key=lambda p: dist2d(p.location, near))
            sps = sps[:max(2 * n_vehicles, 1)]     # the nearest ones, in random order
        rng.shuffle(sps)
        for sp in sps:
            if len(vehicles) >= n_vehicles:
                break
            v = world.try_spawn_actor(rng.choice(bps), sp)
            if v:
                v.set_autopilot(True, sess.tm.get_port())
                if hasattr(sess.tm, 'update_vehicle_lights'):   # CARLA >= 0.9.13
                    sess.tm.update_vehicle_lights(v, True)
                vehicles.append(sess.register(v))
    return walkers, vehicles
