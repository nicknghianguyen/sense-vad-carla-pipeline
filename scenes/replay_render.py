"""Re-render a recorded clip with other cameras, sensors or weather, without re-simulating it (experimental).

A clip rendered with --record-log has recording.log (CARLA's recorder file) next to labels.json. This replays
it in the same town and renders new views of exactly the same motion: extra rigs, another weather or time of
day, other camera attributes, 2D boxes, and so on.

Usage:
  python3 replay_render.py RUN_DIR [--out NEW_RUN_DIR] [--weather ClearNight] [--weather-param k=v]
                           [--rig ../rigs/surround.json] [--cam-attr ...] [--boxes] [--view both]
  RUN_DIR      a clip folder with labels.json + recording.log
  --out        where to write the new clip (default RUN_DIR/replay); it gets its own labels.json (a copy of the
               original with the new cameras) and replay_check.json (ego position error vs the original tracks)

Limits (see docs/CUSTOMIZE.md): the replayer interpolates the recorded actor poses, so walker animations, held
props and scripted falls should look the same but are not guaranteed to be pixel-identical; physics is not
re-simulated, so nothing in the scene can change (only how it is observed).
"""
import json
import math
import random
import shutil
import sys
from pathlib import Path

import carla

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene_utils as su  # noqa: E402
import extras  # noqa: E402


def main():
    ap = su.base_argparser('replay', duration=0)
    ap.add_argument('run', help='clip folder with labels.json and recording.log')
    ap.add_argument('--lead-ticks', type=int, default=2,
                    help='ticks between replay start and the first recorded frame (alignment; see replay_check.json)')
    ap.set_defaults(frames='none', no_display=True, view='both')
    args = ap.parse_args()
    src = Path(args.run)
    lab = json.loads((src / 'labels.json').read_text())
    rl = (lab.get('customization') or {}).get('record_log')
    log = src / 'recording.log'
    if not rl or not log.exists():
        sys.exit(f'{src}: no recording.log (render the clip with --record-log)')
    args.town = lab['town']
    args.sim_dt = lab['sim_dt']
    args.fps = lab['fps']
    cams = lab['cameras']
    any_cam = next(iter(cams.values()))
    if args.width == 1280 and args.height == 720:
        args.width, args.height = any_cam['width'], any_cam['height']
    out = Path(args.out) if args.out != str(su.DEFAULT_OUT) else src / 'replay'
    out.mkdir(parents=True, exist_ok=True)
    extras.RUN_DIR = out
    n_frames = lab['total_frames']

    client, world = su.connect(args)
    weather_name = lab['weather'] if args.weather == 'random' else args.weather
    _, weather_p = su.pick_weather(world, random.Random(0), weather_name)
    if args.weather == 'random' and not args.weather_param:
        wv = (lab.get('customization') or {}).get('weather_values')       # the original clip's own overrides
        if wv:
            weather_p = carla.WeatherParameters(**wv)
            world.set_weather(weather_p)
    cctv_tf = None
    if 'cctv' in cams:
        c = cams['cctv']
        cctv_tf = carla.Transform(carla.Location(*c['location']),
                                  carla.Rotation(pitch=c['rotation_pyr'][0], yaw=c['rotation_pyr'][1],
                                                 roll=c['rotation_pyr'][2]))
        if args.cctv_fov is None:
            args.cctv_fov = c['fov']
    start = max(0.0, rl['frame0_offset_s'] - args.lead_ticks * args.sim_dt)

    ego_track = [next((r for r in row if r[0] == 'ego'), None) for row in lab.get('tracks', [])] \
        if lab.get('track_format', '').startswith('[role') else []
    errs = []
    with su.SyncSession(client, world, args) as sess:
        client.set_replayer_ignore_spectator(True)
        print(client.replay_file(str(log.resolve()), start, 0.0, 0, False).splitlines()[0])
        client.set_replayer_time_factor(1.0)
        world.tick()
        world.set_weather(weather_p)
        heroes = [a for a in world.get_actors().filter('vehicle.*') if a.attributes.get('role_name') == 'hero']
        if not heroes:
            sys.exit('no ego (role_name=hero) in the replay')
        hero = heroes[0]
        su.lights_for(hero, weather_p, args.headlights)
        if cctv_tf is None:
            cctv_tf = hero.get_transform()
        su.add_views(sess, hero, cctv_tf)

        def step(i):
            if i < len(ego_track) and ego_track[i] is not None:
                l = hero.get_location()
                errs.append(math.hypot(l.x - ego_track[i][1], l.y - ego_track[i][2]))
            return f'replay {i}/{n_frames}'

        n = su.record_loop(sess, args, out, n_frames, step, f'replay {src.name}')
        cam_meta = {name: su.camera_meta(c, args) for name, (c, _) in sess.cameras.items()}
    client.stop_replayer(False)

    doc = dict(lab)
    doc.update({'replay_of': str(src), 'views': list(cam_meta), 'cameras': cam_meta, 'total_frames': n,
                'frame_labels': lab['frame_labels'][:n], 'tracks': lab.get('tracks', [])[:n]})
    if args.weather != 'random':
        doc['weather'] = args.weather
    doc['customization'] = dict(extras.CUSTOM_META)
    (out / 'labels.json').write_text(json.dumps(doc))
    check = {'ego_pos_error_m': {'mean': round(sum(errs) / len(errs), 3), 'max': round(max(errs), 3)} if errs else None,
             'lead_ticks': args.lead_ticks, 'replay_start_s': round(start, 4)}
    (out / 'replay_check.json').write_text(json.dumps(check, indent=1))
    if (src / 'boxes.json').exists() and not (out / 'boxes.json').exists() and not args.boxes:
        shutil.copy(src / 'boxes.json', out / 'boxes_original.json')
    print(f'[replay] {n} frames -> {out}  ego position error {check["ego_pos_error_m"]}')


if __name__ == '__main__':
    main()
