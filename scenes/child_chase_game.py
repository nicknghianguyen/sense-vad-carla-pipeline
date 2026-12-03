"""child.chasing_game_between_agents: two children chase each other back and forth near a neighborhood road.

Story (anomaly)
  Two children stand chatting on the sidewalk right next to a road (site per seed: Town01/02/03/05/10HD). Then they start
  a game of tag along an 8-11 m stretch next to the kerb, darting randomly between the sidewalk and the street
  (seeded waypoint plan, --street-flip): the runner heads for one end, the chaser
  follows; at the end they pause briefly, swap roles and run back. This repeats 5-7 times.
  Their speed is a normal walking/jogging pace and identical to the nominal twin: the repeated back-and-forth
  near the road is the only cue.
  The ego car drives down the road, stops ~10 m before the children (game on its front-right), waits, then
  drives on. The ego's dashcam is shown live in pygame and recorded.

Nominal twin
  Same children, spawn points, speed, lead-in and ego trajectory. After the lead-in they walk off together in
  one direction and keep going along the sidewalk (no reversals).

Labels
  anomaly_start_frame = first reversal; anomaly_end_frame = last reversal + 1 s. `reversal_frames` lists all of them.

Run
  python child_chase_game.py --seed 0 --variant anomaly
  python child_chase_game.py --seed 0 --variant nominal --view both --no-display
  python child_chase_game.py --preview
"""

import math
import random
import sys
from pathlib import Path

import carla

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene_utils as su  # noqa: E402
import kit  # noqa: E402

su.add_agents_path()
from agents.navigation.basic_agent import BasicAgent  # noqa: E402

SCENE = 'child_chase_game'
SITES = {
    # road id + driving lane whose right-hand sidewalk is used
    # candidates from an offline scan of every town's .xodr (lane -1 with a right-hand sidewalk, junction entry)
    'town02_road7': dict(town='Town02', road=7, lane=-1),
    'town01_road1': dict(town='Town01', road=1, lane=-1),
    'town03_road3': dict(town='Town03', road=3, lane=-1),
    'town05_road24': dict(town='Town05', road=24, lane=-1),
    'town10hd_road5': dict(town='Town10HD_Opt', road=5, lane=-1),
}


def sidewalk_of(wp):
    r = wp.get_right_lane()
    while r is not None and r.lane_type != carla.LaneType.Sidewalk:
        r = r.get_right_lane()
    return r


def offset(loc, vec, d):
    return carla.Location(loc.x + vec.x * d, loc.y + vec.y * d, loc.z)


def main():
    ap = su.base_argparser(SCENE, duration=0)   # 0 = auto: lead-in + whole game + 5 s
    ap.add_argument('--site', default='random', choices=['random', 'custom'] + list(SITES),
                    help='random = chosen from the seed (same for both variants); custom = road 2 of --xodr '
                         '(xodr_gen.py layout)')
    ap.add_argument('--edge-offset', type=float, default=0.9, help='path distance from the kerb (m)')
    ap.add_argument('--street-flip', type=float, default=0.7,
                    help='probability that each game waypoint switches side (sidewalk <-> street)')
    ap.add_argument('--bg-walkers', type=int, default=8)
    ap.add_argument('--bg-vehicles', type=int, default=4)
    args = ap.parse_args()
    if args.site == 'random':
        args.site = random.Random(args.seed * 1009 + 23).choice(sorted(SITES))
    if args.site == 'custom' or args.xodr:
        # a generated OpenDRIVE street (xodr_gen.py: road 1 lead-in -> road 2 site -> road 3 exit)
        if not args.xodr:
            raise SystemExit('--site custom needs --xodr FILE')
        args.site = 'custom'
        SITES['custom'] = dict(town='OpenDRIVE:' + Path(args.xodr).name, road=2, lane=-1)
    site = SITES[args.site]
    args.town = site['town']
    rng = random.Random(args.seed)
    fps = 1.0 / args.sim_dt          # ticks per SIMULATED second (video plays at args.fps)

    client, world = su.connect(args)
    cmap = world.get_map()
    lib = world.get_blueprint_library()
    out_dir = su.run_dir(args, SCENE)

    # ── randomisation (identical for both variants of a seed) ──
    road_len = max(w.s for w in cmap.generate_waypoints(1.0) if w.road_id == site['road'] and w.lane_id == site['lane'])
    seg_len = rng.uniform(8.0, 11.0)
    s_mid = min(rng.uniform(0.5, 0.65) * road_len, rng.uniform(28.0, 40.0))   # long roads: stay near the start
    v = rng.uniform(1.3, 1.9)                       # normal pace, same in both variants
    n_rev = rng.randint(5, 7)
    pauses = [rng.uniform(0.3, 0.8) for _ in range(n_rev + 1)]
    lead_in = rng.uniform(5.0, 7.0)
    first_dir = rng.choice([-1, 1])                 # which end the first runner heads to
    kids = rng.sample(su.walker_bps(world, 'child'), 2)
    weather, weather_p = su.pick_weather(world, rng, args.weather)
    ego_pool = sorted(b.id for b in lib.filter('vehicle.*') if b.get_attribute('base_type').as_str() == 'car'
                      and b.get_attribute('number_of_wheels').as_int() == 4 and 'police' not in b.id)
    ego_model = rng.choice(ego_pool)
    ego_color = '%d,%d,%d' % (rng.randint(10, 245), rng.randint(10, 245), rng.randint(10, 245))
    ego_kmh = rng.uniform(18, 24)

    # Game plan: each leg (one run toward an end) is 1-2 midpoints + the end point. Every point is either on the
    # sidewalk (d < 0, metres from the kerb) or in the street (d > 0); the side flips with prob --street-flip,
    # so the children keep darting off the kerb into the lane and back. Generated up front -> same per seed.
    plan_rng = random.Random(args.seed * 31 + 7)
    legs, side, a0 = [], -1, 0.0
    for k in range(n_rev):
        a1 = first_dir * (-1) ** k * seg_len / 2
        n_mid = plan_rng.randint(1, 2)
        pts = []
        for j in range(1, n_mid + 2):
            if plan_rng.random() < args.street_flip:
                side = -side
            d = plan_rng.uniform(0.6, 2.8) if side > 0 else plan_rng.uniform(-2.5, -0.6)
            pts.append((a0 + (a1 - a0) * j / (n_mid + 1), d))
        legs.append(pts)
        a0 = a1
    path_len = sum(math.hypot(b[0] - a[0], b[1] - a[1])
                   for a, b in zip([(0.0, -args.edge_offset)] + [p for leg in legs for p in leg],
                                   [p for leg in legs for p in leg]))
    game_est = 0.9 * path_len / v + sum(pauses)     # waypoints are cut by 0.6 m: game takes ~0.8x path/v (seed 0)
    if args.duration <= 0:
        args.duration = round(lead_in + 1.2 * game_est + 6.0)   # +20 %: kerb jumps / skips slow the game on Town03/05/10HD
        # phase 2: the ego reaches the children KEY_AFTER (4) s into the game and drives past, so stop the clip
        # 20 s later instead of after the whole (40-90 s) game - the rest was empty road in the dashcam
        args.duration = min(args.duration, round(lead_in + 4.0 + 20.0))
    n_frames = int(args.duration * fps)
    n_street = sum(1 for leg in legs for _, d in leg if d > 0)
    print(f'[{SCENE}] seed={args.seed} variant={args.variant} seg={seg_len:.1f}m v={v:.2f}m/s '
          f'reversals={n_rev} street_points={n_street}/{sum(len(l) for l in legs)} weather={weather}')

    # ── geometry: path along the sidewalk, near the kerb ──
    lane_mid = cmap.get_waypoint_xodr(site['road'], site['lane'], s_mid)
    # multi-lane roads (Town03/05): use the rightmost driving lane, next to the sidewalk, for the geometry and the ego
    r = lane_mid.get_right_lane()
    while r is not None and r.lane_type == carla.LaneType.Driving and r.lane_id * lane_mid.lane_id > 0:
        lane_mid, r = r, r.get_right_lane()
    ego_lane = lane_mid.lane_id
    sw_mid = sidewalk_of(lane_mid)
    axis = lane_mid.transform.get_forward_vector()
    axis = carla.Vector3D(axis.x, axis.y, 0.0)
    to_road = su.unit2d(sw_mid.transform.location, lane_mid.transform.location)
    kerb_shift = sw_mid.lane_width / 2.0 - args.edge_offset
    centre = offset(sw_mid.transform.location, to_road, kerb_shift)
    end = {+1: offset(centre, axis, seg_len / 2), -1: offset(centre, axis, -seg_len / 2)}
    kerb = offset(sw_mid.transform.location, to_road, sw_mid.lane_width / 2.0)

    def plan_point(a, d):
        """a: metres along the road from the segment centre; d: metres from the kerb (+ street, - sidewalk)."""
        return offset(offset(kerb, axis, a), to_road, d)

    def kerb_dist(p):
        return (p.x - kerb.x) * to_road.x + (p.y - kerb.y) * to_road.y

    with su.SyncSession(client, world, args) as sess:
        # children: facing each other 1.2 m apart at the segment centre
        a_loc = offset(centre, axis, -0.6)
        b_loc = offset(centre, axis, 0.6)
        kid_a = world.try_spawn_actor(kids[0], carla.Transform(a_loc + carla.Location(z=1.0), su.look_at(a_loc, b_loc)))
        kid_b = world.try_spawn_actor(kids[1], carla.Transform(b_loc + carla.Location(z=1.0), su.look_at(b_loc, a_loc)))
        if kid_a is None or kid_b is None:
            raise RuntimeError('children could not be spawned at ' + str(centre))
        sess.register(kid_a, kid_b)
        # phase 2c: the chatting children shift and turn instead of standing frozen until the game (own RNG streams)
        fidgets = [kit.Fidget(k, centre, args.seed * 7919 + 17 + j, fps) for j, k in enumerate((kid_a, kid_b))]

        # ego: lane upstream of the road; slow roll past the game (ego_target_mps)
        start_wp = cmap.get_waypoint_xodr(site['road'], ego_lane, 1.0).previous(45.0)[0]
        leave_wp = cmap.get_waypoint_xodr(site['road'], ego_lane, road_len - 1.0).next(40.0)[0]
        ego_bp = lib.find(ego_model)
        if ego_bp.has_attribute('color'):
            ego_bp.set_attribute('color', ego_color)
        ego_bp.set_attribute('role_name', 'hero')
        ego = sess.register(world.try_spawn_actor(
            ego_bp, carla.Transform(start_wp.transform.location + carla.Location(z=0.5), start_wp.transform.rotation)))
        if ego is None:
            raise RuntimeError('ego could not be spawned')
        su.lights_for(ego, weather_p)

        su.spawn_background(sess, rng, n_walkers=args.bg_walkers, n_vehicles=args.bg_vehicles,
                            keep_out=(centre, 10.0))
        cam_loc = offset(centre, to_road, sw_mid.lane_width / 2 + 2 * lane_mid.lane_width + 3.0)
        cam_loc.z += 6.0
        live = su.add_views(sess, ego, carla.Transform(cam_loc, su.look_at(cam_loc, centre)))
        world.tick()

        agent = BasicAgent(ego, target_speed=ego_kmh, opt_dict={'dt': args.sim_dt}, map_inst=cmap)
        agent.follow_speed_limits(False)
        agent.set_destination(leave_wp.transform.location)     # one route; the speed plan below does the rest

        g = {'phase': 'lead_in', 'runner': kid_a, 'chaser': kid_b, 'leg': 0,
             'wps': list(legs[0]), 'yield': False,
             'pause': 0, 'reversals': [], 'ego': 'approach', 'nominal_ctrl': [], 'ctrl_started': False,
             'best': 1e9, 'since_progress': 0, 'skipped': 0, 'step_ups': 0, 'yields': 0}
        game_start = int(lead_in * fps)
        # ego plan (same as kit.EgoCar): distances along the ego's own planned route (works across the junction
        # at the road start), paced in [2/3, 1] x cruise to be VIEW_GAP m before the children KEY_AFTER s into
        # the game, then 2/3 cruise past them, then cruise; it brakes for a child in its lane
        VIEW_GAP, KEY_AFTER, PASS, SLOW_FACTOR = 25.0, 4.0, 4.0, 2.0 / 3.0
        route = [w.transform.location for w, _ in agent.get_local_planner().get_plan()] or [ego.get_location()]
        cum = [0.0]
        for p0, p1 in zip(route, route[1:]):
            cum.append(cum[-1] + p0.distance(p1))
        key_s = cum[min(range(len(route)), key=lambda j: su.dist2d(route[j], lane_mid.transform.location))]
        key_i = game_start + int(KEY_AFTER * fps)
        v_slow = SLOW_FACTOR * ego_kmh / 3.6
        g['ri'] = 0
        tracks = []

        def walk(kid, direction, spd, jump=False):
            kid.apply_control(carla.WalkerControl(direction=direction, speed=spd, jump=jump))

        last_pos = {}     # kid id -> (location, tick) of the last real progress

        def step_up_if_stuck(kid, direction, i):
            """High kerbs (Town03/05/10HD): a walker steered against the kerb can't climb it and the jump flag
            doesn't help. If a child commanded to move hasn't moved 0.2 m in 0.75 s, lift it 0.3 m and move it
            0.35 m along its heading - a small step up the kerb."""
            loc = kid.get_location()
            if kid.id not in last_pos:      # 2026-10-21: was never stored for the runner -> step-up never fired
                last_pos[kid.id] = (loc, i)
                return
            p, t0 = last_pos[kid.id]
            # progress ALONG the commanded direction: a child sliding sideways along a high kerb is moving but
            # not getting anywhere (Town03/05), so plain displacement never triggered the step-up
            prog = (loc.x - p.x) * direction.x + (loc.y - p.y) * direction.y
            if prog > 0.2:
                last_pos[kid.id] = (loc, i)
            elif i - t0 > int(0.75 * fps):
                kid.set_location(carla.Location(loc.x + direction.x * 0.35, loc.y + direction.y * 0.35, loc.z + 0.3))
                last_pos[kid.id] = (kid.get_location(), i)
                g['step_ups'] += 1

        # nominal walk-off lines (metres from the kerb, building side / kerb side), inside the clear walkway
        walk_w = kit.SIDEWALK_SITES.get(args.site, {}).get('walk_w', (sw_mid.lane_width,))[0]
        d_in = min(walk_w - 0.2, 2.0)
        stroll_d = (d_in, max(1.0, d_in - 0.6))
        heading = carla.Vector3D(axis.x * first_dir, axis.y * first_dir, 0.0)

        def stroll_dir(loc, d, ahead=2.0):
            """Unit direction toward the point `ahead` m further along the sidewalk, d m from its kerb (None at the
            end of the sidewalk: stand)."""
            wp = cmap.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Sidewalk)
            if wp is None:
                return None
            f = wp.transform.get_forward_vector()
            nxt = wp.next(ahead) if f.x * heading.x + f.y * heading.y >= 0 else wp.previous(ahead)
            if not nxt:
                return None
            w2 = nxt[0]
            drv = cmap.get_waypoint(w2.transform.location, project_to_road=True, lane_type=carla.LaneType.Driving)
            tr = su.unit2d(w2.transform.location, drv.transform.location)
            p = offset(w2.transform.location, tr, w2.lane_width / 2.0 - d)
            return su.unit2d(loc, p)

        def weave(d):
            w = rng.uniform(-0.15, 0.15)
            return carla.Vector3D(d.x - d.y * w, d.y + d.x * w, 0.0)

        def child_ahead_of_ego():
            """BasicAgent ignores walkers: brake for a child in the ego's corridor (kids now enter the street)."""
            tf = ego.get_transform()
            f = tf.get_forward_vector()
            for kid in (kid_a, kid_b):
                k = kid.get_location()
                dx, dy = k.x - tf.location.x, k.y - tf.location.y
                al, lat = dx * f.x + dy * f.y, -dx * f.y + dy * f.x
                if 0.0 < al < 14.0 and abs(lat) < 1.7:
                    return True
            return False

        def ego_near(p):
            """True while the ego is approaching or passing p (from 20 m before it to 6 m past it, |lat| < 3 m)."""
            tf = ego.get_transform()
            f = tf.get_forward_vector()
            dx, dy = p.x - tf.location.x, p.y - tf.location.y
            return -6.0 < dx * f.x + dy * f.y < 20.0 and abs(-dx * f.y + dy * f.x) < 3.0

        def game_target(a, d):
            """2026-10-21: a street point the ego is approaching/passing becomes the same point on the sidewalk -
            the children wait on the kerb for the car (seed 5: the ego stopped on top of a street waypoint and the
            runner kept running into its bumper)."""
            if d > 0 and ego_near(plan_point(a, d)):
                return plan_point(a, -1.0), True
            return plan_point(a, d), False

        def ego_target_mps(i):
            here = ego.get_location()
            k = min(range(g['ri'], min(len(route), g['ri'] + 60)), key=lambda j: su.dist2d(route[j], here))
            g['ri'] = k
            s_now, cruise = cum[k], ego_kmh / 3.6
            if s_now >= key_s + PASS:
                g['ego'] = 'leave'
                return cruise
            if i < key_i:
                g['ego'] = 'pace'
                return max(v_slow, min(cruise, (key_s - VIEW_GAP - s_now) / max((key_i - i) * args.sim_dt, 0.5)))
            g['ego'] = 'slow'
            return v_slow

        def step(i):
            # ── ego: slow roll past the game (same in both variants unless a child is in front of it) ──
            v_ego = ego_target_mps(i)
            if v_ego <= 0.0 or child_ahead_of_ego():
                ego.apply_control(carla.VehicleControl(brake=1.0))
            else:
                agent.set_target_speed(v_ego * 3.6)
                ego.apply_control(agent.run_step())

            # ── children ──
            ph = g['phase']
            if ph == 'lead_in':
                for fg in fidgets:
                    fg.update()
                if i >= game_start:
                    g['phase'] = 'game' if args.variant == 'anomaly' else 'walk_off'
            elif ph == 'game':
                run, cha = g['runner'], g['chaser']
                if g['pause'] > 0:
                    g['pause'] -= 1
                    last_pos.clear()
                    walk(run, su.unit2d(run.get_location(), cha.get_location()), 0.0)
                    walk(cha, su.unit2d(cha.get_location(), run.get_location()), 0.0)
                else:
                    tgt, yld = game_target(*g['wps'][0])
                    if yld != g['yield']:                # target moved: restart the progress check
                        g['yield'], g['best'], g['since_progress'] = yld, 1e9, 0
                        g['yields'] += yld
                    rl = run.get_location()
                    # stuck detection: higher kerbs (Town03/05) can block a child stepping back onto the sidewalk
                    dist = su.dist2d(rl, tgt)
                    if dist < g['best'] - 0.2:
                        g['best'], g['since_progress'] = dist, 0
                    else:
                        g['since_progress'] += 1
                    d_run = su.unit2d(rl, tgt)
                    walk(run, weave(d_run), v)
                    step_up_if_stuck(run, d_run, i)
                    if g['since_progress'] > 2.5 * fps:    # last resort: give up on this waypoint
                        g['skipped'] += 1
                        dist = 0.0
                    gap = su.dist2d(cha.get_location(), rl)
                    d_cha = su.unit2d(cha.get_location(), rl)
                    # 2026-10-21: hold ~1 m instead of pushing into the runner (seed 4: pressed together 0.5 m
                    # apart for 15 s while the runner was stuck at the kerb)
                    walk(cha, weave(d_cha), v * (1.04 if gap > 1.4 else 0.7 if gap > 1.0 else 0.0))
                    if gap > 1.2:
                        step_up_if_stuck(cha, d_cha, i)
                    else:
                        last_pos[cha.id] = (cha.get_location(), i)
                    if dist < 0.6:
                        g['wps'].pop(0)
                        g['best'], g['since_progress'] = 1e9, 0
                    if not g['wps']:                     # reached the end of the leg: tag, swap roles, run back
                        g['reversals'].append(i)
                        g['leg'] += 1
                        if g['leg'] >= n_rev:
                            g['phase'] = 'done'
                        else:
                            g['pause'] = int(pauses[g['leg']] * fps)
                            g['runner'], g['chaser'] = cha, run
                            g['wps'] = list(legs[g['leg']])
            elif ph == 'walk_off':
                # 2026-10-22: walk off together side by side along the sidewalk (following its curve), each on a
                # fixed line from the kerb. The navmesh AI used before split them up and walked one child right
                # on the kerb edge (nominal 000/001/013); the kerb-side child now keeps >= 1.0 m from the kerb.
                for kid, d in ((kid_a, stroll_d[0]), (kid_b, stroll_d[1])):
                    dirn = stroll_dir(kid.get_location(), d)
                    walk(kid, dirn if dirn is not None else carla.Vector3D(0, 0, 0), v if dirn is not None else 0.0)
            elif ph == 'done':
                # phase 2: step back onto the sidewalk when the game ends (they used to stop wherever the last leg
                # ended - often in the street right in front of the ego, which then waited until the clip ended)
                for kid, side in ((kid_a, -0.35), (kid_b, 0.35)):
                    kl = kid.get_location()
                    if kerb_dist(kl) > -args.edge_offset + 0.2:
                        a_k = (kl.x - kerb.x) * axis.x + (kl.y - kerb.y) * axis.y
                        d_k = su.unit2d(kl, plan_point(a_k, -args.edge_offset + side - 0.3))
                        walk(kid, d_k, v * 0.8)
                        step_up_if_stuck(kid, d_k, i)
                    else:
                        walk(kid, su.unit2d(kl, centre), 0.0)

            la, lb, le = kid_a.get_location(), kid_b.get_location(), ego.get_location()
            tracks.append([round(la.x, 2), round(la.y, 2), round(lb.x, 2), round(lb.y, 2),
                           1 if g['runner'] is kid_a else 2, round(le.x, 2), round(le.y, 2),
                           round(su.speed(kid_a), 2), round(su.speed(kid_b), 2),
                           int(kerb_dist(la) > 0), int(kerb_dist(lb) > 0)])
            return f'{args.variant} t={i / fps:5.1f}s kids={g["phase"]} reversals={len(g["reversals"])} ego={g["ego"]}'

        n = su.record_loop(sess, args, out_dir, n_frames, step, f'{SCENE} [{args.variant}] seed {args.seed}')
        cam_meta = {name: su.camera_meta(c, args) for name, (c, _) in sess.cameras.items()}

    if args.preview:
        print(f'[preview] stills in {out_dir}')
        return
    rev = g['reversals']
    start = rev[0] if rev else None
    end_f = min(n - 1, rev[-1] + int(round(fps))) if rev else None
    if g['phase'] == 'game':        # clip ended mid-game: anomaly runs to the last frame
        start, end_f = (start if start is not None else game_start), n - 1
    meta = {
        'scene': SCENE, 'category': 'child.chasing_game_between_agents', 'variant': args.variant,
        'seed': args.seed, 'town': args.town, 'site': args.site, 'weather': weather, **su.timing_meta(args),
        **({'xodr': str(Path(args.xodr).resolve())} if args.xodr else {}),
        'red_light_scale': args.red_scale, 'ego_model': ego_model, 'ego_color': ego_color,
        'views': list(cam_meta), 'cameras': cam_meta,
        'ego_camera_mount': {'x': su.EGO_CAM.location.x, 'z': su.EGO_CAM.location.z,
                             'pitch': su.EGO_CAM.rotation.pitch},
        'children_blueprints': [k.id for k in kids], 'speed_mps': round(v, 3), 'segment_m': round(seg_len, 2),
        'segment_ends': [[end[-1].x, end[-1].y], [end[1].x, end[1].y]],
        'game_start_frame': game_start, 'reversal_frames': rev, 'skipped_waypoints': g['skipped'], 'kerb_step_ups': g['step_ups'],
        'ego_yields': g['yields'],
        'ego_lane': ego_lane, 'ego_cruise_kmh': round(ego_kmh, 1), 'ego_slow_kmh': round(v_slow * 3.6, 1),
        'ego_key_frame': key_i, 'ego_view_gap_m': VIEW_GAP,
        'description': ('two children chase each other back and forth on the sidewalk next to the road at '
                        'normal speed, repeatedly darting off the kerb into the street and back') if args.variant == 'anomaly' else
                       'two children chat, then walk off together along the sidewalk at the same speed',
        'track_columns': ['kidA_x', 'kidA_y', 'kidB_x', 'kidB_y', 'runner(1=A,2=B)', 'ego_x', 'ego_y',
                          'kidA_speed', 'kidB_speed', 'kidA_in_street', 'kidB_in_street'],
        'game_plan': [[[round(a, 2), round(d, 2)] for a, d in leg] for leg in legs],
        'game_plan_columns': ['along_m_from_centre', 'metres_from_kerb(+street,-sidewalk)'],
    }
    if args.variant == 'nominal':
        start = end_f = None
    p = su.write_labels(out_dir, meta, n, start, end_f, tracks)
    print(f'[{SCENE}] wrote {n} frames, reversals={len(rev)}, anomaly={start}-{end_f}, labels -> {p}')


if __name__ == '__main__':
    main()
