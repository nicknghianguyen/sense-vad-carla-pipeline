"""cyclist_hazard: per clip - distance of the bike from the nearest sidewalk edge (kerb) over the anomaly, share of
time in the ego's lane, stop time, steering wobble (heading changes)."""
import json, glob, sys, math
from pathlib import Path
import carla
sys.path.insert(0, str(Path(__file__).resolve().parent)); import scene_utils as su
XODR = str(su.carla_root() / 'CarlaUE4/Content/Carla/Maps/OpenDrive/{}.xodr')
maps = {}
for f in sorted(glob.glob(f'{sys.argv[1]}/cyclist_hazard/*/labels.json')):
    d = json.load(open(f)); t = d['town'].replace('_Opt', '')
    m = maps.setdefault(t, carla.Map(t, open(XODR.format(t)).read()))
    T = d['tracks']; trim = d.get('trim_start_frames') or 0
    a0 = (d.get('anomaly_start_frame') or (d['trigger_frame'] - trim))
    bk = [next(e for e in fr if e[0] == 'bike') for fr in T]
    road = int(d['site'].split('road')[1])
    kd, in_ego, stop, head = [], 0, 0, []
    for k in range(a0, len(bk), 2):
        x, y, v = bk[k][1], bk[k][2], bk[k][4]
        if v < 0.3:
            stop += 2
        wp = m.get_waypoint(carla.Location(x, y, 0), project_to_road=True, lane_type=carla.LaneType.Driving)
        r = wp
        while r is not None and r.lane_type != carla.LaneType.Sidewalk:
            r = r.get_right_lane()
        if r is not None:                      # lateral distance from the inner edge of the sidewalk on the bike's right
            rv = r.transform.get_right_vector()
            off = (x - r.transform.location.x) * rv.x + (y - r.transform.location.y) * rv.y
            kd.append(-off - r.lane_width / 2)
        own = m.get_waypoint(carla.Location(x, y, 0), project_to_road=False, lane_type=carla.LaneType.Driving)
        if own is not None and own.road_id == road and own.lane_id < 0:   # the ego's direction (sites use lane -1)
            in_ego += 2
        if k + 2 < len(bk):
            head.append(math.atan2(bk[k + 2][2] - y, bk[k + 2][1] - x))
    dh = [abs((b - a + math.pi) % (2 * math.pi) - math.pi) for a, b in zip(head, head[1:]) if True]
    fps = d['fps']
    kd_s = sorted(kd)
    off_road = 2 * sum(x > 1.6 for x in kd) / fps
    print(f"{f.split('/')[-2]} {d['site']:15s} {d.get('stumble_route','-'):6s} kerb dist m: p10 {kd_s[len(kd)//10]:.2f} "
          f"median {kd_s[len(kd)//2]:.2f} p90 {kd_s[9*len(kd)//10]:.2f} | in ego lane {in_ego/fps:.1f}s | stopped {stop/fps:.1f}s "
          f"| on road (>1.6 m from kerb) {off_road:.1f}s | heading jitter {sum(dh)/max(1,len(dh))*180/math.pi:.1f} deg/step")
