"""Map ground truth for a rendered clip: which lane each tracked actor is on, every few frames.

Runs in the CARLA Python environment against the server that just rendered the clip (same map still loaded):
  python road_probe.py <clip_dir> [--every 5] [--host localhost --port 2000]
Writes <clip_dir>/road_probe.json: {role: [[frame, lane_type, road_id, lane_id, side], ...]} with side = 'road'
for traffic lanes, 'edge' for shoulders, 'R'/'L' for a sidewalk right/left of its road's reference line (sign of lane_id), '' off-map.
"""
import argparse
import json
import sys
from pathlib import Path

import carla

ROAD = {'Driving', 'Bidirectional', 'Parking', 'Biking'}     # Shoulder = the kerb edge strip: 'edge'


def lane_at(cmap, x, y, z):
    loc = carla.Location(x=x, y=y, z=z)
    best = None
    for lt in (carla.LaneType.Sidewalk, carla.LaneType.Driving | carla.LaneType.Bidirectional |
               carla.LaneType.Parking | carla.LaneType.Biking | carla.LaneType.Shoulder):
        wp = cmap.get_waypoint(loc, project_to_road=True, lane_type=lt)
        if wp is None:
            continue
        d = wp.transform.location.distance(carla.Location(x=x, y=y, z=wp.transform.location.z))
        inside = d <= wp.lane_width / 2.0 + 0.15                     # the actor is inside that lane's strip
        if inside and (best is None or d < best[0]):
            best = (d, wp)
    if best is None:
        return ['', -1, 0, '']
    wp = best[1]
    lt = str(wp.lane_type).split('.')[-1]
    side = 'road' if lt in ROAD else 'edge' if lt == 'Shoulder' else ('R' if wp.lane_id < 0 else 'L')
    return [lt, wp.road_id, wp.lane_id, side]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('clip')
    ap.add_argument('--every', type=int, default=5)
    ap.add_argument('--host', default='localhost')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--load-map', action='store_true',
                    help='load the clip\'s map if the server has another one (held-out scoring of ChatScene tracks)')
    a = ap.parse_args()
    L = json.loads((Path(a.clip) / 'labels.json').read_text())
    T = L.get('tracks') or []
    if not T or not isinstance(T[0], list):
        sys.exit('no kit-style tracks')
    client = carla.Client(a.host, a.port)
    client.set_timeout(30.0)
    cmap = client.get_world().get_map()
    want = L.get('town') or L.get('map')
    if want and not cmap.name.endswith(want) and a.load_map:
        client.set_timeout(120.0)
        cmap = client.load_world(want).get_map()
    if want and not cmap.name.endswith(want):           # wrong map = silently wrong ground truth: refuse
        sys.exit(f'server map {cmap.name} is not the clip\'s {want}: probe right after rendering the clip')
    out = {}
    for i in range(0, len(T), a.every):
        for r in T[i]:
            role, x, y, z = r[0], r[1], r[2], r[3]
            if abs(x) + abs(y) < 1e-3:
                continue
            out.setdefault(role, []).append([i] + lane_at(cmap, x, y, z))
    (Path(a.clip) / 'road_probe.json').write_text(json.dumps({'every': a.every, 'map': cmap.name, 'roles': out}))
    print(f'probed {len(out)} roles')


if __name__ == '__main__':
    main()
