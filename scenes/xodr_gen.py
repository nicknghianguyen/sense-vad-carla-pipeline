"""Generate a simple OpenDRIVE street for CARLA's OpenDRIVE standalone mode (experimental).

Three chained roads: 1 lead-in -> 2 site road -> 3 exit (ids 1, 2, 3), each with `--lanes` driving lanes per
direction (right-hand traffic: lanes -1.. drive along the road, 1.. against it) and a raised sidewalk on both sides.
Road 2 can curve (`--curve`, 1/m). Scenes use road 2, lane -1 (its right-hand sidewalk is the event sidewalk); the
lead-in and exit give the ego room to approach (>= 45 m) and drive off (>= 40 m).

Usage: python3 xodr_gen.py OUT.xodr [--site-length 90] [--lead 70] [--tail 70] [--lanes 1] [--lane-width 3.5]
                            [--sidewalk 3.5] [--kerb 0.15] [--curve 0.006]
Use it with `child_chase_game.py --xodr OUT.xodr --site custom`, or load it with
`python3 $CARLA_ROOT/PythonAPI/util/config.py -x OUT.xodr`. Experimental: the generated world is untextured, has
no spawn points and is invisible to depth / segmentation cameras (docs/CUSTOMIZE.md).
"""
import argparse
import math


def lane(lid, typ, width, succ=None, pred=None, kerb=0.0, mark=None):
    link = ''
    if pred is not None or succ is not None:
        link = '<link>' + (f'<predecessor id="{pred}"/>' if pred is not None else '') + \
               (f'<successor id="{succ}"/>' if succ is not None else '') + '</link>'
    height = f'<height sOffset="0" inner="{kerb}" outer="{kerb}"/>' if kerb else ''
    rm = (f'<roadMark sOffset="0" type="{mark}" weight="standard" color="standard" material="standard" '
          f'width="0.15" laneChange="none"/>') if mark else ''
    return (f'<lane id="{lid}" type="{typ}" level="false">{link}'
            f'<width sOffset="0" a="{width}" b="0" c="0" d="0"/>{rm}{height}</lane>')


def road(rid, length, x, y, hdg, curve, pred, succ, a):
    geo = '<line/>' if abs(curve) < 1e-9 else f'<arc curvature="{curve}"/>'
    links = '<link>' + (f'<predecessor elementType="road" elementId="{pred}" contactPoint="end"/>' if pred else '') + \
            (f'<successor elementType="road" elementId="{succ}" contactPoint="start"/>' if succ else '') + '</link>'
    n = a.lanes

    def lk(i):        # same lane id on the neighbouring road
        return dict(pred=i if pred else None, succ=i if succ else None)

    left = [lane(n + 1, 'sidewalk', a.sidewalk, kerb=a.kerb, **lk(n + 1))] + \
           [lane(i, 'driving', a.lane_width, mark='solid' if i == n else 'broken', **lk(i)) for i in range(n, 0, -1)]
    right = [lane(-i, 'driving', a.lane_width, mark='solid' if i == n else 'broken', **lk(-i)) for i in range(1, n + 1)] + \
            [lane(-(n + 1), 'sidewalk', a.sidewalk, kerb=a.kerb, **lk(-(n + 1)))]
    centre = ('<lane id="0" type="none" level="false"><roadMark sOffset="0" type="solid" weight="standard" '
              'color="yellow" material="standard" width="0.15" laneChange="none"/></lane>')
    return (f'<road name="road{rid}" length="{length:.4f}" id="{rid}" junction="-1">{links}'
            f'<planView><geometry s="0" x="{x:.4f}" y="{y:.4f}" hdg="{hdg:.6f}" length="{length:.4f}">{geo}</geometry>'
            f'</planView><elevationProfile><elevation s="0" a="0" b="0" c="0" d="0"/></elevationProfile>'
            f'<lateralProfile/><lanes><laneSection s="0"><left>{"".join(left)}</left><center>{centre}</center>'
            f'<right>{"".join(right)}</right></laneSection></lanes></road>')


def advance(x, y, hdg, length, curve):
    if abs(curve) < 1e-9:
        return x + length * math.cos(hdg), y + length * math.sin(hdg), hdg
    h2 = hdg + curve * length
    return x + (math.sin(h2) - math.sin(hdg)) / curve, y - (math.cos(h2) - math.cos(hdg)) / curve, h2


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out')
    ap.add_argument('--site-length', type=float, default=90.0)
    ap.add_argument('--lead', type=float, default=70.0, help='lead-in road length (m), >= 45 for the ego start')
    ap.add_argument('--tail', type=float, default=70.0, help='exit road length (m), >= 40')
    ap.add_argument('--lanes', type=int, default=1, help='driving lanes per direction')
    ap.add_argument('--lane-width', type=float, default=3.5)
    ap.add_argument('--sidewalk', type=float, default=3.5, help='sidewalk width (m)')
    ap.add_argument('--kerb', type=float, default=0.15, help='sidewalk height above the road (m)')
    ap.add_argument('--curve', type=float, default=0.006, help='site road curvature (1/m, + = left; 0 = straight)')
    a = ap.parse_args()
    roads = []
    x, y, hdg = -a.lead, 0.0, 0.0
    for rid, length, curve, pred, succ in ((1, a.lead, 0.0, None, 2), (2, a.site_length, a.curve, 1, 3),
                                           (3, a.tail, 0.0, 2, None)):
        roads.append(road(rid, length, x, y, hdg, curve, pred, succ, a))
        x, y, hdg = advance(x, y, hdg, length, curve)
    xml = ('<?xml version="1.0" standalone="yes"?>\n<OpenDRIVE><header revMajor="1" revMinor="4" name="custom_street" '
           'version="1.00" north="0" south="0" east="0" west="0">'
           '<geoReference><![CDATA[+proj=tmerc +lat_0=0 +lon_0=0 +k=1 +x_0=0 +y_0=0 +datum=WGS84]]></geoReference>'
           '</header>\n' + '\n'.join(roads) + '\n</OpenDRIVE>\n')
    with open(a.out, 'w') as f:
        f.write(xml)
    print(f'{a.out}: 3 roads ({a.lead:.0f} + {a.site_length:.0f} + {a.tail:.0f} m), {a.lanes} lane(s)/direction, '
          f'sidewalk {a.sidewalk} m at +{a.kerb} m, curve {a.curve}')


if __name__ == '__main__':
    main()
