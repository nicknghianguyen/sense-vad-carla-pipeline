"""Ask the running CARLA server what can be customized, so nothing has to be guessed.

Usage:
  python3 list_options.py                    # summary: maps, weathers, blueprint counts, sensor types
  python3 list_options.py --sensors          # every sensor type with its settable attributes and defaults
  python3 list_options.py --blueprints       # every vehicle / walker / prop blueprint with key attributes
  python3 list_options.py --json opts.json   # everything, machine-readable

Use the names it prints with --rig (sensor types and attributes), --cam-attr (camera attributes), --weather /
--weather-param, --ego-model, --bg-vehicle-filter and in new scenes (props, walkers).
"""
import argparse
import json
import sys
from pathlib import Path

import carla

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene_utils as su  # noqa: E402
import extras  # noqa: E402


def collect(client):
    world = client.get_world()
    bl = world.get_blueprint_library()

    def attrs(bp):
        out = {}
        for a in bp:
            if a.is_modifiable and not a.id.startswith('ros_') and a.id != 'role_name':
                try:
                    d = a.as_str()
                except Exception:   # some attributes (e.g. lidar points_per_second) are not strings
                    d = str(a.recommended_values[0]) if a.recommended_values else ''
                out[a.id] = {'default': d, 'recommended': list(a.recommended_values)}
        return out

    presets = [k for k in dir(carla.WeatherParameters) if k[0].isupper() and
               isinstance(getattr(carla.WeatherParameters, k), carla.WeatherParameters)]
    vehicles = []
    for bp in bl.filter('vehicle.*'):
        vehicles.append({'id': bp.id,
                         'wheels': bp.get_attribute('number_of_wheels').as_int() if bp.has_attribute('number_of_wheels') else None,
                         'base_type': bp.get_attribute('base_type').as_str() if bp.has_attribute('base_type') else '',
                         'colors': list(bp.get_attribute('color').recommended_values) if bp.has_attribute('color') else []})
    walkers = [{'id': bp.id, 'age': bp.get_attribute('age').as_str() if bp.has_attribute('age') else '',
                'gender': bp.get_attribute('gender').as_str() if bp.has_attribute('gender') else ''}
               for bp in bl.filter('walker.pedestrian.*')]
    return {
        'server_version': client.get_server_version(),
        'current_map': world.get_map().name,
        'maps': sorted({m.split('/')[-1] for m in client.get_available_maps()}),
        'weather_pipeline_pool': su.WEATHER_PRESETS,
        'weather_carla_presets': presets,
        'weather_params': list(extras.WEATHER_KEYS),
        'map_layers': list(extras.LAYERS),
        'sensors': {bp.id: attrs(bp) for bp in bl.filter('sensor.*')},
        'vehicles': vehicles,
        'walkers': walkers,
        'props': sorted(bp.id for bp in bl.filter('static.prop.*')),
        'lights': {g: len(world.get_lightmanager().get_all_lights(getattr(carla.LightGroup, g)))
                   for g in ('Street', 'Building', 'Other')},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--host', default='localhost')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--sensors', action='store_true')
    ap.add_argument('--blueprints', action='store_true')
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    client = carla.Client(a.host, a.port)
    client.set_timeout(30.0)
    d = collect(client)
    if a.json:
        Path(a.json).write_text(json.dumps(d, indent=1))
        print(f'wrote {a.json}')
        return
    print(f'server {d["server_version"]}, current map {d["current_map"]}')
    print('maps:', ' '.join(d['maps']))
    print('weather (random pool):', ' '.join(d['weather_pipeline_pool']))
    print('weather (any CARLA preset for --weather):', ' '.join(d['weather_carla_presets']))
    print('--weather-param keys:', ' '.join(d['weather_params']))
    print('map layers (--hide-layers, _Opt maps):', ' '.join(d['map_layers']))
    print('lights:', d['lights'])
    print(f'{len(d["vehicles"])} vehicles, {len(d["walkers"])} walkers, {len(d["props"])} props')
    print('sensor types:', ' '.join(s.replace('sensor.', '') for s in d['sensors']))
    if a.sensors:
        for sid, at in d['sensors'].items():
            print(f'\n{sid}')
            for k, v in sorted(at.items()):
                rec = f'  (recommended: {", ".join(v["recommended"])})' if v['recommended'] else ''
                print(f'  {k} = {v["default"]}{rec}')
    if a.blueprints:
        print('\nvehicles:')
        for v in d['vehicles']:
            print(f'  {v["id"]:40s} wheels={v["wheels"]} type={v["base_type"]}')
        print('\nwalkers:')
        for w in d['walkers']:
            print(f'  {w["id"]:28s} {w["age"]:7s} {w["gender"]}')
        print('\nprops:')
        print('  ' + '\n  '.join(d['props']))


if __name__ == '__main__':
    main()
