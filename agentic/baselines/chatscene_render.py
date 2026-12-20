"""Diagnostic CARLA render of unchanged ChatScene output using native Scenic.

Explicit evaluation additions: external CARLA autopilot for ego, fixed observation
camera, daylight, tracks. This is NOT the paper's SafeBench RL evaluation, nor a
ChatScene-generated CCTV rig or nominal twin. Requires its bundled Scenic + CARLA.
"""
import argparse
import json
import math
import queue
import random
import subprocess
import time
import traceback
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenario', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=770)
    parser.add_argument('--port', type=int, default=2000)
    parser.add_argument('--tm-port', type=int, default=8017)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    import carla
    import numpy as np
    import scenic
    random.seed(args.seed)
    np.random.seed(args.seed)
    dt = .039
    result = {'status': 'starting', 'seed': args.seed, 'timestep': dt,
              'requested_steps': args.steps, 'ego_controller': 'CARLA Traffic Manager autopilot',
              'camera': 'externally supplied fixed observation camera',
              'native_safebench_evaluation': False, 'nominal_twin': False}
    tracks, resources = [], {}
    simulator = None
    started = time.monotonic()
    try:
        scenario = scenic.scenarioFromFile(str(args.scenario.resolve()), params={
            'render': 0, 'weather': 'ClearNoon', 'port': args.port,
            'traffic_manager_port': args.tm_port, 'timestep': dt, 'timeout': 60})
        scene, iterations = scenario.generate(maxIterations=2000)
        result['sample_iterations'] = iterations
        result['sampled_params'] = {k: v for k, v in scene.params.items()
                                    if isinstance(v, (str, float, int, bool))}
        # The bundled model.scenic omits traffic_manager_port from its factory.
        # Instantiate the same native simulator with an explicit free TM port.
        from scenic.simulators.carla.simulator import CarlaSimulator
        simulator = CarlaSimulator(scene.params['carla_map'], scene.params['map'],
            port=args.port, timeout=60, render=False, timestep=dt,
            traffic_manager_port=args.tm_port)
        simulator.tm.set_random_device_seed(args.seed)
        native_create = simulator.createSimulation

        def create(scene, verbosity=0):
            sim = native_create(scene, verbosity=verbosity)
            resources['sim'] = sim
            ego = sim.objects[0].carlaActor
            ego.set_autopilot(True, simulator.tm.get_port())
            adversary = sim.objects[1].carlaActor
            e, a = ego.get_location(), adversary.get_location()
            target = carla.Location((e.x+a.x)/2, (e.y+a.y)/2, 1)
            forward = ego.get_transform().get_forward_vector()
            location = carla.Location(target.x - 15*forward.x - 13*forward.y,
                                      target.y - 15*forward.y + 13*forward.x, 13)
            delta = target - location
            rotation = carla.Rotation(pitch=math.degrees(math.atan2(delta.z, math.hypot(delta.x, delta.y))),
                                      yaw=math.degrees(math.atan2(delta.y, delta.x)))
            transform = carla.Transform(location, rotation)
            blueprint = sim.world.get_blueprint_library().find('sensor.camera.rgb')
            for key, value in [('image_size_x', '1280'), ('image_size_y', '720'), ('fov', '100')]:
                blueprint.set_attribute(key, value)
            camera = sim.world.spawn_actor(blueprint, transform)
            resources['camera'] = camera
            images = queue.Queue()
            camera.listen(images.put)
            video = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo',
                '-pix_fmt', 'bgra', '-s', '1280x720', '-r', '20', '-i', '-', '-an',
                '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
                str(args.out / 'observation.mp4')], stdin=subprocess.PIPE)
            resources['video'] = video
            result['camera_transform'] = {'location': [location.x, location.y, location.z],
                                          'rotation': [rotation.pitch, rotation.yaw, rotation.roll], 'fov': 100}
            def record():
                row = {'frame': len(tracks), 't_s': len(tracks)*dt, 'actors': []}
                for obj in sim.objects:
                    actor = obj.carlaActor
                    pos, vel = actor.get_location(), actor.get_velocity()
                    ground = carla.Location(pos.x, pos.y, 0)
                    road = sim.map.get_waypoint(ground, project_to_road=True, lane_type=carla.LaneType.Driving)
                    road_dist = math.hypot(pos.x-road.transform.location.x, pos.y-road.transform.location.y)
                    row['actors'].append({'type': actor.type_id, 'id': actor.id,
                        'position': [pos.x, pos.y, pos.z], 'speed': math.sqrt(vel.x**2+vel.y**2+vel.z**2),
                        'in_driving_lane': road_dist <= road.lane_width/2,
                        'distance_to_lane_center': road_dist, 'lane_width': road.lane_width})
                tracks.append(row)
            record()
            def step():
                frame_id = sim.world.tick()
                while True:
                    frame = images.get(timeout=20)
                    if frame.frame == frame_id:
                        break
                    if frame.frame > frame_id:
                        raise RuntimeError('Camera frame mismatch')
                video.stdin.write(frame.raw_data)
                record()
            sim.step = step
            native_destroy = sim.destroy
            def destroy():
                resources.pop('sim', None)
                if resources.pop('camera', None) is not None:
                    camera.stop()
                    camera.destroy()
                if resources.pop('video', None) is not None:
                    video.stdin.close()
                    if video.wait(timeout=60) != 0:
                        raise RuntimeError('ffmpeg failed')
                native_destroy()
            sim.destroy = destroy
            return sim
        simulator.createSimulation = create
        simulation = simulator.simulate(scene, maxSteps=args.steps, maxIterations=1)
        result['status'] = 'completed' if simulation is not None else 'rejected'
    except Exception as exc:
        result.update(status='error', error_type=type(exc).__name__, error=str(exc))
        (args.out / 'traceback.txt').write_text(traceback.format_exc())
    finally:
        camera = resources.pop('camera', None)
        if camera is not None:
            camera.stop()
            camera.destroy()
        video = resources.pop('video', None)
        if video is not None:
            video.stdin.close()
            video.wait(timeout=60)
        remaining_sim = resources.pop('sim', None)
        if remaining_sim is not None:
            remaining_sim.destroy()
        if simulator is not None:
            simulator.destroy()
        (args.out / 'tracks.json').write_text(json.dumps(tracks))
        result['recorded_states'] = len(tracks)
        if tracks:
            actor = [row['actors'][1] for row in tracks]
            result['pedestrian_initial_in_driving_lane'] = actor[0]['in_driving_lane']
            result['pedestrian_in_driving_lane_s'] = sum(a['in_driving_lane'] for a in actor[1:])*dt
            p0, p1 = actor[0]['position'], actor[-1]['position']
            result['pedestrian_displacement_m'] = math.hypot(p1[0]-p0[0], p1[1]-p0[1])
            result['pedestrian_max_speed_mps'] = max(a['speed'] for a in actor)
        result['wall_s'] = round(time.monotonic()-started, 3)
        (args.out / 'result.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    return 0 if result['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
