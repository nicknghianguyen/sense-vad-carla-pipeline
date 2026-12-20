title: spawn a car that the scene drives (blueprint OBJECT, register it, lights)
keywords: car, vehicle, driver, traffic, taxi, van, truck, drive
source: vehicle_pedestrian_collision.py
```python
# randomize(): self.car_id = self.rng.choice(kit.car_pool(self.ctx.world))      # an id STRING
# setup():
bp = self.ctx.world.get_blueprint_library().find(self.car_id)            # string -> blueprint object
wp = s.lane_point(self.car_a)                     # waypoint in the ego's lane at along-position a (lane_id= for another lane)
self.car = self.ctx.world.try_spawn_actor(bp, carla.Transform(wp.transform.location + carla.Location(z=0.4),
                                                              wp.transform.rotation))
if self.car is None:
    raise RuntimeError('car could not be spawned')
self.ctx.sess.register(self.car)                                          # destroyed at the end of the clip
su.lights_for(self.car, self.ctx.weather_p)
# Autopilot / BasicAgent cars ignore pedestrians: a car near walkers must be braked by the scene.
# Ordinary traffic is already there (kit.run spawns background cars): only add a car if the story needs it.
```
