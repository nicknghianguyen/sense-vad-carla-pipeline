title: a walker crosses the whole road to the far sidewalk (needs ALLOW_STREET = True)
keywords: cross, crossing, jaywalk, road, street, lane, step off, kerb, curb, dash, dart
source: vehicle_pedestrian_collision.py (pedestrian part)
```python
ALLOW_STREET = True                                       # class attribute: the sidewalk guard would stop the walker
ONCOMING = 0                                              # autopilot cars ignore pedestrians and run them over:
CLEAR_OPP_LANE = True                                     #   keep traffic out of the lane being crossed
# setup(): start ON the sidewalk near the kerb (d < 0)
self.w = kit.spawn_walker(self.ctx, self.w_bp, s.at(self.cross_a, -0.7), kit.yaw_of(s.to_road))
# update(), in the anomaly branch, once the crossing should start:
loc = self.w.get_location()
if self.cross_dir is None:                                # fix the direction ONCE, at the start of the crossing
    self.cross_dir = s.to_road_at(loc)                    # unit vector from this sidewalk toward the road
    self.mark_start(i)                                    # the step off the kerb starts the anomaly
if s.kerb_dist(loc) < s.road_width + 2.0:                 # kerb_dist: < 0 on the sidewalk, 0 at the kerb,
    kit.walk(self.w, self.cross_dir, self.v_cross)        #   grows across the road, road_width = far kerb
    self.kerb.update(self.w, self.cross_dir, i)           # lets the walker step up the far kerb
else:                                                     # on the far sidewalk: walk on along it
    ax = s.axis_at(loc)
    kit.walk(self.w, carla.Vector3D(ax.x, ax.y, 0.0), self.v_walk)
# never use self.go() to cross: go() only moves ALONG the road, whatever d is
```
