title: a walker going along the sidewalk stops at the block end instead of walking into the junction
keywords: *
source: bag_theft.py, police_chase.py
```python
dirn = s.follow(self.w.get_location(), -1, self.d)       # direction along the sidewalk (-1 = toward the ego)
if not self.at_end and kit.road_ahead(self.w, dirn):     # the road / an intersection is < 2.5 m ahead
    self.at_end = True
if self.at_end:
    kit.stand(self.w)                                     # wait at the corner (nominal twins too!)
else:
    self.go(self.w, -1, self.d, self.v)
```
