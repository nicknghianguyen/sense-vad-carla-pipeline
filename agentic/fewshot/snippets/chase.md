title: one person runs and another chases without ramming
keywords: chase, run, flee, thief, steal, snatch, police, pursue, follow, stalk
source: bag_theft.py
```python
vl, tl = self.victim.get_location(), self.thief.get_location()
self.go(self.thief, -1, self.d, self.v_run)                               # runner along the sidewalk
if su.dist2d(vl, tl) < 1.3:                                               # caught up: hold back, face the runner
    kit.stand(self.victim, face=su.unit2d(vl, tl))
else:
    kit.walk(self.victim, su.unit2d(vl, tl), self.v_chase)
```
