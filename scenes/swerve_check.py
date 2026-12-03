import json,sys,glob,carla
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import scene_utils as su
X = str(su.carla_root() / 'CarlaUE4/Content/Carla/Maps/OpenDrive/{}.xodr')
for f in sorted(glob.glob(sys.argv[1]+'/cyclist_hazard/*/labels.json')):
    d=json.load(open(f));t=d['town'].replace('_Opt','');m=carla.Map(t,open(X.format(t)).read())
    T=d['tracks'];a0=d['anomaly_start_frame'] or d['trigger_frame'];fps=d['fps']
    kd=[];vs=[]
    for k in range(a0,len(T),2):
        b=next(e for e in T[k] if e[0]=='bike');x,y=b[1],b[2];vs.append(b[4])
        wp=m.get_waypoint(carla.Location(x,y,0),project_to_road=True,lane_type=carla.LaneType.Driving);r=wp
        while r and r.lane_type!=carla.LaneType.Sidewalk: r=r.get_right_lane()
        if r is None: continue
        rv=r.transform.get_right_vector();kd.append(-((x-r.transform.location.x)*rv.x+(y-r.transform.location.y)*rv.y)-r.lane_width/2)
    out=[k>1.3 for k in kd]; n=sum(1 for a,b in zip(out,out[1:]) if b and not a)
    runs=[];c=0
    for o in out:
        if o: c+=1
        elif c: runs.append(round(c*2/fps,1)); c=0
    mv=[v for v in vs if v>0.5]
    print(f.split('/')[-2], d['site'], 'swerves', n, 'out each (s)', runs, 'max out %.1f m'%max(kd), 'moving speed median %.1f m/s'%sorted(mv)[len(mv)//2])
