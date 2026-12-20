"""Read-only evidence extraction for comparison_batch outputs (Python with numpy/Pillow/matplotlib)."""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def motion(points, dt, begin=0):
    p = np.array(points, dtype=float)
    lag = max(1, round(.5 / dt))
    if len(p) <= lag:
        return {'states': len(p)}, np.zeros(len(p))
    speed = np.r_[np.zeros(lag), np.linalg.norm(p[lag:]-p[:-lag], axis=1)/(lag*dt)]
    distances = np.linalg.norm(np.diff(p, axis=0), axis=1)
    traveled = np.r_[0, np.cumsum(distances)]
    best = run = 0
    for i, v in enumerate(speed):
        valid = i >= max(begin, lag) and traveled[i] >= 2 and v < .2
        run = run + 1 if valid else 0
        best = max(best, run)
    return {'states': len(p), 'path_length_m': round(float(distances.sum()), 3),
            'displacement_m': round(float(np.linalg.norm(p[-1]-p[0])), 3),
            'max_single_frame_step_m': round(float(max(distances)), 3),
            'max_xy_speed_mps_0_5s': round(float(max(speed[begin:])), 3),
            'longest_stop_after_2m_motion_s': round(best*dt, 3)}, speed


def inspect(video, out, actors, dt, begin=0, event=None, extra=None):
    out.mkdir(parents=True, exist_ok=True)
    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=nb_frames,duration', '-of', 'json', str(video)], capture_output=True, text=True)
    streams = json.loads(probe.stdout or '{}').get('streams', [])
    if not streams or 'nb_frames' not in streams[0]:
        return {'video': str(video), 'usable_video': False}
    n = int(streams[0]['nb_frames'])
    indices = sorted(set(int(i) for i in np.linspace(min(10,n-1), n-1, 6)))
    if event is not None:
        indices = sorted(set(indices + [max(0,min(n-1,event)), max(0,min(n-1,event+round(2/dt)))]))
    canvas = Image.new('RGB', (960, 294*math.ceil(len(indices)/2)), '#eeeeee')
    draw = ImageDraw.Draw(canvas)
    for k, i in enumerate(indices):
        frame = out / ('f_%05d.png' % i)
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(video),'-vf',
                        'select=eq(n\\,%d),scale=480:-1' % i,'-frames:v','1',str(frame)],check=True)
        im = Image.open(frame).convert('RGB')
        x,y = (k%2)*480,(k//2)*294
        canvas.paste(im,(x,y+24)); draw.text((x+5,y+5),'frame %d | video %.2fs | sim %.2fs' % (i,i/20,i*dt),fill='black')
    canvas.save(out/'contact.png')
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    result = {'video': str(video), 'usable_video': True, 'frames': n, 'actors': {}, 'extra': extra}
    for name, points in actors.items():
        stats, speed = motion(points,dt,begin)
        result['actors'][name] = stats
        p = np.array(points)
        axes[0].plot(p[:,0],p[:,1],label=name)
        axes[0].scatter(p[0,0],p[0,1],s=15)
        axes[1].plot(np.arange(len(speed))*dt,speed,label=name)
    axes[0].set(xlabel='World X (m)',ylabel='World Y (m)',title='Trajectory; dot marks start')
    axes[0].axis('equal')
    axes[1].set(xlabel='Simulation time (s)',ylabel='XY speed (m/s)',title='Position-derived speed, 0.5-second intervals')
    for ax in axes: ax.legend(fontsize=7); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(out/'motion.png',dpi=130); plt.close(fig)
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('root',type=Path); a=ap.parse_args()
    root=a.root.resolve(); results=[]
    for p in sorted(root.glob('*/chatscene_*/render*/tracks.json')):
        rows=json.loads(p.read_text())
        if len(rows)<2: continue
        actors={}
        for k, actor in enumerate(rows[0]['actors']):
            if k==0: continue
            actors['actor%d %s'%(k,actor['type'])]=[r['actors'][k]['position'][:2] for r in rows]
        extra={'initial_in_driving_lane':[a['in_driving_lane'] for a in rows[0]['actors']],
               'note':'All non-ego actors shown. Legacy render result pedestrian_* keys refer to object 1, not necessarily the adversary.'}
        results.append(inspect(p.parent/'observation.mp4',p.parent/'review',actors,.039,extra=extra))
    for p in sorted(root.glob('*/ours*/idea_*/round_*/out/*/anomaly_*/labels.json')):
        L=json.loads(p.read_text()); rd=p.parents[3]; idea=json.loads((rd.parent/'idea.json').read_text())
        role=idea['main_role']; tracks=L['tracks']; actors={}
        points=[[r[1],r[2]] for row in tracks for r in row if r[0]==role]
        if len(points)!=len(tracks): continue
        actors[role]=points
        extra={'main_role':role,'anomaly_start_frame':L.get('anomaly_start_frame'),'trigger_frame':L.get('trigger_frame')}
        results.append(inspect(p.parent/'cctv/video.mp4',p.parent/'review',actors,L.get('sim_dt',.039),
                               L.get('trigger_frame') or 0,L.get('anomaly_start_frame'),extra))
    (root/'review_metrics.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))


if __name__=='__main__': main()
