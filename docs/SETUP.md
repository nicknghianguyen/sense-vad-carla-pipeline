# Setup: from an empty machine to the first clip

Tested on: Ubuntu 22.04, NVIDIA RTX 5090 (32 GB), 16 CPU cores, 60 GB RAM, CARLA 0.9.16 prebuilt (UE 4.26),
Python 3.10. Other NVIDIA GPUs with Vulkan support should work; the minimum has not been tested (the server used
about 6-7 GB of GPU memory for one render with both cameras, and up to ~31 GB was seen over long batches).

## 1. CARLA 0.9.16 (the simulator; not part of this repo)
1. Download the Linux package `CARLA_0.9.16.tar.gz` from the CARLA GitHub releases page (tag `0.9.16`) and
   extract it anywhere, e.g. `~/CARLA_0.9.16` (about 20 GB extracted; the folder has `CarlaUE4.sh` and
   `PythonAPI/`). The extra maps package is not needed: the pipeline uses Town01, 02, 03, 04, 05 and 10HD.
2. Tell the code where it is (add this to `~/.bashrc`):
   ```bash
   export CARLA_ROOT=~/CARLA_0.9.16
   ```
   (or prefix one command: `CARLA_ROOT=~/CARLA_0.9.16 python3 ...`). The scenes import CARLA's navigation agents from `$CARLA_ROOT/PythonAPI/carla/agents`. Without `CARLA_ROOT` they
   stop with a message saying so.
3. NVIDIA driver with Vulkan (`vulkaninfo | head` should list the GPU). `sudo apt install libomp5` if the server
   complains about `libomp`.

## 2. Python environment
Python 3.10 is what the clips were made with (3.11 / 3.12 also have CARLA wheels, untested here).
```bash
conda create -n sensevad python=3.10 -y && conda activate sensevad      # or python3.10 -m venv .venv
pip install -r requirements.txt
# if `pip install carla==0.9.16` fails, use the wheel that ships with CARLA:
pip install $CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.16-cp310-cp310-manylinux_2_31_x86_64.whl
sudo apt install ffmpeg            # H.264 encoding, trimming and frame counts (ffmpeg + ffprobe)
```
Without ffmpeg the videos stay in the mp4v codec (a warning is printed) and `trim_start.py` cannot run.

## 3. Start the server
```bash
cd $CARLA_ROOT && ./CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=2000 &
pgrep -l CarlaUE4                 # running?
```
It takes 20-60 s before clients can connect. Without `-RenderOffScreen` you also get the spectator window.
One server = one render at a time (synchronous mode). The scenes connect to `localhost:2000` (`--host`, `--port`
to change; the Traffic Manager uses port 8000, `--tm-port`).

## 4. Check the setup
```bash
cd scenes
python3 list_options.py                      # connects, prints maps, weathers, sensor types
python3 scene_template.py --seed 0 --preview --out ../out/smoke         # stills every 2 s, ~1 min
python3 scene_template.py --seed 0 --variant anomaly --view both --frames none --no-display --out ../out/smoke < /dev/null
python3 scene_template.py --seed 0 --variant nominal --view both --frames none --no-display --out ../out/smoke < /dev/null
python3 stuck_check.py ../out/smoke && python3 cctv_check.py ../out/smoke -v
```
Expected: `../out/smoke/scene_template/{anomaly,nominal}_000/` with `ego/video.mp4`, `cctv/video.mp4` and
`labels.json`; the anomaly clip has a non-null `anomaly_start_frame`, the nominal one null. A clip takes about
40-90 s with both cameras on a fresh server (see the costs below). This is a smoke test of the setup only;
for a released clip use `render_manifest.py --only` ([REPRODUCE.md](REPRODUCE.md)).

## 5. Costs to plan for
| Item | Measured |
|---|---|
| One clip, both cameras | 40-90 s for most scenes when run alone on an RTX 5090; the logged dataset batches averaged 3-5 min per clip (slower scenes, long clips, server restarts). 30-50 MB (H.264) |
| Train set (210 clips) | ~9 h, ~7.6 GB |
| Test set (64 clips) | ~3 h, ~2.3 GB |
| One clip with every example rig + boxes | ~4.5 min, ~1.7 GB (raw depth PNGs and LiDAR are the big parts) |

## 6. When something goes wrong
| Symptom | Fix |
|---|---|
| `time-out ... while waiting for the simulator` | The server is not running, still loading, or crashed. Check `pgrep -l CarlaUE4`, restart, wait, retry. |
| The server dies mid-batch (`VK_ERROR_DEVICE_LOST`, signal 11) | Restart it and re-run the same batch command: existing clips are skipped (`--skip-existing` / manifest resume). |
| `CARLA agents package not found` | Set `CARLA_ROOT`. |
| `ModuleNotFoundError: shapely / networkx` | `pip install -r requirements.txt` (CARLA's agents need them). |
| A render hangs | Don't run `trim_start.py` (6 parallel ffmpeg jobs) or other heavy jobs while rendering; one render at a time. |
| Night clips too dark | Expected for some presets; use a day `--weather`, or brighter street lamps with `--light-scale 3` ([CUSTOMIZE.md](CUSTOMIZE.md)). |
