# Optional: Cosmos-Transfer inputs (photoreal restyling) - experimental

NVIDIA Cosmos-Transfer models turn a simulator video into a more realistic one, guided by control videos (edges,
depth, segmentation) and a text prompt. This repo can produce those inputs from any clip. **Status:** input
generation is tested; running Cosmos inference was not completed in this project (the first attempt stopped at a
model licence acceptance on Hugging Face), so the inference steps below are pointers, not a tested recipe. No clip
in the SENSE-VAD synthetic sets was made with Cosmos.

There are two ways to get the control videos.

## Route 1: render the controls with the clip, then `cosmos_prep.py`
1. Render with the dashcam depth and segmentation cameras (raw lossless PNG frames at the dashcam pose):
   ```bash
   cd scenes
   python3 bag_theft.py --seed 3 --variant anomaly --view ego --control-cams --frames none --no-display --out /tmp/cos
   ```
   (`--control-cams` is the same as a rig with `camera.depth` + `camera.semantic_segmentation` named `ego_depth`
   and `ego_seg`; see [CUSTOMIZE.md](CUSTOMIZE.md).)
2. Build the Cosmos-Transfer2.5 inputs:
   ```bash
   python3 cosmos_prep.py /tmp/cos/bag_theft/anomaly_003 /tmp/cos_in \
       --prompt "Dashcam video of a city street on an overcast day, photorealistic ..." [--trim 20] [--start 0 --frames 93]
   ```
   Output in `/tmp/cos_in`: `input.mp4` (RGB), `depth.mp4` (inverse depth, normalised over the clip),
   `seg.mp4` (Cityscapes palette), `edge.mp4` (Canny), `spec.json` + `prompt.txt` (inference spec with control
   weights, default `edge=1.0, seg=1.0, depth=0.5, vis=0.3`, guidance 3).
   `--trim 20` drops the spawn-settle frames like `trim_start.py`; use `--trim 0` on a clip that was already
   trimmed. `--start/--frames` cut a chunk (Cosmos works on short chunks, e.g. 93 frames).
3. Run Cosmos-Transfer2.5 with `spec.json` following NVIDIA's cosmos-transfer2.5 repository (it needs a large GPU
   and accepting the model licences, including the guardrail model, on Hugging Face).

## Route 2: CARLA's bundled Cosmos exporter (needs a recorder log)
CARLA 0.9.16 ships `PythonAPI/examples/nvidia/cosmos/client/carla_cosmos_gen.py` (Cosmos-Transfer1 integration):
it replays a CARLA recorder log, attaches the cameras listed in a YAML file (RGB, depth, segmentation, instance,
normals, `cosmos_visualization`) to an actor, and writes the control videos. To feed it a clip from this repo:
```bash
cd scenes
python3 bag_theft.py --seed 3 --variant anomaly --view both --frames none --no-display --out /tmp/rec --record-log
# labels.json -> customization.record_log has ego_actor_id and frame0_offset_s
cd $CARLA_ROOT/PythonAPI/examples/nvidia/cosmos/client
python3 carla_cosmos_gen.py -f /tmp/rec/bag_theft/anomaly_003/recording.log --sensors cosmos_aov.yaml \
    --class-filter-config filter_semantic_classes.yaml -c <ego_actor_id> -s <frame0_offset_s> -o /tmp/cos1
```
Its own README (`README_CLIENT.md` there) covers the REST client and server for Cosmos-Transfer1. Note that it
reloads the world and runs at the log's frame rate; check the replay limits in [CUSTOMIZE.md](CUSTOMIZE.md).

## Notes
- The model sees only the RGB plus controls; labels and tracks stay valid as long as Cosmos keeps the geometry
  (high edge / segmentation weights). Check a few frames before using restyled clips for training.
- Generated OpenDRIVE roads (`xodr_gen.py`) are invisible to the depth and segmentation cameras, so only edge
  controls work there.
