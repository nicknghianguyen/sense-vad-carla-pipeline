# Workflow: fix specific clips

Input: one or more clips (`<label>/<variant>_NNN` in train or test) and what is wrong: wrong or stuck behaviour,
anomaly too late or not visible, occluded, too dark, an extra unintended anomaly, trimming. Work in `scenes/`.
Re-render **only** the clips named; report others with the same problem and touch them only after the user says so.

## 1. Locate and read the clip
- Path: `dataset_train/<label>/<variant>_NNN/` or `dataset_test/...`. Print its `labels.json` meta (everything
  except `tracks`, `cameras`, `frame_labels`): seed, site, weather, layout, trigger, key moment, anomaly frames,
  guard counters.
- Frame indices in a dataset are **after trimming** (20 frames removed): video time of frame i = i / 20 s; the
  render index is i + 20.

## 2. Diagnose from data before changing code
- **Tracks:** `[role, x, y, z, speed]` per actor per frame (`view_check.py ROLE file --list` prints the roles).
  Look at positions, speeds, gaps and z around the problem.
- **Visibility / "the ego passed before it happened":** `python3 view_check.py <role> <labels.json>`. Good is
  >= ~20 m ahead, <= ~35 deg, >= 4 s in view. Compare `trigger_frame + key_moment_s / sim_dt` with the actual
  anomaly start: a late event means `key()` is wrong.
- **Stuck people:** `python3 stuck_check.py <dataset>` (or a scratch copy of the clip folder).
- **CCTV coverage:** `python3 cctv_check.py <root> -v` (field of view only; occlusion needs a look at frames).
- **Flying or launched actors:** a sudden z rise or speed spike in the tracks.
- **Too dark:** a night or fog weather. Check `ego_model`: `vehicle.audi.a2` has no working headlights.
  `--light-scale 3` (brighter street lamps, see [CUSTOMIZE.md](../CUSTOMIZE.md)) can help at night; it changes
  only the lighting, not the people or timing.
- **Look at frames** (ffmpeg, then open the images):
  `ffmpeg -v error -y -ss <s> -i <clip>/<ego|cctv>/video.mp4 -frames:v 1 -vf scale=640:-1 <scratch>/f.jpg`.
- **Reproduce with prints if needed:** a scratch copy of the scene with debug prints, headless
  (`--view cctv --frames none --no-video --out <scratch>`).
- **Check the whole label for the same problem:** loop the check over every clip of the label in both datasets,
  report the list, and ask before fixing clips the user didn't name.

[LESSONS.md](../LESSONS.md) lists past fixes of each kind; read the matching ones first.

## 3. Fix
- **Smallest fix first:** weather only → re-render with `--weather <a day preset>` (no code change); otherwise fix
  the scene code.
- **Keep every other clip reproducible:**
  - never add, remove or reorder random draws (override after the draw);
  - new behaviour goes behind an option or default that leaves other seeds unchanged, or state which future renders
    change;
  - if a code fix changes something not asked for in this clip, add an option that keeps the old behaviour (as
    `unattended_bag.py --drop-earlier 0`) and use it.

## 4. Test, then render
1. **Headless test** into a scratch folder with the clip's exact settings. Show before/after numbers from the check
   that found the problem.
2. **Back up** each clip folder (and the annotation file) before overwriting it, and say where.
3. **Render with exactly the original settings** (the clip's manifest row has them):
   ```bash
   python3 render_manifest.py ../manifests/train.csv --out <scratch> --only <label>/<variant>_NNN   # test first
   # then into the dataset (after deleting or moving the old clip folder, which is skipped otherwise):
   python3 render_manifest.py ../manifests/train.csv --out ../dataset_train --only <label>/<variant>_NNN
   ```
   If you changed a flag (e.g. `--weather`), update the clip's manifest row too.
4. Trimming and annotations are done by `render_manifest.py` (never trim while a render writes into that folder).
   End trims: `python3 trim_end.py <clip dir> --frames <n>`.

## 5. Verify
- Re-run the diagnosing check on the new clip and look at frames from both views at the key moment.
- Check the exit code and log: "wrote N frames" followed by a crash still needs fixing.
- Diff the regenerated annotation file against the backup and explain every changed line.

## Report
Per clip: the cause, the fix, before → after numbers, what you saw in the frames, the annotation changes, other
clips with the same problem (not touched), and where the backups are. Don't commit unless asked.
