---
name: fix-clip
description: Fix specific rendered clips (wrong or stuck behaviour, anomaly too late or not visible, occluded, too dark, an extra unintended anomaly, trimming) by fixing the scene code and re-rendering only those clips. Use when the user points at particular clips that look wrong.
argument-hint: "<label>/<variant>_NNN in train|test: what is wrong"
---

The user's report: $ARGUMENTS

Follow `docs/workflows/fix_clip.md` step by step (read it now), with the rules in `AGENTS.md`.
