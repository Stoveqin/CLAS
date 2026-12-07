# Datasets

CLAS is evaluated on **MVTec LOCO AD** and **VID-AD**. Neither dataset is
redistributed in this repository; download them from their official sources.

## Expected layout

Both datasets follow the same MVTec-style convention, so one discovery routine
handles both:

```
<root>/<task_dir>/train/good/*.png
<root>/<task_dir>/test/...
```

`task_dir` is a category for MVTec LOCO AD and a scene for VID-AD, optionally
carrying a capture-condition suffix.

## MVTec LOCO AD

```
MVTecLOCO/
├── breakfast_box/
│   ├── train/good/000.png ...
│   └── test/{logical_anomalies,structural_anomalies}/
├── juice_bottle/
├── pushpins/
├── screw_bag/
└── splicing_connectors/
```

Five categories. The prompt library is keyed on the category name, and the
taxonomy covers 51 anomaly types across them.

```bash
python -m clas gen --library mvtec_loco \
    --normal-root /data/MVTecLOCO --output-root outputs/loco/images
```

## VID-AD

Ten base scenes, each in up to five capture conditions:

```
VID-AD/
├── Balls/
├── Balls_Cable_BG/
├── Balls_Mesh_BG/
├── Balls_Low-light_CD/
├── Balls_Blurry_CD/
├── Blocks/ ...
├── Cookies/ ...
├── Dishes/ ...
├── Fruits/ ...
├── Ropes/ ...
├── Stationery/ ...
├── Sticks/ ...
├── Tapes/ ...
└── Tools/ ...
```

| Suffix | Condition |
|---|---|
| (none) | white background |
| `_Cable_BG` | cable background |
| `_Mesh_BG` | mesh background |
| `_Low-light_CD` | low light |
| `_Blurry_CD` | blurry |

The condition changes **appearance only**, so a suffix variant reuses its base
scene's prompts. Two things still depend on the condition and are handled
automatically:

* the **change-hint thresholds** adapt per condition (Sec. 3.3);
* the **normal-variation prompt** carries a note asking the model to keep the
  capture style, so a low-light sample does not come back looking well-lit.

```bash
# every condition
python -m clas gen --library vid_ad --normal-root /data/VID-AD --conditions all

# only the plain white-background scenes
python -m clas gen --library vid_ad --normal-root /data/VID-AD --conditions ""

# only the low-light variants
python -m clas gen --library vid_ad --normal-root /data/VID-AD --conditions _Low-light_CD
```

`clas mask` reads the condition off each record's `task_dir`, so one mask pass
covers every condition:

```bash
python -m clas mask --normal-root /data/VID-AD --mask-root outputs/vidad/masks
```

## What the pipeline writes

```
outputs/loco/
├── images/
│   ├── breakfast_box/
│   │   ├── almonds_missing/011_v0.png
│   │   ├── metadata.jsonl
│   │   └── ...
│   └── ...
└── masks/
    ├── breakfast_box/
    │   └── almonds_missing/
    │       ├── 011_v0_mask.png
    │       └── 011_v0_overlay.png
    ├── masks.jsonl
    └── mask_summary.json
```

A record is the unit everything else consumes:

```json
{
  "record_version": 1,
  "dataset": "LOCO",
  "scene": "breakfast_box",
  "task_dir": "breakfast_box",
  "anomaly_type": "almonds_missing",
  "constraint": "Quantity",
  "source": "/data/MVTecLOCO/breakfast_box/train/good/011.png",
  "output": "outputs/loco/images/breakfast_box/almonds_missing/011_v0.png",
  "prompt": "Remove only all the almonds ...",
  "anomaly_desc": "A breakfast box in which ...",
  "normal_desc": "A compartmented breakfast box with ...",
  "passed": true,
  "attempts": 1,
  "judge": {"pass": true, "target_anomaly_present": true, "...": "...",
            "judge_model": "qwen-vl-max", "judge_latency_s": 3.21},
  "geometry": {"width": 1024, "height": 768}
}
```

The `source` field plus the numeric filename prefix (`011_v0.png` ← `011.png`)
is how the mask builder re-pairs an edit with its original, so keep the
generator's naming convention if you rename anything.

## Reference masks

Table 6 compares the pipeline mask against an **independently** annotated
reference. Provenance matters: the pipeline mask is automatic construction plus
the correction applied while the dataset was built, while the reference is drawn
afterwards by a different annotator who saw only the normal and the generated
image.

Lay the references out as either a mirrored tree or a flat directory; both are
found:

```
references/loco/breakfast_box/almonds_missing/011_v0_mask.png   # mirrored
references/loco/011_v0_mask.png                                 # flat
```

```bash
python tools/mask_agreement.py --manifest outputs/loco/masks/masks.jsonl \
    --reference-root references/loco --out outputs/eval/mask_agreement.json
```

## Adding a new scene

1. Add the scene to a prompt library with `normal_desc` and its `types`, each
   with `type`, `anomaly_desc` and `prompts`.
2. Map every type to a constraint family in
   `clas/prompts/data/constraint_map.json`.
3. Map every type to a mask strategy in `clas/masking/data/strategy_map.json`.
4. Run `python tools/audit_prompts.py` — it checks for missing prompts, missing
   mappings, lost placeholders and prompts that carry no negative constraint.
5. Drop the images into `<root>/<scene>/train/good/`.

Step 3 is often just `{"strategy": "OBJ", "objects": ["<object>"]}` (mark the
object in the source image) or `{"strategy": "SDS", "objects": ["<object>"]}`
(label the symmetric difference). Reach for `SRS` only when a structural prior
genuinely carries information a prompt cannot.
