# Annotation Guidelines for the Original 1,000-Image Queue

These guidelines describe the original annotation plan. See the root README for the packaged split sizes and roles.

## Planned split roles

- `train_s1`: 600 new images for training only.
- `validation_s2`: 100 new images for model selection and threshold calibration only.
- `test_s3_rain`: 300 planned images for independent testing. Review test metrics only after freezing the model, loss, and threshold.

## Class and annotation rules

- Use `water puddle` as the class label.
- Trace the visible puddle boundary with a polygon.
- For images without puddles, leave the `shapes` list empty and set `scene_label` to `negative` in the manifest.
- If a boundary is unclear, trace only the part you can identify and set `quality_status` to `uncertain_boundary`.

## Hard negatives

- Wet pavement with no visible standing water.
- Road reflections, shadows, and markings.
- Manhole covers and reflections from metal, glass, or vehicles.
- Drains, pavement repairs, and abrupt temperature changes.

## Quality control

1. Review boundaries at a larger scale after the first annotation pass.
2. Randomly select at least 100 images for a second review.
3. Keep every image in its assigned split.
4. Keep test assignments fixed regardless of model predictions.
5. Retain the original `imageWidth=640` and `imageHeight=480` in each JSON file.
