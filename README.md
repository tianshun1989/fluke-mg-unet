# fluke-mg-unet
fluke采集的mg-unet所用数据集

## MG-UNet Roadside Thermal Puddle Segmentation

**数据来源 / Dataset source**

长安大学田顺课题组（交通气象与行车安全技术课题组）

Tian Shun Research Group (Transportation Meteorology and Driving Safety Technology Research Group), Chang’an University

| Split ID | Directory | Samples | Purpose |
|---|---|---:|---|
| S1 | train | 704 | Training |
| S2 | val | 198 | Validation and checkpoint selection |
| S3 | test | 300 | Same-source auxiliary validation and configuration review |

- `images/` contains thermal images, `labels/` contains Labelme puddle polygons in JSON, and `temperature/` contains raw temperature matrices in CSV. Matching files share the same stem.
- `splits/` lists relative image paths. `metadata/manifest.csv` links each image to its annotation, temperature matrix, and manuscript split.
- `configs/` contains the recorded settings for the residual U-Net baseline (F000), MG-UNet (F011), and the shared configuration for the eight module combinations.
- `scripts/` contains the archived training and experiment scripts. Some defaults reference paths on the original machine. Configure those paths for your local environment before running the scripts.
- `docs/figures/` contains Figures 1–10. See [Figure index](metadata/figure-index.md) for captions and [Annotation guidelines](metadata/annotation-guidelines.md) for the original annotation protocol.

This dataset is for binary puddle segmentation and uses Labelme polygon annotations. `data.yaml` indexes the dataset. The JSON `imagePath` entries use relative paths. Polygon coordinates, class labels, embedded images, and temperature values are preserved.
