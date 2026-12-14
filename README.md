# Fusion based Object Detection

This project combines a camera detector and a LiDAR detector to detect cars, pedestrians and cyclists,
and measures when fusion helps and when it does not.

- **Camera:** YOLO11s, fine-tuned on KITTI images (Project 1)
- **LiDAR:** PointPillars from OpenPCDet, pretrained on KITTI (Project 2)
- **Fusion:** late fusion, in the style of CLOCs but without training. Each LiDAR 3D box is projected
  into the image and matched to a camera box by overlap, with a class-specific threshold. Boxes both
  sensors agree on are scored up; boxes only one sensor sees are scored down.
- **Data:** 764 frames from the KITTI 3D Object Detection benchmark that neither detector was trained on

## Results

KITTI moderate difficulty, AP over 40 recall points:

| | LiDAR only | Fused | Change |
|---|---|---|---|
| Pedestrian 3D AP | 53.7 | 61.5 | +7.8 |
| Cyclist 3D AP | 62.0 | 65.0 | +2.9 |
| Car 3D AP | 79.9 | 80.6 | +0.8 |
| Car 2D AP beyond 40 m | 77.4 | 82.1 | +4.7 |

Runtime on a Tesla T4: camera 24.6 ms, LiDAR 52.8 ms, fusion 0.8 ms per frame.

## Findings

- Fusion mainly removes LiDAR false positives on thin objects (poles, posts, guardrails):
  pedestrian precision rises from 64 % to 86 %.
- The camera finds far cars and pedestrians that LiDAR barely hits; LiDAR adds mid-range cyclists
  and correct 3D positions.
- Fusion also adds errors: it reinforces mistakes both sensors share, mismatches boxes in crowds,
  and loses objects when the two detectors disagree on the class.
- Calibration matters: a rotation error above about 0.65–1.6° makes fusion worse than the better
  single sensor, while a 20 cm translation error costs under 2 AP.

## Repository

| Folder | Contents |
|---|---|
| `fusion/` | calibration and projection, box conversion, the fusion method, evaluation, drawing |
| `scripts/` | one script per step: data subset, projection, baselines, fusion, analysis, experiments, demo video |
| `colab_setup.ipynb` | the notebook that runs the whole pipeline in Google Colab |
| `frames_fusion.txt` | the IDs of the 764 evaluation frames |

The full write-up, with the calibration chain, all result tables, both experiments and the failure
cases, is in the project report.
