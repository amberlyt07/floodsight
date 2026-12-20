# External water-segmentation benchmark

Status: completed external benchmark. The full research objective remains incomplete.

| Model | IoU | F1 | Precision | Recall | Frames |
|---|---:|---:|---:|---:|---:|
| published water baseline | 0.7772 | 0.8746 | 0.9545 | 0.8071 | 560 |
| floodsight finetuned | 0.5850 | 0.7382 | 0.9033 | 0.6241 | 560 |

Different architectures, training data and input sizes: this is not a controlled before/after fine-tuning ablation. Recording metadata and event independence remain unverified. No training or model activation was performed.

See comparison.json for frozen protocol, sources, hashes and limitations; per_video.csv and per_frame.csv for detailed results. Example image columns: raw, ground truth, baseline, FloodSight.

Detailed evidence and reproduction commands: ../../../docs/research-evidence.md
