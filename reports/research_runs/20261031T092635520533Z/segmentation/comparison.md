# Untouched pretrained versus fine-tuned segmentation

The untouched checkpoint has no flood class, so its flood mask is empty. Zero overlap is a label-space diagnostic, not evidence of the benefit of domain adaptation. A flood-capable untouched baseline is still required for a meaningful research comparison.

| Model | IoU | F1 | Precision | Recall | Frames |
|---|---:|---:|---:|---:|---:|
| untouched_pretrained | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 560 |
| fine_tuned | 0.5850 | 0.7382 | 0.9033 | 0.6241 | 560 |