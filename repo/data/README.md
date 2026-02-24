# Data folder

- For **vision**, place an ImageFolder‑style dataset under `vision/imagenette/` (or update `configs/vision_baseline.yaml:data.data_root`).
  - Fallback: if the folder does not exist, CIFAR10 will be downloaded automatically into `.data/` at runtime.
- For **tabular**, the code fetches `adult` from OpenML (if available) or generates a synthetic dataset.
