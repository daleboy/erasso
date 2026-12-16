# Third-party notices

Erasso is distributed under the MIT License (see `LICENSE`). It adapts or uses
the following third-party works. Full license texts are in `LICENSES/`.

## GargantuaX/gemini-watermark-remover

- Source: https://github.com/GargantuaX/gemini-watermark-remover
- License: MIT — `LICENSES/MIT-GargantuaX.txt`
- Copyright (c) 2025 Jad; Copyright (c) 2024 AllenK (Kwyshell)
- Used for: the Gemini sparkle layout catalog, the calibrated alpha profiles
  (`erasso/assets/gemini/bg_48.png`, `bg_96.png`, `bg_96_20260520.png`), the
  alpha-map calculation (`max(R, G, B) / 255`), and the coarse-to-fine
  spatial/edge template matching approach in `erasso/gemini.py`.

## allenk/GeminiWatermarkTool

- Source: https://github.com/allenk/GeminiWatermarkTool
- License: MIT — `LICENSES/MIT-AllenK.txt`
- Copyright (c) 2024 AllenK (Kwyshell)
- Original reverse alpha blending method and calibrated watermark masks.

## Models (Apache License 2.0 — `LICENSES/Apache-2.0.txt`)

These model weights are downloaded at runtime into `models/` and are not
included in this repository.

- `google/owlv2-base-patch16-ensemble` — open-vocabulary object detection
  (Hugging Face; Apache 2.0).
- `PaddlePaddle/PP-OCRv5_mobile_det_safetensors` and
  `PaddlePaddle/PP-OCRv5_mobile_rec_safetensors` — text detection and
  recognition (PaddleOCR; Apache 2.0).
- `big-lama.pt` (LaMa) — inpainting checkpoint distributed by
  `enesmsahin/simple-lama-inpainting` from the original `advimman/lama`
  project (Apache 2.0).
