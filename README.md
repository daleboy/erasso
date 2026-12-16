# Erasso

English | [简体中文](README.zh-CN.md)

Local-first removal of visible watermarks from AI-generated images. Erasso
uses OWLv2 for open-vocabulary watermark proposals, PP-OCRv5 for text
watermarks, and LaMa for local inpainting. Models run locally; images are not
uploaded to any third-party service.

## License

Erasso is released under the MIT License. Third-party credits and license
texts are listed in `THIRD_PARTY_NOTICES.md` and `LICENSES/`.

## Privacy and data retention

- Uploaded images are deleted immediately after processing.
- Generated results are kept for at most **24 hours** and then removed
  automatically (`ERASSO_RETENTION_HOURS` can change the window; default 24).
- Uploaded and generated images are never used for any third-party purpose.
- When you run Erasso on your own computer, everything stays on that machine.
  The only outbound requests are the one-time model downloads from Hugging
  Face and GitHub (or you can supply the models from the archive below).

## Recommended: run it on your own computer

If you can, deploy Erasso locally on a Mac or a Windows PC. Local runs keep
all images on your own machine, process faster on a capable GPU/CPU, and do
not depend on any online service or its retention limits.

The same code can also be deployed on a server for shared use; the privacy
and 24-hour retention statements above apply to such deployments.

## Model download for users in China

On first run Erasso downloads its model weights from Hugging Face and GitHub,
which can be slow or fail from mainland China. A packaged copy of all
required models is available on Baidu Pan:

- File: `models.zip`
- Link: <https://pan.baidu.com/s/1vULQdEpkPZfOiHbJv6wPzg?pwd=hp2a>
- Extraction code: `hp2a`

Download and extract it, then place the contents under the project's `models/`
directory. The expected layout is:

- `models/big-lama.pt`
- `models/huggingface/models--google--owlv2-base-patch16-ensemble/`
- `models/huggingface/models--PaddlePaddle--PP-OCRv5_mobile_det_safetensors/`
- `models/huggingface/models--PaddlePaddle--PP-OCRv5_mobile_rec_safetensors/`

If the archive extracts to a `models` folder, put that folder at the project
root. With these files in place no model download is needed; you can verify
offline loading with `HF_HUB_OFFLINE=1`.

## Features

- Gemini sparkle detection with calibrated alpha profiles and shape-masked
  inpainting.
- Open-vocabulary corner and generic watermark detection (OWLv2), with
  conservative lane budgets that fail closed.
- Text watermark fallback (PP-OCRv5) for phrases such as `SAMPLE`,
  `PREVIEW`, `AI GENERATED`, `AI生成`, and edge URLs/handles/dates.
- Multiple independent corner watermarks are removed in one pass.
- Small black rectangles and border-clipped fragments that some generators
  leave in corners are detected and removed with the same inpainter.
- Edge-aware local inpainting: uniform backgrounds are filled with the
  surrounding color, and mirror context around image borders prevents fill
  artifacts on watermarks close to the edge.
- Web UI (bilingual, mobile-friendly, split comparison, preset export sizes),
  CLI, and FastAPI service.

## Requirements

- Python 3.10+ and [uv](https://docs.astral.sh/uv/)
- Node.js/npm for the web UI
- About 16 GB RAM recommended; CUDA or CPU (on macOS LaMa runs on CPU)

## Install

```bash
uv sync --extra api
cd frontend && npm install && npm run build && cd ..
```

Model weights are read from `models/`; if missing, they download there on
first use (see the Baidu Pan archive above).

## Run

```bash
uv run uvicorn erasso.api:app --host 127.0.0.1 --port 48291
```

Open <http://localhost:48291>. For a server deployment, listen on
`--host 0.0.0.0` and put the service behind an HTTPS reverse proxy. The web UI
calls the API with relative `/api/...` paths, so same-origin deployment needs
no extra configuration.

## Docker (one command)

```bash
docker compose up -d --build
```

Open <http://localhost:48291>. The image builds the web UI, installs CPU-only
PyTorch, and serves the web UI and API on port 48291.

The `models/` folder is mounted into the container (`./models:/app/models`).
Place the extracted `models.zip` contents there before the first run (see the
Baidu Pan section above); otherwise the container downloads the weights on
first use into the same folder. Once the models are present you can uncomment
`HF_HUB_OFFLINE: "1"` in `docker-compose.yml` to skip network checks.

For a public server, put the container behind an HTTPS reverse proxy. The
image targets CPU; for GPU acceleration use the GPU compose file below.

## Docker with GPU

If the host has an NVIDIA GPU with the NVIDIA driver and the NVIDIA Container
Toolkit installed, use the GPU compose file:

```bash
docker compose -f docker-compose.gpu.yml up -d --build
```

`Dockerfile.gpu` installs the CUDA-enabled PyTorch build from PyPI together
with its NVIDIA runtime libraries, so its image is larger than the CPU
variant. The pipeline selects CUDA automatically when
`torch.cuda.is_available()` is true and falls back to CPU otherwise. The GPU
compose file sets `ERASSO_MAX_CONCURRENCY=2`; lower it if GPU memory is tight.

Frontend development mode (Vite on port 48292, proxies `/api` to 48291):

```bash
cd frontend && npm run dev
```

## CLI

```bash
uv run erasso images/ -o output/ --json
uv run erasso photo.png -o output/ --debug --device cpu
```

## API

- `GET /api/health`
- `POST /api/remove` (multipart `files`)
- `POST /api/remove-manual` (multipart `file` + `regions` JSON)
- `GET /api/download/{job}`
- `GET /api/download-sized/{job}?size=88x31`
- `POST /api/download-batch` (JSON `items` and `sizes`: `original`, `88x31`,
  `120x60`, `160x60`, `180x60`; scaled variants preserve aspect ratio and fit
  inside the selected box)

## Tests

```bash
uv run pytest tests/ -v
```
