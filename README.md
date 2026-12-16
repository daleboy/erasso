# Erasso

Local-first removal of visible watermarks from AI-generated images. Erasso
uses OWLv2 for open-vocabulary watermark proposals, PP-OCRv5 for text
watermarks, and LaMa for local inpainting. Models run locally; images are not
uploaded to a hosted service.

## License

Erasso is released under the MIT License. Third-party credits and license
texts are listed in `THIRD_PARTY_NOTICES.md` and `LICENSES/`.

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
- Edge-aware local inpainting: mirror context around image borders prevents
  fill artifacts on watermarks close to the edge.
- CLI, Python API, and FastAPI service (with preset download sizes).

## Requirements

- Python 3.10+ and [uv](https://docs.astral.sh/uv/)
- Node.js/npm for the optional web UI
- About 16 GB RAM recommended; CUDA or CPU

## Install

```bash
uv sync --extra api
```

Model weights download into `models/` on first use, or can be copied there
ahead of time (`models/huggingface/` for the Hugging Face cache and
`models/big-lama.pt` for LaMa).

## CLI

```bash
uv run erasso images/ -o output/ --json
uv run erasso photo.png -o output/ --debug --device cpu
```

## API server

```bash
uv run uvicorn erasso.api:app --port 48291
```

Endpoints: `GET /api/health`, `POST /api/remove`, `POST /api/remove-manual`,
`GET /api/download/{job}`, `GET /api/download-sized/{job}?size=88x31`,
`POST /api/download-batch` (accepts `sizes`: `original`, `88x31`, `120x60`,
`160x60`, `180x60`; scaled variants preserve aspect ratio and fit inside the
selected box).

## Tests

```bash
uv run pytest tests/ -v
```
