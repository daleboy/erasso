# Erasso

[English](README.md) | 简体中文

在本地去除 AI 生成图片上的可见水印。Erasso 使用 OWLv2 做开放词汇水印检测，PP-OCRv5 识别文字水印，LaMa 做局部修复。模型在本机运行，图片不会上传给任何第三方服务。

## 许可证

Erasso 采用 MIT 许可证。第三方致谢与许可证原文见 `THIRD_PARTY_NOTICES.md` 和 `LICENSES/`。

## 隐私与数据保留

- 上传的图片在处理结束后立即删除。
- 生成的图片最多保留 **24 小时**，超过后自动清除（可通过环境变量 `ERASSO_RETENTION_HOURS` 调整，默认 24 小时）。
- 上传和生成的图片不会用于任何第三方用途。
- 部署到自己的电脑时，全部处理都在本机完成；唯一的外部网络请求是首次运行时从 Hugging Face 与 GitHub 下载模型权重（也可以使用下方打包好的模型文件，完全离线）。

## 推荐：部署到自己的电脑使用

建议有条件的网友把项目部署到自己的电脑上使用，苹果电脑（macOS）与 Windows 电脑均可。本机部署的优点是图片不离开自己的电脑、处理速度更快，也不受在线服务的排队与保留期限限制。

同一套代码也可以部署到服务器供多人使用；上面的隐私与 24 小时保留规则同样适用。

## 国内用户下载模型

首次运行时，程序会自动从 Hugging Face 与 GitHub 下载模型权重，国内网络可能很慢或下载失败。为方便国内网友使用，项目所需的模型已打包为 `models.zip` 放到百度云盘：

- 文件：`models.zip`
- 链接：<https://pan.baidu.com/s/1vULQdEpkPZfOiHbJv6wPzg?pwd=hp2a>
- 提取码：`hp2a`

下载并解压后，把解压出来的内容放到项目根目录的 `models/` 目录下。正确的目录结构为：

- `models/big-lama.pt`
- `models/huggingface/models--google--owlv2-base-patch16-ensemble/`
- `models/huggingface/models--PaddlePaddle--PP-OCRv5_mobile_det_safetensors/`
- `models/huggingface/models--PaddlePaddle--PP-OCRv5_mobile_rec_safetensors/`

如果解压出来直接是一个 `models` 文件夹，把它放到项目根目录即可；如果解压出的文件夹名称不同，请把其中的 `big-lama.pt` 与 `huggingface/` 移入项目的 `models/` 目录。放好之后无需再联网下载模型，可以设置 `HF_HUB_OFFLINE=1` 验证离线运行。

## 功能特性

- Gemini 星标水印检测：使用校准过的 alpha 模板生成形状蒙版后局部修复。
- OWLv2 开放词汇检测：角落签名与通用两条通道，带保守的候选数量与面积上限，超限时整体放弃自动清除。
- PP-OCRv5 文字水印通道：支持 `SAMPLE`、`PREVIEW`、`AI GENERATED`、`AI生成` 等强水印词，以及贴边的网址、账号、日期。
- 多个角落的独立水印可在一次处理中全部清除。
- 自动检测并清除部分生成器留在角落的小黑色矩形与贴边残缺片段。
- 贴边感知的局部修复：均匀背景直接取周围颜色填充；非均匀背景在靠近图片边缘时镜像补充上下文，避免蒙版角落出现残留。
- 网页界面（中英文、适配手机、左右/上下分割对比、多种导出尺寸）、命令行与 FastAPI 接口。

## 环境要求

- Python 3.10+ 与 [uv](https://docs.astral.sh/uv/)
- 运行网页界面需要 Node.js/npm
- 建议 16 GB 以上内存；支持 CUDA 或纯 CPU（macOS 上 LaMa 使用 CPU 运行）

## 安装

```bash
uv sync --extra api
cd frontend && npm install && npm run build && cd ..
```

模型权重从 `models/` 读取；如果目录为空，首次处理时会自动下载到该目录（也可以直接使用上面的百度云盘压缩包）。

## 启动

```bash
uv run uvicorn erasso.api:app --host 127.0.0.1 --port 48291
```

打开 <http://localhost:48291> 即可使用。部署到服务器时，监听地址改为 `--host 0.0.0.0`，并放在带 HTTPS 的反向代理后面。网页界面的接口请求全部使用相对路径 `/api/...`，同源部署不需要额外配置。

## Docker 一键部署

```bash
docker compose up -d --build
```

启动后打开 <http://localhost:48291>。镜像会自动构建网页界面、安装 CPU 版 PyTorch，并在 48291 端口同时提供网页与接口。

`models/` 目录通过 `./models:/app/models` 挂载进容器。首次运行前把 `models.zip` 解压后的内容放到宿主机的 `models/` 目录即可（目录结构见上一节）；如果不放，容器会在首次处理图片时自动把模型下载到同一目录。模型放好后，可以在 `docker-compose.yml` 里取消注释 `HF_HUB_OFFLINE: "1"`，跳过联网检查。

部署到公网服务器时，把容器放在带 HTTPS 的反向代理之后。镜像使用 CPU 版 PyTorch；如需 GPU 加速，使用下一节的 GPU 版编排。

## GPU 部署

如果宿主机有 NVIDIA 显卡，并已安装 NVIDIA 驱动与 NVIDIA Container Toolkit，使用 GPU 版编排文件：

```bash
docker compose -f docker-compose.gpu.yml up -d --build
```

`Dockerfile.gpu` 会从 PyPI 安装带 CUDA 支持的 PyTorch 及其 NVIDIA 运行库，镜像体积大于 CPU 版。处理流水线会在 `torch.cuda.is_available()` 为真时自动使用 CUDA，否则回退到 CPU。GPU 编排默认设置 `ERASSO_MAX_CONCURRENCY=2`，显存紧张时可以调小。

前端开发模式（Vite 使用 48292 端口，并把 `/api` 代理到 48291）：

```bash
cd frontend && npm run dev
```

## 命令行

```bash
uv run erasso images/ -o output/ --json
uv run erasso photo.png -o output/ --debug --device cpu
```

## 接口

- `GET /api/health`
- `POST /api/remove`（multipart 字段 `files`）
- `POST /api/remove-manual`（multipart 字段 `file` 与 `regions` JSON）
- `GET /api/download/{job}`
- `GET /api/download-sized/{job}?size=88x31`
- `POST /api/download-batch`（JSON 字段 `items` 与 `sizes`：`original`、`88x31`、`120x60`、`160x60`、`180x60`；缩放版本保持原图比例并完整放入所选尺寸框）

## 测试

```bash
uv run pytest tests/ -v
```
