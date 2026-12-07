# Ilaria Image Upscaler

Ilaria Image Upscaler is a Windows x64 desktop app for enlarging and colorizing photos, anime, illustrations and manga locally. Open one or more images (or drop a folder), choose one of 26 upscaling profiles and compare the original with the enhanced result. Click **Save** or **Save all** to export.

## Installation

1. Download [Ilaria Image Upscaler v3 for Windows x64](https://huggingface.co/TheStinger/Ilaria-Image-Upscaler/resolve/main/Ilaria%20Image%20Upscaler%20v3.zip?download=true) from Hugging Face and extract it to a writable folder.
2. Install 64-bit Python 3.10 or newer (3.10 / 3.11 recommended) and make sure the `python` command works. Keep the executable next to the `App` folder.
3. Double-click **Ilaria Image Upscaler.exe**. The first launch runs `App/Setup.cmd` to install dependencies. You can also run the setup script directly to see installation messages.
4. Choose a model and click **Download checkpoint**. The app downloads the weights needed for your settings (with SHA-256 verification where available) and stores them in `App/checkpoints`. You can then process images offline.

CPU processing is available. Supported upscalers, face restoration, RAW denoising and colorizers can also use a compatible NVIDIA GPU with a CUDA-enabled PyTorch build (and OpenCL GPU acceleration for OpenCV super-resolution models).

## What's new in v3

- **Batch upscaling**: load multiple images (**Open images**), entire folders (**Add folder**) or drag and drop files and folders with automatic deduplication. An adaptive queue panel appears automatically with live status markers, real-time preview switching, per-file error recovery, smart resume (**Enhance remaining**), and non-overwriting atomic **Save all** export.
- **B&W colorization (`Colorize B&W`)**: colorize photos, illustrations and black-and-white manga while preserving upscaled sharpness, with an adjustable intensity slider (`0–100%`) and 4 on-demand ONNX models: **DDColor (Photos)**, **DDColor Artistic (Vibrant / Illustrations)**, **DeOldify Artistic (Vintage photos)** and **Manga Colorization v2 (Manga / Lineart)**.
- **Improved transparent edges & alpha upscaling**: rebuilt **Anti-aliased edges** in `float32` (analytical MLAA staircase smoothing + calibrated Taubin signed-distance anti-aliasing + continuous silhouette confidence to preserve thin strands and soft shadows), hierarchical alpha-weighted edge color bleeding, and dual-background (black/white) inference for **Use selected AI model**.
- **26 upscaling profiles**: added **IllustrationJaNai 2×** (ONNX) and 7 **IllustrationJaNai V3** models (`FDAT-M 2×`, `SPAN-S 2×`, `DAT2 4×`, `HAT-L 4×` in `Detail` and `Denoise` variants via `spandrel`).
- **Model settings & export presets**: per-profile settings dialog (tile size, tile context, blend, resize filter, alpha mode, mirrored averaging, FP16 on CUDA, ONNX CPU threads, keep source chroma), expanded export formats (**PNG, JPEG, WebP, TIFF, BMP, TGA, PPM**, plus **AVIF** when supported by Pillow) with encoding presets, live reference VRAM estimates, OpenCL GPU support for OpenCV models, refreshed dark theme, and `F11` fullscreen mode.

## Model sources

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- [IllustrationJaNai V3 / MangaJaNai](https://github.com/the-database/MangaJaNai), [IllustrationJaNai 2× ONNX](https://github.com/komi-kun/komi-kun-upscale-models)
- [FSRCNN](https://github.com/Saafke/FSRCNN_Tensorflow), [ESPCN](https://github.com/fannymonori/TF-ESPCN), [LapSRN](https://github.com/fannymonori/TF-LapSRN)
- [GFPGAN](https://github.com/TencentARC/GFPGAN), [DDColor](https://github.com/piddnad/DDColor), [DeOldify](https://github.com/jantic/DeOldify), [ONNX conversions (FaceFusion)](https://github.com/facefusion/facefusion-assets), [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- [manga-colorization-v2](https://github.com/qweasdd/manga-colorization-v2), [ONNX FP16 export](https://huggingface.co/Faridzar/manga-colorization-v2-onnx)
- [TreeNetDenoiseHeavy from RawForge](https://github.com/rymuelle/RawForge)

Third-party libraries and models have their respective upstream licenses.
