# Ilaria Image Studio

**Ilaria Image Studio** *(formerly Ilaria Image Upscaler)* is a local Windows x64 desktop studio for upscaling, restoring, de-noising, colorizing, and cutting out photos, anime, illustrations, manga, and animated images. Open one or more images (or an entire folder), paste from the clipboard (`Ctrl+V`), inspect split or side-by-side comparisons (or work on an interactive cropped ROI), and export with full control.

## Download & Installation (Windows x64 — Portable Runtime)

1. Download [Ilaria Image Studio v1 for Windows x64](https://huggingface.co/TheStinger/Ilaria-Image-Studio/resolve/main/Ilaria%20Image%20Studio%20v1.zip?download=true) from Hugging Face and extract the entire ZIP to a writable folder.
2. Keep **Ilaria Image Studio.exe** next to the `App` folder and double-click it to launch — **no separate Python installation is required**.
   - The portable archive bundles **Python 3.10**, **PyTorch 2.11.0 (CUDA 12.8)**, **ONNX Runtime GPU**, **PySide6**, **OpenCV contrib**, **rawpy**, **ExifRead**, **Spandrel**, and **safetensors**.
   - NVIDIA GPUs accelerate automatically via CUDA; systems without a supported NVIDIA GPU fall back to CPU (and OpenCL for OpenCV super-resolution models).
3. **No model checkpoints are bundled in the ZIP.** Pick a profile (and any optional stage such as **Colorize B&W**, **Restore faces**, **Remove background**, **De-JPEG**, or **Reduce noise**) and click **Download checkpoint**, or open **Checkpoints…** / **Compare models** to download weights on demand into `App/checkpoints`. Once downloaded, everything runs offline.

> **Running from source (GitHub clone):** install 64-bit Python 3.10+ and run `App/Setup.cmd` (or double-click **Ilaria Image Studio.exe**).

## Key Features

- **26 built-in upscaling profiles + custom models**:
  - **Photos**: `Photos` (`realesr-general-x4v3` with adjustable denoise), `RealESRGAN_x4plus`, `RealESRNet_x4plus`, `RealESRGAN_x2plus`.
  - **Anime / Cartoons / Illustrations**: `Anime / Cartoons` (`realesr-animevideov3`), `RealESRGAN_x4plus_anime_6B`, `IllustrationJaNai 2×` (ONNX), and 7 **IllustrationJaNai V3** models (`FDAT-M 2×`, `SPAN-S 2×`, `DAT2 4×`, `HAT-L 4×` in `Detail` and `Denoise` variants via Spandrel with SHA-256 verification).
  - **Lightweight / Fast (OpenCV)**: `FSRCNN`, `FSRCNN-small`, `ESPCN` (`2×/3×/4×`), and `LapSRN` (`2×/4×/8×`) with optional OpenCL GPU acceleration.
  - **Color-coded purpose badges**: right-aligned tags in the **Model profile** dropdown, header bar, and **Compare models** dialog showing at a glance whether each profile is aimed at photos, anime/cartoons/art, fast general use, or custom models.
  - **Custom models**: import any compatible Spandrel (`.pth`, `.pt`, `.safetensors`, `.ckpt`) or ONNX (`.onnx`) upscaler into `App/checkpoints/custom` via **Checkpoints…**.
- **B&W colorization + interactive Color Hints & smooth Eraser**:
  - 5 on-demand ONNX models: **DDColor (Photos)**, **DDColor Artistic (Vibrant / Illustrations)**, **DeOldify Artistic (Vintage photos)**, **DeOldify Stable (Balanced / Landscapes)**, and **Manga Colorization v2 (Manga / Lineart)**, plus adjustable **Color** intensity (`0–100%`).
  - Paint local **Color hints** (palette swatches, custom color picker, eyedropper, and neutral tint removal) with native 5-channel hints on Manga Colorization v2 and edge-stopping isotropic diffusion + guided filtering across all colorizers.
  - Smooth feathered **Eraser** (`E` / `B` shortcuts, right-click erase, 50-step undo stack, automatic counter updates).
- **Interactive cropped ROI**:
  - Draw a Region of Interest to preview fast before processing full images. Drag inside to move, resize via 8 handles or borders (`Shift` square/aspect-lock, `Alt` symmetric from center, arrow keys nudge `1`/`10 px`, right-click presets and exact coordinates dialog).
  - Enhanced ROIs stay cropped cleanly in place at real scale (with **Zoom ROI** toggle, full image revealed while dragging, ROI-aware color hints, and tightly cropped split export).
- **A/B Comparison & Compare models**:
  - Live **Split** and **Side-by-side** views with drag-to-compare, scroll zoom, right-drag pan, double-click fit, and labeled **Export split…** image output.
  - **Compare models** supports both **Upscalers** and **Colorizers**, reuses cached results, and lets you **download missing models directly inside the dialog**.
- **Restoration, cleanup & background removal**:
  - **Restore faces**: `GFPGAN 1.3`, `GFPGAN 1.4`, and `CodeFormer` with **Strength** and **Fidelity** sliders.
  - **De-JPEG**: 1× `SCUNet Real GAN` compression artifact cleanup before upscaling.
  - **Reduce noise (TreeNet)**: `TreeNetDenoiseHeavy` pre-denoising (supports RAW camera files via `rawpy`).
  - **Remove background**: `RMBG-1.4 FP16`, `ISNet General`, and `ISNet Anime`.
  - **Transparent edge reconstruction**: float32 analytical MLAA + calibrated Taubin SDF anti-aliased alpha upscaling, hierarchical pull-push edge bleeding, and dual-background AI alpha mode.
- **Batch queue, animated formats & Adjust & export**:
  - Multi-image queue with drag & drop, recursive subfolder loading, optional folder-tree export, custom filename templates, per-file error recovery, smart resume (**Enhance remaining**), and atomic **Save all**.
  - Frame-by-frame **animated GIF / WebP / APNG** processing.
  - **Adjust & export**: target output sizing, two-pass `8×` scaling, post-processing (sharpen, grain, contrast, saturation), EXIF orientation normalization and ICC profile preservation, clipboard copy/paste (`Ctrl+C`/`Ctrl+V`), export as **PNG, JPEG, WebP, TIFF, BMP, TGA, PPM** (and **AVIF** when supported).
  - **Hardware & UX**: persistent `settings.json`, **Checkpoint manager** (`Checkpoints…`), tile sizes up to `1024 px`, optional `auto_tile` + CUDA OOM step-down, model/session caching, live reference VRAM estimates (RTX 4070 12 GiB baseline), resolution/zoom/ETA telemetry, and `F11` fullscreen mode.

## Model Sources

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- [IllustrationJaNai V3 / MangaJaNai](https://github.com/the-database/MangaJaNai), [IllustrationJaNai 2× ONNX](https://github.com/komi-kun/komi-kun-upscale-models)
- [Spandrel](https://github.com/chaiNNer-org/spandrel)
- [FSRCNN](https://github.com/Saafke/FSRCNN_Tensorflow), [ESPCN](https://github.com/fannymonori/TF-ESPCN), [LapSRN](https://github.com/fannymonori/TF-LapSRN)
- [GFPGAN](https://github.com/TencentARC/GFPGAN), [CodeFormer](https://github.com/sczhou/CodeFormer), [DDColor](https://github.com/piddnad/DDColor), [DeOldify](https://github.com/jantic/DeOldify), [ONNX conversions (FaceFusion)](https://github.com/facefusion/facefusion-assets), [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- [manga-colorization-v2](https://github.com/qweasdd/manga-colorization-v2), [ONNX FP16 export](https://huggingface.co/Faridzar/manga-colorization-v2-onnx)
- [SCUNet (KAIR)](https://github.com/cszn/KAIR)
- [RMBG-1.4 (BRIA AI)](https://huggingface.co/briaai/RMBG-1.4), [ISNet / rembg](https://github.com/danielgatis/rembg)
- [TreeNetDenoiseHeavy (RawForge)](https://github.com/rymuelle/RawForge)

Third-party libraries and models remain subject to their respective upstream licenses.
