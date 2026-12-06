# Ilaria Image Upscaler

Ilaria Image Upscaler is a Windows x64 desktop app for enlarging photos, anime and illustrations locally. Open an image, choose one of 18 upscaling profiles and compare the original with the enhanced result. Click **Save…** to export.

## Installation

1. Download [Ilaria Image Upscaler v2 for Windows x64](https://huggingface.co/TheStinger/Ilaria-Image-Upscaler/resolve/main/Ilaria%20Image%20Upscaler%20v2.zip?download=true) from Hugging Face and extract it to a writable folder.
2. Install 64-bit Python 3.10 or 3.11 and make sure the `python` command works. Keep the executable next to the `App` folder.
3. Double-click **Ilaria Image Upscaler.exe**. The first launch runs `App/Setup.cmd` to install dependencies. You can also run the setup script directly to see installation messages.
4. Choose a model and click **Download checkpoint**. The app downloads the weights needed for your settings and stores them in `App/checkpoints`. You can then process images offline.

CPU processing is available. Supported upscalers can also use a compatible NVIDIA GPU with a CUDA-enabled PyTorch build.

## What's new in v2

- **Reduce noise (TreeNetDenoiseHeavy)** is independent of face restoration. Process Bayer camera RAW files or try the experimental RGB conversion on rendered images.
- **Restore faces** uses GFPGAN 1.4.
- Scroll to zoom around the pointer, right-drag to pan and double-click to fit the image. Drag the divider to compare details at the same magnification.

## Model sources

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- [FSRCNN](https://github.com/Saafke/FSRCNN_Tensorflow), [ESPCN](https://github.com/fannymonori/TF-ESPCN), [LapSRN](https://github.com/fannymonori/TF-LapSRN)
- [GFPGAN](https://github.com/TencentARC/GFPGAN), [ONNX conversion](https://github.com/facefusion/facefusion-assets), [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- [TreeNetDenoiseHeavy from RawForge](https://github.com/rymuelle/RawForge)

Third-party libraries and models have their respective upstream licenses.
