# Ilaria Image Upscaler

Windows x64 desktop image upscaler for photos, anime and cartoons. Open one image, choose a model and compare the original with the enhanced preview. Click **Save…** to export.

## Portable setup

1. Download the application folder from this repository.
2. Extract **Ilaria-Image-Upscaler-runtime-win64.zip** into the folder containing **Ilaria Image Upscaler.exe**. The resulting interpreter path is `App/runtime/pythonw.exe`.
3. Run **Ilaria Image Upscaler.exe**. Select a profile and click **Download checkpoint**. The first download needs internet access. Weights are stored locally in `App/checkpoints`. Changing denoise strength or enabling face restoration can require additional downloads.

The runtime includes Python 3.10, Qt for Python, PyTorch with CUDA 12.8, OpenCV, Pillow and ONNX Runtime. CPU processing is available. CUDA processing requires a compatible NVIDIA GPU and driver.

## Setup with system Python

Alternatively, install 64-bit Python 3.10 or 3.11 and run `App/Setup.cmd`. Then run the launcher. For CUDA, install the appropriate PyTorch build in the application virtual environment.

## Model sources

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- [FSRCNN](https://github.com/Saafke/FSRCNN_Tensorflow), [ESPCN](https://github.com/fannymonori/TF-ESPCN), [LapSRN](https://github.com/fannymonori/TF-LapSRN)
- [GFPGAN](https://github.com/TencentARC/GFPGAN), [ONNX conversion](https://github.com/facefusion/facefusion-assets), [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)

Third-party libraries and models have their respective upstream licenses.
