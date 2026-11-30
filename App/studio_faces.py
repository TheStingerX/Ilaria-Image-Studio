from pathlib import Path
import sys

import numpy as np
from PIL import Image


def restore_faces(source, background, scale, device, check):
    root = Path(__file__).resolve().parent
    vendor = str(root / "vendor")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    import cv2
    import onnxruntime as ort
    assets = root / "checkpoints"
    rgb = np.array(source)
    h, w = rgb.shape[:2]
    ratio = min(1.0, 1280 / max(w, h))
    small = cv2.resize(rgb, (max(1, round(w*ratio)), max(1, round(h*ratio))))
    detector = cv2.FaceDetectorYN.create(str(assets / "yunet.onnx"), "",
                                         (small.shape[1], small.shape[0]), 0.8)
    _, faces = detector.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    if faces is None:
        return background
    check()
    providers = ["CPUExecutionProvider"]
    if device == "CUDA" and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "CUDAExecutionProvider")
    session = ort.InferenceSession(str(assets / "gfpgan_1.3.onnx"), providers=providers)
    template = np.float32([[192.98138,239.94708],[318.90277,240.1936],[256.63416,314.01935],
                           [201.26117,371.41043],[313.08905,371.15118]])
    canvas = np.array(background)
    mask = np.zeros((512,512), np.float32)
    cv2.ellipse(mask, (256,266), (200,229), 0, 0, 360, 1, -1)
    mask = cv2.GaussianBlur(mask, (0,0), 12)
    for face in faces:
        check()
        landmarks = face[4:14].reshape(5,2) / np.float32([small.shape[1]/w, small.shape[0]/h])
        matrix, _ = cv2.estimateAffinePartial2D(landmarks, template, method=cv2.LMEDS)
        if matrix is None:
            continue
        crop = cv2.warpAffine(rgb, matrix, (512,512), borderMode=cv2.BORDER_REPLICATE)
        tensor = (crop.astype(np.float32) / 127.5 - 1).transpose(2,0,1)[None]
        restored = session.run(None, {"input": tensor})[0][0].transpose(1,2,0)
        restored = ((restored.clip(-1,1)+1)*127.5).round().astype(np.uint8)
        inverse = cv2.invertAffineTransform(matrix) * scale
        corners = cv2.transform(np.float32([[[0,0],[512,0],[0,512],[512,512]]]), inverse)[0]
        left, top = np.maximum(0, np.floor(corners.min(0)).astype(int))
        right, bottom = np.minimum(background.size, np.ceil(corners.max(0)).astype(int))
        if right <= left or bottom <= top:
            continue
        inverse[:,2] -= [left,top]
        size = (int(right-left), int(bottom-top))
        patch = cv2.warpAffine(restored, inverse, size)
        alpha = cv2.warpAffine(mask, inverse, size)[:,:,None]
        area = canvas[top:bottom,left:right]
        area[:] = (patch*alpha + area*(1-alpha)).round().astype(np.uint8)
    return Image.fromarray(canvas)
