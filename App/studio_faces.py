"""Face detection (YuNet) and restoration (GFPGAN 1.4, CodeFormer) with session caching."""
from pathlib import Path
import sys
import threading

import numpy as np
from PIL import Image

FACEFUSION_BASE = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/"
FACE_MODELS = {
    "GFPGAN 1.4": (
        "gfpgan_1.4.onnx", False,
        FACEFUSION_BASE + "gfpgan_1.4.onnx",
        None,
    ),
    "CodeFormer": (
        "codeformer.onnx", True,
        FACEFUSION_BASE + "codeformer.onnx",
        "21710e7ab61c82683576c428e9c1b6fe1ed419586b7b39e394c3449c294b550f",
    ),
}
DEFAULT_FACE_MODEL = "GFPGAN 1.4"
FACE_URLS = {info[0]: info[2] for info in FACE_MODELS.values()}
FACE_HASHES = {info[0]: info[3] for info in FACE_MODELS.values() if info[3]}

_LOCK = threading.Lock()
_YUNET_CACHE = (None, None)
_FACE_CACHE = (None, None)


def weight_name(name):
    return FACE_MODELS[name][0]


def has_fidelity(name):
    return FACE_MODELS[name][1]


def clear_cache():
    global _YUNET_CACHE, _FACE_CACHE
    with _LOCK:
        _YUNET_CACHE = (None, None)
        _FACE_CACHE = (None, None)


def _get_detector(cv2, model_path, size):
    global _YUNET_CACHE
    key = (str(model_path), model_path.stat().st_mtime_ns)
    with _LOCK:
        if _YUNET_CACHE[0] != key or _YUNET_CACHE[1] is None:
            _YUNET_CACHE = (key, cv2.FaceDetectorYN.create(str(model_path), "", size, 0.8))
        detector = _YUNET_CACHE[1]
    detector.setInputSize(size)
    return detector


def _get_session(model_path, device):
    global _FACE_CACHE
    key = (str(model_path), model_path.stat().st_mtime_ns, device)
    with _LOCK:
        if _FACE_CACHE[0] == key and _FACE_CACHE[1] is not None:
            return _FACE_CACHE[1]
        _FACE_CACHE = (None, None)
    if device == "CUDA":
        try:
            import torch  # ensure bundled CUDA/cuDNN DLLs are loaded for ONNX Runtime
        except ImportError:
            pass
    import onnxruntime as ort
    providers = ["CPUExecutionProvider"]
    if device == "CUDA" and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "CUDAExecutionProvider")
    session = ort.InferenceSession(str(model_path), providers=providers)
    with _LOCK:
        _FACE_CACHE = (key, session)
    return session


def restore_faces(source, background, scale, device, check,
                  model_name=DEFAULT_FACE_MODEL, strength=1.0, fidelity=0.5):
    """Restore detected faces on `background` with optional blend `strength` and CodeFormer `fidelity`."""
    strength = float(max(0.0, min(1.0, strength)))
    if strength <= 0.0:
        return background
    fidelity = float(max(0.0, min(1.0, fidelity)))
    root = Path(__file__).resolve().parent
    vendor = str(root / "vendor")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    import cv2
    assets = root / "checkpoints"
    rgb = np.array(source)
    h, w = rgb.shape[:2]
    bw, bh = background.size
    scale_x = bw / float(max(1, w))
    scale_y = bh / float(max(1, h))
    ratio = min(1.0, 1280 / max(w, h))
    small = cv2.resize(rgb, (max(1, round(w * ratio)), max(1, round(h * ratio))))
    detector = _get_detector(cv2, assets / "yunet.onnx", (small.shape[1], small.shape[0]))
    _, faces = detector.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    if faces is None:
        return background
    check()
    filename, _, _, _ = FACE_MODELS.get(model_name, FACE_MODELS[DEFAULT_FACE_MODEL])
    session = _get_session(assets / filename, device)
    inputs_meta = session.get_inputs()
    template = np.float32([[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
                           [201.26117, 371.41043], [313.08905, 371.15118]])
    canvas = np.array(background)
    mask = np.zeros((512, 512), np.float32)
    cv2.ellipse(mask, (256, 266), (200, 229), 0, 0, 360, 1, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 12) * strength
    for face in faces:
        check()
        landmarks = face[4:14].reshape(5, 2) / np.float32([small.shape[1] / w, small.shape[0] / h])
        matrix, _ = cv2.estimateAffinePartial2D(landmarks, template, method=cv2.LMEDS)
        if matrix is None:
            continue
        crop = cv2.warpAffine(rgb, matrix, (512, 512), borderMode=cv2.BORDER_REPLICATE)
        tensor = (crop.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
        feed = {}
        for meta in inputs_meta:
            if meta.name == "weight":
                dtype = np.float64 if "double" in meta.type else np.float32
                feed[meta.name] = np.array(fidelity, dtype=dtype) if len(meta.shape) == 0 else np.array([fidelity], dtype=dtype)
            else:
                feed[meta.name] = tensor
        restored = session.run(None, feed)[0][0].transpose(1, 2, 0)
        restored = ((restored.clip(-1.0, 1.0) + 1.0) * 127.5).round().astype(np.uint8)
        inverse = cv2.invertAffineTransform(matrix).astype(np.float64)
        inverse[0] *= scale_x
        inverse[1] *= scale_y
        corners = cv2.transform(np.float32([[[0, 0], [512, 0], [0, 512], [512, 512]]]), inverse)[0]
        left, top = np.maximum(0, np.floor(corners.min(0)).astype(int))
        right, bottom = np.minimum((bw, bh), np.ceil(corners.max(0)).astype(int))
        if right <= left or bottom <= top:
            continue
        inverse[:, 2] -= [left, top]
        size = (int(right - left), int(bottom - top))
        patch = cv2.warpAffine(restored, inverse, size, flags=cv2.INTER_CUBIC)
        alpha = cv2.warpAffine(mask, inverse, size)[:, :, None]
        area = canvas[top:bottom, left:right]
        area[:] = (patch * alpha + area * (1.0 - alpha)).round().astype(np.uint8)
    return Image.fromarray(canvas)
