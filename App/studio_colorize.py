"""Colorize black-and-white photos, illustrations, and manga while preserving upscaled detail."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image

FACEFUSION_BASE = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/"
MANGA_URL = "https://huggingface.co/Faridzar/manga-colorization-v2-onnx/resolve/main/manga-colorize-fp16.onnx"

COLORIZERS = {
    "DDColor (Photos)": (
        "ddcolor.onnx", "ddcolor", 512,
        FACEFUSION_BASE + "ddcolor.onnx",
        "dd6156f056d0690891ef35f9ee87176d4d976ab19bbd36e57d18e841e064d797",
    ),
    "DDColor Artistic (Vibrant / Illustrations)": (
        "ddcolor_artistic.onnx", "ddcolor", 512,
        FACEFUSION_BASE + "ddcolor_artistic.onnx",
        "adad4b897990d627e139e858e8a6552c1f99e39e49e811d21e8f591803c877f1",
    ),
    "DeOldify Artistic (Vintage photos)": (
        "deoldify_artistic.onnx", "deoldify", 512,
        FACEFUSION_BASE + "deoldify_artistic.onnx",
        "9ac296cf05fecbdb604f50211f632b722402bc1f9a96ee5a8987b01c0c3c688f",
    ),
    "Manga Colorization v2 (Manga / Lineart)": (
        "manga-colorize-fp16.onnx", "manga", 576,
        MANGA_URL,
        "39660d0047ea6f1a0ddee6aa89054997f95ea566f4d56ff762f66dbcf1a1a7ef",
    ),
}
DEFAULT_COLORIZER = "DDColor (Photos)"
COLORIZER_URLS = {info[0]: info[3] for info in COLORIZERS.values()}
COLORIZER_HASHES = {info[0]: info[4] for info in COLORIZERS.values()}


def _cv2():
    vendor = str(Path(__file__).resolve().parent / "vendor")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    import cv2
    return cv2


def weight_name(name):
    return COLORIZERS[name][0]


def load_colorizer(name, device="CPU", threads=0):
    if device == "CUDA":
        try:
            import torch  # register PyTorch's bundled CUDA/cuDNN DLLs for ONNX Runtime on Windows
        except ImportError:
            pass
    import onnxruntime as ort
    filename, kind, target_size, _, _ = COLORIZERS[name]
    path = Path(__file__).resolve().parent / "checkpoints" / filename
    providers = ["CPUExecutionProvider"]
    if device == "CUDA" and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "CUDAExecutionProvider")
    opts = ort.SessionOptions()
    if threads > 0:
        opts.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
    return session, kind, target_size


def _resize_interp(cv2, src_w, src_h, dst_w, dst_h):
    return cv2.INTER_AREA if dst_w < src_w or dst_h < src_h else cv2.INTER_CUBIC


def _fixed_hw(session, fallback):
    shape = session.get_inputs()[0].shape
    if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
        return shape[3], shape[2]
    return fallback, fallback


def _manga_size(w, h, short_target=576, max_long=1024):
    ratio = short_target / float(max(1, min(w, h)))
    if max(w, h) * ratio > max_long:
        ratio = max_long / float(max(1, max(w, h)))
    mw = max(64, int(round(w * ratio / 32.0)) * 32)
    mh = max(64, int(round(h * ratio / 32.0)) * 32)
    return mw, mh


def _merge_lab_strips(rgb, pred_ab, strength, check):
    """Combine high-res CIE Lab L with low-res float32 (a, b) in strips to bound RAM."""
    cv2 = _cv2()
    h, w = rgb.shape[:2]
    out = np.empty_like(rgb)
    ph, pw = pred_ab.shape[:2]
    strip = max(128, 4_000_000 // max(1, w))
    if w * h <= 16_000_000:
        ab_full = cv2.resize(pred_ab, (w, h), interpolation=cv2.INTER_CUBIC)
        for y in range(0, h, strip):
            check()
            y1 = min(h, y + strip)
            src_s = rgb[y:y1].astype(np.float32) * (1.0 / 255.0)
            lab = cv2.cvtColor(src_s, cv2.COLOR_RGB2LAB)
            lab[:, :, 1:] = ab_full[y:y1] if strength >= 1.0 else (
                lab[:, :, 1:] * (1.0 - strength) + ab_full[y:y1] * strength
            )
            rec = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0.0, 1.0)
            out[y:y1] = (rec * 255.0).round().astype(np.uint8)
        return out
    map_x = (np.arange(w, dtype=np.float32) + 0.5) * (pw / float(w)) - 0.5
    grid_x = np.broadcast_to(map_x[None, :], (strip, w))
    for y in range(0, h, strip):
        check()
        y1 = min(h, y + strip)
        sh = y1 - y
        map_y = (np.arange(y, y1, dtype=np.float32) + 0.5) * (ph / float(h)) - 0.5
        grid_y = np.broadcast_to(map_y[:, None], (sh, w))
        ab_s = cv2.remap(pred_ab, grid_x[:sh], grid_y, interpolation=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)
        src_s = rgb[y:y1].astype(np.float32) * (1.0 / 255.0)
        lab = cv2.cvtColor(src_s, cv2.COLOR_RGB2LAB)
        lab[:, :, 1:] = ab_s if strength >= 1.0 else (
            lab[:, :, 1:] * (1.0 - strength) + ab_s * strength
        )
        rec = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0.0, 1.0)
        out[y:y1] = (rec * 255.0).round().astype(np.uint8)
    return out


def _merge_manga_strips(rgb, pred_rgb, base_gray_small, strength, check):
    """Apply manga-colorization colors while keeping crisp high-res lineart and tone detail."""
    cv2 = _cv2()
    h, w = rgb.shape[:2]
    ph, pw = pred_rgb.shape[:2]
    pred_lab_small = cv2.cvtColor(np.clip(pred_rgb, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB)
    base_rgb_small = np.repeat(base_gray_small[:, :, None], 3, axis=2)
    base_l_small = cv2.cvtColor(base_rgb_small, cv2.COLOR_RGB2LAB)[:, :, 0]
    out = np.empty_like(rgb)
    strip = max(128, 4_000_000 // max(1, w))
    map_x = (np.arange(w, dtype=np.float32) + 0.5) * (pw / float(w)) - 0.5
    grid_x = np.broadcast_to(map_x[None, :], (strip, w))
    for y in range(0, h, strip):
        check()
        y1 = min(h, y + strip)
        sh = y1 - y
        map_y = (np.arange(y, y1, dtype=np.float32) + 0.5) * (ph / float(h)) - 0.5
        grid_y = np.broadcast_to(map_y[:, None], (sh, w))
        plab = cv2.remap(pred_lab_small, grid_x[:sh], grid_y, interpolation=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)
        bl = cv2.remap(base_l_small, grid_x[:sh], grid_y, interpolation=cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REPLICATE)
        src_s = rgb[y:y1].astype(np.float32) * (1.0 / 255.0)
        orig_l = cv2.cvtColor(src_s, cv2.COLOR_RGB2LAB)[:, :, 0]
        # Preserve predicted regional lightness (so white paper can take vivid paint) while
        # adding back upscaled high-frequency edges and locking dark ink strokes crisp black.
        merged_l = np.clip(plab[:, :, 0] + (orig_l - bl), 0.0, 100.0)
        ink = np.clip((20.0 - orig_l) / 15.0, 0.0, 1.0)
        merged_l = merged_l * (1.0 - ink) + np.minimum(merged_l, orig_l) * ink
        plab[:, :, 0] = merged_l
        rec = np.clip(cv2.cvtColor(plab, cv2.COLOR_LAB2RGB), 0.0, 1.0)
        if strength < 1.0:
            rec = src_s * (1.0 - strength) + rec * strength
        out[y:y1] = (rec * 255.0).round().astype(np.uint8)
    return out


def _composite_small_on_white(small_rgb, alpha, mw, mh):
    a_small = np.asarray(alpha.resize((mw, mh), Image.Resampling.BILINEAR), dtype=np.float32)[:, :, None] / 255.0
    return (small_rgb.astype(np.float32) * a_small + 255.0 * (1.0 - a_small)).round().astype(np.uint8)


def colorize_image(image, bundle, strength=1.0, alpha=None, check=lambda: None):
    """Colorize a PIL RGB image using a preloaded (session, kind, target_size) bundle."""
    strength = float(max(0.0, min(1.0, strength)))
    if strength <= 0.0:
        return image
    cv2 = _cv2()
    session, kind, target_size = bundle
    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    check()
    input_name = session.get_inputs()[0].name

    if kind == "ddcolor":
        mw, mh = _fixed_hw(session, target_size)
        small = cv2.resize(rgb, (mw, mh), interpolation=_resize_interp(cv2, w, h, mw, mh))
        if alpha is not None:
            small = _composite_small_on_white(small, alpha, mw, mh)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32) * (1.0 / 255.0)
        l_ch = cv2.cvtColor(gray_rgb, cv2.COLOR_RGB2LAB)[:, :, :1]
        zeros = np.zeros_like(l_ch)
        neutral = cv2.cvtColor(np.concatenate((l_ch, zeros, zeros), axis=-1), cv2.COLOR_LAB2RGB)
        tensor = np.ascontiguousarray(neutral.transpose(2, 0, 1)[None], dtype=np.float32)
        pred_ab = session.run(None, {input_name: tensor})[0][0].transpose(1, 2, 0).astype(np.float32)
        check()
        return Image.fromarray(_merge_lab_strips(rgb, pred_ab, strength, check))

    if kind == "deoldify":
        mw, mh = _fixed_hw(session, target_size)
        small = cv2.resize(rgb, (mw, mh), interpolation=_resize_interp(cv2, w, h, mw, mh))
        if alpha is not None:
            small = _composite_small_on_white(small, alpha, mw, mh)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        tensor = np.ascontiguousarray(gray_rgb.transpose(2, 0, 1)[None], dtype=np.float32)
        pred_rgb = session.run(None, {input_name: tensor})[0][0].transpose(1, 2, 0)
        pred_rgb = np.clip(pred_rgb, 0.0, 255.0).astype(np.float32) * (1.0 / 255.0)
        pred_ab = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2LAB)[:, :, 1:]
        check()
        return Image.fromarray(_merge_lab_strips(rgb, pred_ab, strength, check))

    if kind == "manga":
        mw, mh = _manga_size(w, h, short_target=target_size)
        raw_small = cv2.resize(rgb, (mw, mh), interpolation=_resize_interp(cv2, w, h, mw, mh))
        small = _composite_small_on_white(raw_small, alpha, mw, mh) if alpha is not None else raw_small
        gray_m = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) * (1.0 / 255.0)
        tensor = np.zeros((1, 5, mh, mw), dtype=np.float32)
        tensor[0, 0] = gray_m
        pred_rgb = session.run(None, {input_name: tensor})[0][0].transpose(1, 2, 0).astype(np.float32)
        base_gray = (gray_m if alpha is None
                     else cv2.cvtColor(raw_small, cv2.COLOR_RGB2GRAY).astype(np.float32) * (1.0 / 255.0))
        check()
        return Image.fromarray(_merge_manga_strips(rgb, pred_rgb, base_gray, strength, check))

    raise ValueError(f"Unsupported colorizer type: {kind}")
