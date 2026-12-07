from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
import os
import shutil
import sys
import threading
from studio_bgremove import BG_HASHES, BG_MODELS, BG_URLS, DEFAULT_BG_MODEL, weight_name as bg_weight
from studio_colorize import COLORIZER_HASHES, COLORIZERS, COLORIZER_URLS, DEFAULT_COLORIZER, weight_name as colorizer_weight
from studio_dejpeg import DEJPEG_URL, DEJPEG_WEIGHT
from studio_faces import DEFAULT_FACE_MODEL, FACE_HASHES, FACE_MODELS, FACE_URLS, weight_name as face_weight
from studio_options import (DEFAULT_NAMING, ENCODING, FORMATS, TILE_SIZES,
                            ExportOptions, ModelOptions, PostOptions, TargetSize,
                            format_export_stem)
from studio_raw import RAW_EXT, WEIGHT, URL

ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "checkpoints"
CUSTOM_DIR = CKPT_DIR / "custom"
CUSTOM_EXT = (".pth", ".pt", ".safetensors", ".ckpt", ".onnx")
CUSTOM_MODELS = {}
_CUSTOM_META = {}  # title -> (scale, supports_half)
_CACHE_LOCK = threading.Lock()
_MODEL_CACHE = (None, None)
_COLORIZER_CACHE = (None, None)

MODELS = {
    "Photos": ("realesr-general-x4v3", 32, "v0.2.5.0"),
    "Anime / Cartoons": ("realesr-animevideov3", 16, "v0.2.5.0"),
}
ILLUSTRATION = "IllustrationJaNai 2×"
ILLUSTRATION_FILE = "2x_IllustrationJaNai_V1_ESRGAN_120k.onnx"
MODELS[ILLUSTRATION] = (Path(ILLUSTRATION_FILE).stem, 0, "")

JANAI_V3 = {
    "IllustrationJaNai V3 Detail · FDAT-M 2×": (
        "2x_IllustrationJaNai_V3detail_FDAT_M_unshuffle_40k_fp16.safetensors", 2, "detail",
        "8ff2ba0b970e6939f3711077f5260fcded16b8388a939a27f153c687ff5da3e0",
    ),
    "IllustrationJaNai V3 Detail · SPAN-S 2×": (
        "2x_IllustrationJaNai_V3detail_SPAN_S_40k_fp16.safetensors", 2, "detail",
        "6b10bd97260ebcf639db9a961121a22c97c4f8807d43ec8a1157f3ef24b18f46",
    ),
    "IllustrationJaNai V3 Detail · DAT2 4×": (
        "4x_IllustrationJaNai_V3detail_DAT2_28k_bf16.safetensors", 4, "detail",
        "eb9faf6a37de81406765e0c99e76ad7dafe67e4877f32e186085ac277a0e6181",
    ),
    "IllustrationJaNai V3 Detail · HAT-L 4×": (
        "4x_IllustrationJaNai_V3detail_HAT_L_28k_bf16.safetensors", 4, "detail",
        "38c00c9ff871ae292617ae1127edc150f81c4e0f8f98685e48ff9c9cd87fba3b",
    ),
    "IllustrationJaNai V3 Denoise · FDAT-M 2×": (
        "2x_IllustrationJaNai_V3denoise_FDAT_M_unshuffle_30k_fp16.safetensors", 2, "denoise",
        "960c9555f62fb19113e8d808bde5a54b64181b1db417bca1bbda26516e48f108",
    ),
    "IllustrationJaNai V3 Denoise · SPAN-S 2×": (
        "2x_IllustrationJaNai_V3denoise_SPAN_S_30k_fp16.safetensors", 2, "denoise",
        "d709bfb8f7cefcd0bc0d2dce485208dcda165b2559eacec66296b53d486f0951",
    ),
    "IllustrationJaNai V3 Denoise · DAT2 4×": (
        "4x_IllustrationJaNai_V3denoise_DAT2_27k_bf16.safetensors", 4, "denoise",
        "430d5e58053be88d250b6ee2c1016a19f919baafb9b6bda0f45c14b54453fb12",
    ),
}
for title, (filename, _, _, _) in JANAI_V3.items():
    MODELS[title] = (Path(filename).stem, 0, "")

RRDB_MODELS = {
    "RealESRGAN_x4plus": (23, 4, "v0.1.0"),
    "RealESRNet_x4plus": (23, 4, "v0.1.1"),
    "RealESRGAN_x4plus_anime_6B": (6, 4, "v0.2.2.4"),
    "RealESRGAN_x2plus": (23, 2, "v0.2.1"),
}
for name, (blocks, _, release) in RRDB_MODELS.items():
    MODELS[name] = (name, blocks, release)

CV_MODELS = {}
for family, scales, repo in (
    ("FSRCNN", (2, 3, 4), "Saafke/FSRCNN_Tensorflow/master/models"),
    ("FSRCNN-small", (2, 3, 4), "Saafke/FSRCNN_Tensorflow/master/models"),
    ("ESPCN", (2, 3, 4), "fannymonori/TF-ESPCN/master/export"),
    ("LapSRN", (2, 4, 8), "fannymonori/TF-LapSRN/master/export"),
):
    for factor in scales:
        filename = f"{family}_x{factor}.pb"
        title = f"{family} {factor}×"
        CV_MODELS[title] = (family.split("-")[0].lower(), factor, filename, repo)
        MODELS[title] = (filename[:-3], 0, "")

MODEL_PURPOSES = {
    "Photos": ("Photos · fast, denoise", "photo"),
    "Anime / Cartoons": ("Anime / Cartoons · fast", "anime"),
    ILLUSTRATION: ("Anime / Illustrations · balanced", "anime"),
    "IllustrationJaNai V3 Detail · FDAT-M 2×": ("Anime / Art · detail, fast", "anime"),
    "IllustrationJaNai V3 Detail · SPAN-S 2×": ("Anime / Art · detail, crisp", "anime"),
    "IllustrationJaNai V3 Detail · DAT2 4×": ("Anime / Art · detail, high quality", "anime"),
    "IllustrationJaNai V3 Detail · HAT-L 4×": ("Anime / Art · max detail, heavy", "anime"),
    "IllustrationJaNai V3 Denoise · FDAT-M 2×": ("Anime / Art · denoise, fast", "anime"),
    "IllustrationJaNai V3 Denoise · SPAN-S 2×": ("Anime / Art · denoise, clean", "anime"),
    "IllustrationJaNai V3 Denoise · DAT2 4×": ("Anime / Art · denoise, high quality", "anime"),
    "RealESRGAN_x4plus": ("Photos · detailed, sharp", "photo"),
    "RealESRNet_x4plus": ("Photos · smooth, natural", "photo"),
    "RealESRGAN_x4plus_anime_6B": ("Anime / Cartoons · clean lines", "anime"),
    "RealESRGAN_x2plus": ("Photos · gentle 2×", "photo"),
}
_CV_FAMILY_PURPOSES = (
    ("FSRCNN-small ", ("General / Photos · ultra-fast", "fast")),
    ("FSRCNN ", ("General / Photos · very fast", "fast")),
    ("ESPCN ", ("General / Photos · very fast", "fast")),
    ("LapSRN ", ("General / Photos · lightweight", "fast")),
)


def model_purpose(profile):
    """Return ``(label, kind)`` describing what an upscaler profile is best for, or None."""
    hit = MODEL_PURPOSES.get(profile)
    if hit is not None:
        return hit
    for prefix, info in _CV_FAMILY_PURPOSES:
        if profile.startswith(prefix):
            return info
    custom_path = CUSTOM_MODELS.get(profile)
    if custom_path is not None:
        return ("Custom · ONNX", "custom") if custom_path.suffix.lower() == ".onnx" else ("Custom · Spandrel", "custom")
    return None


def cv_runtime():
    vendor = str(ROOT / "vendor")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    import cv2
    return cv2


def opencl_gpu():
    cv2 = cv_runtime()
    try:
        cv2.ocl.setUseOpenCL(True)
        if (cv2.ocl.useOpenCL() and cv2.ocl.Device_getDefault().type() & cv2.ocl.DEVICE_TYPE_GPU
                and cv2.dnn.DNN_TARGET_OPENCL in cv2.dnn.getAvailableTargets(cv2.dnn.DNN_BACKEND_OPENCV)):
            return cv2.ocl.Device_getDefault().name()
    except cv2.error:
        pass
    return None


def cv_network(profile, path, device="cpu"):
    cv2 = cv_runtime()
    network = cv2.dnn_superres.DnnSuperResImpl_create()
    network.readModel(str(path))
    family, factor, _, _ = CV_MODELS[profile]
    network.setModel(family, factor)
    network.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    if device == "opencl" and not opencl_gpu():
        raise ValueError("OpenCV could not activate a GPU with OpenCL. Select CPU or Auto.")
    network.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL if device == "opencl" else cv2.dnn.DNN_TARGET_CPU)
    return network


def refresh_custom_models():
    """Scan App/checkpoints/custom for user-supplied .pth/.safetensors/.onnx upscalers."""
    for old in list(CUSTOM_MODELS):
        MODELS.pop(old, None)
    CUSTOM_MODELS.clear()
    if not CUSTOM_DIR.is_dir():
        return []
    found = []
    for path in sorted(CUSTOM_DIR.iterdir(), key=lambda p: p.name.lower()):
        if path.is_file() and path.suffix.lower() in CUSTOM_EXT and path.stat().st_size > 0:
            title = f"Custom · {path.stem}"
            suffix = 2
            while title in MODELS:
                title = f"Custom · {path.stem} ({suffix})"
                suffix += 1
            CUSTOM_MODELS[title] = path
            MODELS[title] = (path.stem, 0, "")
            found.append(title)
    return found


def import_custom_model(source_path):
    """Copy and validate a custom Spandrel (.pth/.safetensors) or ONNX model into checkpoints/custom."""
    src = Path(source_path).resolve()
    if not src.is_file() or src.suffix.lower() not in CUSTOM_EXT:
        raise ValueError(f"Unsupported model file: {src.name} (expected {', '.join(CUSTOM_EXT)}).")
    CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
    dest = CUSTOM_DIR / src.name
    num = 2
    while dest.exists() and dest.resolve() != src:
        dest = CUSTOM_DIR / f"{src.stem}_{num}{src.suffix}"
        num += 1
    copied = dest.resolve() != src
    if copied:
        shutil.copy2(src, dest)
    temp_title = f"__validate__{dest.name}"
    CUSTOM_MODELS[temp_title] = dest
    try:
        model = load_model(temp_title, dest, "cpu")
        del model
    except Exception as exc:
        if copied:
            dest.unlink(missing_ok=True)
        raise ValueError(f"Could not load {src.name}: {exc}") from exc
    finally:
        CUSTOM_MODELS.pop(temp_title, None)
        _CUSTOM_META.pop(temp_title, None)
    refresh_custom_models()
    for title, path in CUSTOM_MODELS.items():
        if path.resolve() == dest.resolve():
            return title
    return f"Custom · {dest.stem}"


class _OnnxUpscaler:
    """Thin wrapper for arbitrary custom ONNX image-to-image/upscaler models."""

    def __init__(self, session, scale=4):
        self.session = session
        inp = session.get_inputs()[0]
        self.input_name = inp.name
        self.is_fp16 = "float16" in inp.type
        self.scale = scale


def _ensure_spandrel():
    portable = ROOT / "hat_dependencies"
    if portable.is_dir() and str(portable) not in sys.path:
        sys.path.insert(0, str(portable))
    from spandrel import ModelLoader
    return ModelLoader


def _probe_onnx_scale(session):
    import numpy as np
    inp = session.get_inputs()[0]
    dtype = np.float16 if "float16" in inp.type else np.float32
    shape = inp.shape
    candidates = [(32, 32), (64, 64), (16, 16)]
    if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
        candidates = [(shape[2], shape[3])]
    for h, w in candidates:
        try:
            dummy = np.zeros((1, 3, h, w), dtype=dtype)
            out = session.run(None, {inp.name: dummy})[0]
            if out.ndim == 4 and out.shape[2] >= h and out.shape[2] % h == 0:
                return max(1, int(out.shape[2] // h))
        except Exception:
            continue
    return 4


def native_scale(profile):
    if profile in CUSTOM_MODELS:
        if profile in _CUSTOM_META:
            return _CUSTOM_META[profile][0]
        return 4
    if profile in CV_MODELS:
        return CV_MODELS[profile][1]
    if profile in RRDB_MODELS:
        return RRDB_MODELS[profile][1]
    if profile == ILLUSTRATION:
        return 2
    if profile in JANAI_V3:
        return JANAI_V3[profile][1]
    return 4


def is_fixed_scale(profile):
    return profile in CV_MODELS or profile == ILLUSTRATION or profile in JANAI_V3


def _clear_cuda_cache():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _evict_colorizer_cache():
    global _COLORIZER_CACHE
    with _CACHE_LOCK:
        had = _COLORIZER_CACHE[1] is not None
        _COLORIZER_CACHE = (None, None)
    if had:
        _clear_cuda_cache()


def clear_model_cache():
    """Release cached upscaler, colorizer, face-restoration, bg-removal, de-JPEG, and denoiser sessions."""
    global _MODEL_CACHE, _COLORIZER_CACHE
    with _CACHE_LOCK:
        had = _MODEL_CACHE[1] is not None or _COLORIZER_CACHE[1] is not None
        _MODEL_CACHE = (None, None)
        _COLORIZER_CACHE = (None, None)
    for mod_name in ("studio_faces", "studio_raw", "studio_bgremove", "studio_dejpeg"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "clear_cache"):
            mod.clear_cache()
    if had:
        _clear_cuda_cache()


refresh_custom_models()


def _file_mtime(path):
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _get_cached_model(profile, path, device, denoise, threads, use_half):
    global _MODEL_CACHE
    wdn_mtime = _file_mtime(path.with_name("realesr-general-wdn-x4v3.pth")) if (profile == "Photos" and denoise != 1) else None
    key = (profile, str(path), _file_mtime(path), wdn_mtime, device.lower(), float(denoise), int(threads), bool(use_half))
    with _CACHE_LOCK:
        if _MODEL_CACHE[0] == key and _MODEL_CACHE[1] is not None:
            return _MODEL_CACHE[1]
        old = _MODEL_CACHE[1]
        _MODEL_CACHE = (None, None)
    if old is not None:
        del old
        _clear_cuda_cache()
    model = load_model(profile, path, device.lower(), denoise, threads)
    if use_half:
        model.half()
    with _CACHE_LOCK:
        _MODEL_CACHE = (key, model)
    return model


def _get_cached_colorizer(name, device, threads):
    global _COLORIZER_CACHE
    path = ROOT / "checkpoints" / colorizer_weight(name)
    key = (name, _file_mtime(path), device, int(threads))
    with _CACHE_LOCK:
        if _COLORIZER_CACHE[0] == key and _COLORIZER_CACHE[1] is not None:
            return _COLORIZER_CACHE[1]
        old = _COLORIZER_CACHE[1]
        _COLORIZER_CACHE = (None, None)
    if old is not None:
        del old
        _clear_cuda_cache()
    from studio_colorize import load_colorizer
    bundle = load_colorizer(name, device, threads)
    with _CACHE_LOCK:
        _COLORIZER_CACHE = (key, bundle)
    return bundle


def _available_ram_mib():
    if sys.platform == "win32":
        import ctypes
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        status = _MemoryStatusEx(dwLength=ctypes.sizeof(_MemoryStatusEx))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullAvailPhys / (1024.0 * 1024.0)
    return 8192.0


def _is_oom_error(exc):
    text = str(exc).lower()
    return any(token in text for token in (
        "out of memory",
        "cudaerrormemoryallocation",
        "failed to allocate memory",
        "bfcarena",
        "cublas_status_alloc_failed",
        "cudnn_status_alloc_failed",
    ))


def choose_auto_tile(profile, device, w, h, padding, use_half=False, mirror=False):
    """Pick a fast, memory-safe tile size from TILE_SIZES based on live free memory."""
    from studio_vram_data import PEAK_MIB
    is_transformer = profile in JANAI_V3 and ("_HAT_" in JANAI_V3[profile][0] or "_DAT2_" in JANAI_V3[profile][0])
    is_medium = (profile in RRDB_MODELS or profile == ILLUSTRATION
                 or (profile in JANAI_V3 and not is_transformer))
    max_dim = max(1, int(w), int(h))

    if device == "OpenCL":
        cap = 384 if profile == "LapSRN 8×" else 512
        return min(cap, next((t for t in TILE_SIZES if t >= max_dim), TILE_SIZES[-1]))

    if device == "CPU":
        avail = _available_ram_mib()
        if is_transformer:
            cap = 256 if avail >= 10240 else 160 if avail >= 6144 else 128
        elif is_medium or profile == "LapSRN 8×":
            cap = 384 if avail >= 10240 else 256 if avail >= 6144 else 160
        else:
            cap = 512 if avail >= 8192 else 384 if avail >= 4096 else 160
        return min(cap, next((t for t in TILE_SIZES if t >= max_dim), TILE_SIZES[-1]))

    # CUDA: estimate activation scaling from empirical RTX 4070 measurements (ref patch = 240x240).
    free_mib = 4096.0
    try:
        import torch
        if torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info()
            free_mib = free_bytes / (1024.0 * 1024.0)
    except Exception:
        pass
    budget_mib = max(128.0, free_mib * 0.72 - 512.0)
    peak = float(PEAK_MIB.get(profile, 512))
    if is_transformer:
        ref_act, exponent, cap = max(600.0, peak * 0.85), 1.15, 512
    elif is_medium:
        ref_act, exponent, cap = max(180.0, peak * 0.65), 1.0, 768
    else:
        ref_act, exponent, cap = max(120.0, peak * 0.60), 1.0, 1024
    if use_half:
        ref_act *= 0.55
    if mirror:
        ref_act *= 1.15
    ref_area = 240.0 * 240.0
    chosen = TILE_SIZES[0]
    for candidate in TILE_SIZES:
        if candidate > cap:
            break
        # If the candidate already spans the entire image, no overlap padding is added at runtime.
        eff_w = min(w, candidate + 2 * padding) if candidate < w else w
        eff_h = min(h, candidate + 2 * padding) if candidate < h else h
        ratio = max(1.0, (eff_w * eff_h) / ref_area)
        est_mib = ref_act * (ratio ** exponent)
        if est_mib <= budget_mib:
            chosen = candidate
            if candidate >= max_dim:
                break
        else:
            break
    return chosen


def checkpoint(profile):
    if profile in CUSTOM_MODELS:
        return CUSTOM_MODELS[profile]
    if profile in JANAI_V3:
        return CKPT_DIR / JANAI_V3[profile][0]
    if profile == ILLUSTRATION:
        return CKPT_DIR / ILLUSTRATION_FILE
    name = CV_MODELS[profile][2] if profile in CV_MODELS else MODELS[profile][0] + ".pth"
    return CKPT_DIR / name


EXTRA_URLS = {
    ILLUSTRATION_FILE: "https://github.com/komi-kun/komi-kun-upscale-models/releases/download/upscale-models-v1/" + ILLUSTRATION_FILE,
    WEIGHT: URL,
    DEJPEG_WEIGHT: DEJPEG_URL,
    "yunet.onnx": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "realesr-general-wdn-x4v3.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
    **FACE_URLS,
    **COLORIZER_URLS,
    **BG_URLS,
}

EXTRA_HASHES = {
    WEIGHT: "0074e2f7bec359c613305811c2c4e7123f738010fb3a98ce67044c48ecfc0129",
    **FACE_HASHES,
    **COLORIZER_HASHES,
    **BG_HASHES,
}


def primary_weight_url(profile):
    if profile in CUSTOM_MODELS:
        return ""
    if profile in CV_MODELS:
        _, _, filename, repo = CV_MODELS[profile]
        return f"https://raw.githubusercontent.com/{repo}/{filename}"
    if profile in JANAI_V3:
        variant = JANAI_V3[profile][2]
        return f"https://github.com/the-database/MangaJaNai/releases/download/3.0.0/IllustrationJaNai_V3{variant}.zip"
    if profile == ILLUSTRATION:
        return EXTRA_URLS[ILLUSTRATION_FILE]
    name, _, release = MODELS[profile]
    return f"https://github.com/xinntao/Real-ESRGAN/releases/download/{release}/{name}.pth"


def all_checkpoint_entries():
    """Return metadata dicts describing every built-in, auxiliary, and custom checkpoint."""
    entries = []
    seen_paths = set()

    def add(category, label, path, profile=None, url=""):
        resolved = str(path.resolve()) if path.exists() else str(path)
        if resolved in seen_paths:
            return
        seen_paths.add(resolved)
        exists = path.is_file() and path.stat().st_size > 0
        entries.append({
            "category": category,
            "label": label,
            "filename": path.name,
            "path": path,
            "profile": profile,
            "url": url,
            "installed": exists,
            "size": path.stat().st_size if exists else 0,
            "custom": category == "Custom",
        })

    for profile in MODELS:
        if profile in CUSTOM_MODELS:
            add("Custom", profile.removeprefix("Custom · "), CUSTOM_MODELS[profile], profile, "")
        else:
            add("Upscaler", profile, checkpoint(profile), profile, primary_weight_url(profile))
    add("Denoise / Cleanup", "Photos weak-denoise blend", CKPT_DIR / "realesr-general-wdn-x4v3.pth", None,
        EXTRA_URLS["realesr-general-wdn-x4v3.pth"])
    add("Denoise / Cleanup", "TreeNetDenoiseHeavy (RAW / RGB)", CKPT_DIR / WEIGHT, None, EXTRA_URLS[WEIGHT])
    add("Denoise / Cleanup", "SCUNet Real GAN (1× De-JPEG)", CKPT_DIR / DEJPEG_WEIGHT, None, DEJPEG_URL)
    add("Face restoration", "YuNet (face detector)", CKPT_DIR / "yunet.onnx", None, EXTRA_URLS["yunet.onnx"])
    for fname, (fn, _, url, _) in FACE_MODELS.items():
        add("Face restoration", fname, CKPT_DIR / fn, None, url)
    for cname, (fn, _, _, url, _) in COLORIZERS.items():
        add("Colorizer", cname, CKPT_DIR / fn, None, url)
    for bname, (fn, _, _, _, url, _) in BG_MODELS.items():
        add("Background removal", bname, CKPT_DIR / fn, None, url)
    return entries


def missing_weights(profile, denoise=1.0, face_enhance=False, tree=False,
                    colorize=False, colorize_model=DEFAULT_COLORIZER,
                    face_model=DEFAULT_FACE_MODEL, dejpeg=False,
                    bg_remove=False, bg_model=DEFAULT_BG_MODEL):
    paths = [checkpoint(profile)]
    if profile == "Photos" and denoise != 1:
        paths.append(CKPT_DIR / "realesr-general-wdn-x4v3.pth")
    if face_enhance:
        paths.append(CKPT_DIR / "yunet.onnx")
        paths.append(CKPT_DIR / face_weight(face_model))
    if tree:
        paths.append(CKPT_DIR / WEIGHT)
    if dejpeg:
        paths.append(CKPT_DIR / DEJPEG_WEIGHT)
    if colorize:
        paths.append(CKPT_DIR / colorizer_weight(colorize_model))
    if bg_remove:
        paths.append(CKPT_DIR / bg_weight(bg_model))
    return [path for path in paths if not path.is_file() or path.stat().st_size == 0]


def download(profile, progress, check, denoise=1.0, face_enhance=False, tree=False,
             colorize=False, colorize_model=DEFAULT_COLORIZER,
             face_model=DEFAULT_FACE_MODEL, dejpeg=False,
             bg_remove=False, bg_model=DEFAULT_BG_MODEL):
    primary_url = primary_weight_url(profile)
    for path in missing_weights(profile, denoise, face_enhance, tree, colorize, colorize_model,
                                face_model, dejpeg, bg_remove, bg_model):
        check()
        url = EXTRA_URLS.get(path.name, primary_url)
        if not url:
            raise ValueError(f"Missing custom model file: {path.name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        fetch_weight(profile, path, url, progress, check)


def _sha256_file(path, check):
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            check()
            digest.update(block)
    return digest.hexdigest()


def fetch_weight(profile, path, url, progress, check):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        request = Request(url, headers={"User-Agent": "IlariaImageStudio/1.0"})
        with urlopen(request, timeout=60) as response, partial.open("wb") as stream:
            total = int(response.headers.get("Content-Length", 0))
            while block := response.read(262144):
                check()
                stream.write(block)
                if total:
                    progress(min(99, stream.tell() * 100 // total))
        if total and partial.stat().st_size != total:
            raise OSError(f"Incomplete download: {path.name}")
        if profile and profile in JANAI_V3 and path == checkpoint(profile):
            filename, _, _, checksum = JANAI_V3[profile]
            import hashlib
            from tempfile import TemporaryDirectory
            from zipfile import ZipFile
            with TemporaryDirectory(dir=path.parent) as temp:
                extracted = Path(temp) / filename
                digest = hashlib.sha256()
                with ZipFile(partial) as archive, archive.open(filename) as member, extracted.open("wb") as stream:
                    while block := member.read(1024 * 1024):
                        check()
                        digest.update(block)
                        stream.write(block)
                if digest.hexdigest() != checksum:
                    raise OSError("IllustrationJaNai V3 checkpoint checksum mismatch.")
                os.replace(extracted, partial)
        if path.name in EXTRA_HASHES:
            if _sha256_file(partial, check) != EXTRA_HASHES[path.name]:
                raise OSError(f"Checkpoint checksum mismatch: {path.name}")
        if profile and profile in MODELS and path == checkpoint(profile):
            load_model(profile, partial, "cpu")
        check()
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def load_model(profile, path, device, denoise=1.0, threads=0):
    if profile in CUSTOM_MODELS:
        if path.suffix.lower() == ".onnx":
            if device == "cuda":
                try:
                    import torch  # ensure bundled CUDA/cuDNN DLLs are registered
                except ImportError:
                    pass
            import onnxruntime as ort
            providers = ["CPUExecutionProvider"]
            if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
                providers.insert(0, "CUDAExecutionProvider")
            opts = ort.SessionOptions()
            if threads > 0:
                opts.intra_op_num_threads = threads
            session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
            sc = _probe_onnx_scale(session)
            _CUSTOM_META[profile] = (sc, False)
            return _OnnxUpscaler(session, sc)
        ModelLoader = _ensure_spandrel()
        descriptor = ModelLoader().load_from_file(str(path))
        sc = max(1, int(getattr(descriptor, "scale", 4) or 4))
        can_half = bool(getattr(descriptor, "supports_half", False))
        _CUSTOM_META[profile] = (sc, can_half)
        return descriptor.eval().to(device)
    if profile in JANAI_V3:
        ModelLoader = _ensure_spandrel()
        from safetensors.torch import load_file
        descriptor = ModelLoader().load_from_state_dict(load_file(str(path)))
        return descriptor.eval().to(device)
    if profile == ILLUSTRATION:
        if device == "cuda":
            try:
                import torch
            except ImportError:
                pass
        import onnxruntime as ort
        providers = ["CPUExecutionProvider"]
        if device == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise ValueError("IllustrationJaNai GPU mode requires ONNX Runtime with CUDA. Select CPU.")
            providers.insert(0, "CUDAExecutionProvider")
        session = ort.SessionOptions()
        session.intra_op_num_threads = threads
        return ort.InferenceSession(str(path), sess_options=session, providers=providers)
    if profile in CV_MODELS:
        return cv_network(profile, path, device)
    import torch
    from models.compact import CompactUpscaler
    if profile in RRDB_MODELS:
        from models.rrdb import RRDBNet
        blocks, native, _ = RRDB_MODELS[profile]
        model = RRDBNet(blocks, native)
    else:
        model = CompactUpscaler(MODELS[profile][1])
    weights = torch.load(path, map_location="cpu", weights_only=True)
    state = weights.get("params_ema", weights.get("params", weights))
    if profile == "Photos" and denoise != 1:
        weak = torch.load(path.with_name("realesr-general-wdn-x4v3.pth"), map_location="cpu", weights_only=True)
        weak = weak.get("params_ema", weak.get("params", weak))
        state = {k: torch.lerp(weak[k], v, denoise) for k, v in state.items()}
    model.load_state_dict(state)
    return model.eval().to(device)


def write_large_preview(image, output_path):
    """Keep the original export intact and render a bounded preview for the UI."""
    from PIL import Image
    if image.width * image.height <= 32_000_000:
        return
    image.thumbnail((4096, 4096), Image.Resampling.LANCZOS)
    image.save(output_path.with_suffix(output_path.suffix + ".preview.png"), format="PNG")


def supports_cuda_half(profile):
    if profile in CUSTOM_MODELS:
        if CUSTOM_MODELS[profile].suffix.lower() == ".onnx":
            return False
        if profile in _CUSTOM_META:
            return _CUSTOM_META[profile][1]
        return True
    if profile in JANAI_V3:
        filename = JANAI_V3[profile][0]
        return "_FDAT_" in filename or "_SPAN_" in filename
    return profile != ILLUSTRATION and profile not in CV_MODELS


def _smoothstep(edge0, edge1, x):
    import numpy as np
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def extend_edge_colors(rgb, alpha):
    """Smoothly bleed reliable foreground RGB into transparent and ultra-faint edge pixels."""
    import numpy as np
    from PIL import Image
    cv2 = cv_runtime()
    a_u8 = np.asarray(alpha)
    a_max = int(a_u8.max())
    if a_u8.min() >= 20 or a_max == 0:
        return rgb
    src = np.asarray(rgb, dtype=np.float32)
    a = a_u8.astype(np.float32) / float(a_max)
    near_solid = cv2.dilate((a_u8 >= max(32, a_max // 2)).astype(np.uint8),
                            np.ones((7, 7), np.uint8)) > 0
    fringe_cut = min(20, max(1, a_max // 12))
    untrusted = (a_u8 == 0) | ((a_u8 < fringe_cut) & near_solid)
    if not untrusted.any():
        return rgb
    # Cubic alpha weighting keeps faint edge contamination from overriding solid neighbors
    # while leaving isolated translucent features (shadows, glows) faithful to their own color.
    w = (a * a * a).astype(np.float32)
    w[untrusted] = 0.0
    if float(w.max()) == 0.0:
        w = (a * a * a).astype(np.float32)
        w[a_u8 == 0] = 0.0
    levels = [(src * w[:, :, None], w)]
    while max(levels[-1][1].shape) > 1:
        cw, lw = levels[-1]
        h, wd = lw.shape
        nh, nw = max(1, (h + 1) // 2), max(1, (wd + 1) // 2)
        if h >= 2 and wd >= 2:
            levels.append((cv2.pyrDown(cw, dstsize=(nw, nh)), cv2.pyrDown(lw, dstsize=(nw, nh))))
        else:
            levels.append((cv2.resize(cw, (nw, nh), interpolation=cv2.INTER_AREA),
                           cv2.resize(lw, (nw, nh), interpolation=cv2.INTER_AREA)))
    cw, lw = levels[-1]
    fallback = cw.sum(axis=(0, 1)) / max(float(lw.sum()), 1e-12)
    fill = np.where(lw[:, :, None] > 1e-12, cw / np.maximum(lw[:, :, None], 1e-12), fallback)
    for cw, lw in reversed(levels[:-1]):
        h, wd = lw.shape
        up = cv2.resize(fill, (wd, h), interpolation=cv2.INTER_LINEAR)
        local_cw = cv2.GaussianBlur(cw, (3, 3), 0, borderType=cv2.BORDER_REPLICATE)
        local_lw = cv2.GaussianBlur(lw, (3, 3), 0, borderType=cv2.BORDER_REPLICATE)
        k = 1e-6
        fill = (local_cw + k * up) / (local_lw[:, :, None] + k)
    keep = np.ones(a_u8.shape, dtype=np.float32)
    keep[a_u8 == 0] = 0.0
    if near_solid.any():
        ramp = _smoothstep(0.0, float(fringe_cut), a_u8.astype(np.float32))
        keep = np.where(near_solid & (a_u8 < fringe_cut), ramp, keep)
    out = src * keep[:, :, None] + fill * (1.0 - keep[:, :, None])
    return Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8))


def _ramp_area(length, start_high):
    """Exact integral of positive and negative halves of a diagonal ramp across `length` pixels."""
    import numpy as np
    idx = np.arange(length, dtype=np.float32)
    u0 = idx / float(length)
    u1 = (idx + 1.0) / float(length)
    y0 = (0.5 - u0) if start_high else (u0 - 0.5)
    y1 = (0.5 - u1) if start_high else (u1 - 0.5)
    pos = np.zeros(length, dtype=np.float32)
    neg = np.zeros(length, dtype=np.float32)
    both_pos = (y0 >= 0.0) & (y1 >= 0.0)
    both_neg = (y0 <= 0.0) & (y1 <= 0.0)
    pos[both_pos] = 0.5 * (y0[both_pos] + y1[both_pos])
    neg[both_neg] = -0.5 * (y0[both_neg] + y1[both_neg])
    cross = ~(both_pos | both_neg)
    if np.any(cross):
        cy0, cy1 = y0[cross], y1[cross]
        frac = np.abs(cy0) / (np.abs(cy0) + np.abs(cy1))
        pos[cross] = np.where(cy0 > 0, 0.5 * cy0 * frac, 0.5 * cy1 * (1.0 - frac))
        neg[cross] = np.where(cy0 < 0, -0.5 * cy0 * frac, -0.5 * cy1 * (1.0 - frac))
    return pos, neg


def _mlaa_runs(binary, max_run=24):
    """Compute analytical MLAA coverage deltas along horizontal binary boundary runs."""
    import numpy as np
    h, w = binary.shape
    cov = np.zeros((h, w), dtype=np.float32)
    if h < 2 or w < 2:
        return cov
    diff = binary[:-1].astype(np.int8) - binary[1:].astype(np.int8)
    padded = np.zeros((h - 1, w + 1), dtype=np.int8)
    padded[:, :w] = diff
    flat = padded.ravel()
    changes = np.flatnonzero(np.concatenate(([flat[0] != 0], flat[1:] != flat[:-1])))
    if len(changes) < 2:
        return cov
    stride = w + 1
    cache = {}
    for k in range(len(changes) - 1):
        s_idx = int(changes[k])
        sign = int(flat[s_idx])
        if sign == 0:
            continue
        length = int(changes[k + 1]) - s_idx
        if length > max_run:
            continue
        y = s_idx // stride
        start = s_idx - y * stride
        end = start + length
        left_up = left_dn = right_up = right_dn = False
        if start > 0:
            tl = bool(binary[y, start - 1])
            bl = bool(binary[y + 1, start - 1])
            left_up, left_dn = (not tl, bl) if sign == 1 else (tl, not bl)
        if end < w:
            tr = bool(binary[y, end])
            br = bool(binary[y + 1, end])
            right_up, right_dn = (not tr, br) if sign == 1 else (tr, not br)
        if left_up and right_dn and not (left_dn and right_up):
            start_high = True
        elif left_dn and right_up and not (left_up and right_dn):
            start_high = False
        elif ((left_up and right_up and not left_dn and not right_dn)
              or (left_dn and right_dn and not left_up and not right_up)):
            # Gently round shallow curve apexes while keeping square 90-degree corners sharp.
            if length < 3 or start == 0 or end == w:
                continue
            going_up = left_up
            ny = y - 1 if going_up else y + 2
            if ny < 0 or ny >= h:
                continue
            target_fill = (sign == -1) if going_up else (sign == 1)
            if bool(binary[ny, start - 1]) == target_fill and bool(binary[ny, start]) != target_fill:
                continue
            if bool(binary[ny, end]) == target_fill and bool(binary[ny, end - 1]) != target_fill:
                continue
            half = length // 2
            key = (length, going_up)
            if key not in cache:
                cache[key] = _ramp_area(length, going_up)
            pos_l, neg_l = cache[key]
            if going_up:
                taper = sign * (pos_l[:half] * 0.5)
                cov[y, start:start + half] -= taper
                cov[y, end - half:end] -= taper[::-1]
            else:
                taper = sign * (neg_l[:half] * 0.5)
                cov[y + 1, start:start + half] += taper
                cov[y + 1, end - half:end] += taper[::-1]
            continue
        else:
            continue
        key = (length, start_high)
        if key not in cache:
            cache[key] = _ramp_area(length, start_high)
        pos, neg = cache[key]
        cov[y, start:end] -= sign * pos
        cov[y + 1, start:end] += sign * neg
    return cov


def _mlaa_smooth(a):
    """Apply analytical MLAA only where a boundary lacks genuine sub-pixel anti-aliasing."""
    import numpy as np
    cv2 = cv_runtime()
    binary = a >= 0.5
    cov_h = _mlaa_runs(binary)
    cov_v = _mlaa_runs(binary.T).T
    cov = np.where(np.abs(cov_h) >= np.abs(cov_v), cov_h, cov_v)
    same_sign = (cov_h * cov_v) > 0
    cov = np.where(same_sign, np.clip(cov_h + cov_v, -0.5, 0.5), cov)
    mid = ((a > 0.14) & (a < 0.86)).astype(np.float32)
    b_u8 = binary.astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    edge = (cv2.dilate(b_u8, k3) != cv2.erode(b_u8, k3)).astype(np.float32)
    k5 = np.ones((5, 5), np.float32)
    mid_ratio = cv2.filter2D(mid, -1, k5) / np.maximum(cv2.filter2D(edge, -1, k5), 1.0)
    aliased = _smoothstep(0.35, 0.10, mid_ratio)
    mlaa_a = np.clip(binary.astype(np.float32) + cov, 0.0, 1.0)
    return a * (1.0 - aliased) + mlaa_a * aliased


def _silhouette_confidence(a):
    """Return a [0, 1] mask for cutout silhouettes while sparing soft shadows, glows, and glass."""
    import numpy as np
    cv2 = cv_runtime()
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    hi = cv2.dilate(a, k7)
    lo = cv2.erode(a, k7)
    gx = cv2.Scharr(a, cv2.CV_32F, 1, 0, scale=1.0 / 32.0, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Scharr(a, cv2.CV_32F, 0, 1, scale=1.0 / 32.0, borderType=cv2.BORDER_REPLICATE)
    g_raw = np.hypot(gx, gy)
    g_peak = cv2.dilate(g_raw, k7)
    contrast = _smoothstep(0.80, 0.94, hi) * _smoothstep(0.20, 0.06, lo)
    core = contrast * _smoothstep(0.16, 0.30, g_peak)
    active = (((a > 0.10) & (a < 0.90)) | (g_raw > 0.16)).astype(np.float32)
    conf = cv2.dilate(core * active, k5) * contrast
    flat_mid = ((a > 0.08) & (a < 0.85) & (g_raw < 0.08)).astype(np.float32)
    conf = conf * (1.0 - _smoothstep(0.0, 0.6, cv2.dilate(flat_mid, k5)))
    return cv2.GaussianBlur(conf, (3, 3), 0.7, borderType=cv2.BORDER_REPLICATE)


def _taubin_aa(field, scale, half_width=0.65):
    """Map an upsampled float32 alpha field to calibrated output-pixel anti-aliasing via Taubin distance."""
    import numpy as np
    cv2 = cv_runtime()
    gx = cv2.Scharr(field, cv2.CV_32F, 1, 0, scale=1.0 / 32.0, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Scharr(field, cv2.CV_32F, 0, 1, scale=1.0 / 32.0, borderType=cv2.BORDER_REPLICATE)
    min_grad = 0.08 / max(1.0, float(scale))
    signed_dist = (field - 0.5) / np.maximum(np.hypot(gx, gy), min_grad)
    return _smoothstep(-half_width, half_width, signed_dist)


def antialias_mask(alpha, size, scale):
    import numpy as np
    from PIL import Image
    if scale == 1 or alpha.size == size:
        return alpha
    a_u8 = np.asarray(alpha)
    lo_all, hi_all = int(a_u8.min()), int(a_u8.max())
    if lo_all == hi_all:
        return Image.new("L", size, lo_all)
    cv2 = cv_runtime()
    w_src, h_src = alpha.size
    w_out, h_out = size
    a = a_u8.astype(np.float32) * (1.0 / 255.0)
    conf_src = _silhouette_confidence(a)
    if float(conf_src.max()) < 1e-3:
        base = np.clip(cv2.resize(a, (w_out, h_out), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
        return Image.fromarray((base * 255.0).round().astype(np.uint8))
    work = _mlaa_smooth(a)
    # Process in overlapping horizontal strips for integer scales to cap peak RAM on large exports.
    if h_out % h_src == 0 and w_out % w_src == 0:
        sy = h_out // h_src
        strip_src = max(32, 8_000_000 // max(1, w_out * sy))
        pad = 4
        out = np.empty((h_out, w_out), dtype=np.uint8)
        for y0 in range(0, h_src, strip_src):
            y1 = min(h_src, y0 + strip_src)
            p0, p1 = max(0, y0 - pad), min(h_src, y1 + pad)
            sh_out = (p1 - p0) * sy
            base_s = np.clip(cv2.resize(a[p0:p1], (w_out, sh_out), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
            up_s = cv2.resize(work[p0:p1], (w_out, sh_out), interpolation=cv2.INTER_CUBIC)
            sharp_s = _taubin_aa(up_s, scale, 0.65)
            conf_s = cv2.resize(conf_src[p0:p1], (w_out, sh_out), interpolation=cv2.INTER_LINEAR)
            blended = base_s * (1.0 - conf_s) + sharp_s * conf_s
            iy0, iy1 = (y0 - p0) * sy, (y1 - p0) * sy
            out[y0 * sy:y1 * sy] = (np.clip(blended[iy0:iy1], 0.0, 1.0) * 255.0).round().astype(np.uint8)
        return Image.fromarray(out)
    base = np.clip(cv2.resize(a, (w_out, h_out), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
    up = cv2.resize(work, (w_out, h_out), interpolation=cv2.INTER_CUBIC)
    sharp = _taubin_aa(up, scale, 0.65)
    conf_up = cv2.resize(conf_src, (w_out, h_out), interpolation=cv2.INTER_LINEAR)
    out = np.clip(base * (1.0 - conf_up) + sharp * conf_up, 0.0, 1.0)
    return Image.fromarray((out * 255.0).round().astype(np.uint8))


def _refine_ai_mask(ai_mask, alpha, size, scale):
    """Tighten residual AI edge softness and endpoint bias along crisp silhouettes only."""
    import numpy as np
    from PIL import Image
    mask = ai_mask if ai_mask.size == size else ai_mask.resize(size, Image.Resampling.LANCZOS)
    if scale <= 1:
        return mask
    cv2 = cv_runtime()
    a_src = np.asarray(alpha, dtype=np.float32) * (1.0 / 255.0)
    conf_src = _silhouette_confidence(a_src)
    if float(conf_src.max()) < 1e-3:
        return mask
    m_u8 = np.asarray(mask)
    w_src, h_src = alpha.size
    w_out, h_out = size
    if h_out % h_src == 0 and w_out % w_src == 0:
        sy = h_out // h_src
        strip_src = max(32, 8_000_000 // max(1, w_out * sy))
        pad = 2
        out = np.empty((h_out, w_out), dtype=np.uint8)
        for y0 in range(0, h_src, strip_src):
            y1 = min(h_src, y0 + strip_src)
            p0, p1 = max(0, y0 - pad), min(h_src, y1 + pad)
            m_s = m_u8[p0 * sy:p1 * sy].astype(np.float32) * (1.0 / 255.0)
            sharp_s = _taubin_aa(m_s, scale, 0.70)
            conf_s = cv2.resize(conf_src[p0:p1], (w_out, (p1 - p0) * sy), interpolation=cv2.INTER_LINEAR)
            blended = m_s * (1.0 - conf_s) + sharp_s * conf_s
            iy0, iy1 = (y0 - p0) * sy, (y1 - p0) * sy
            out[y0 * sy:y1 * sy] = (np.clip(blended[iy0:iy1], 0.0, 1.0) * 255.0).round().astype(np.uint8)
        return Image.fromarray(out)
    m_f = m_u8.astype(np.float32) * (1.0 / 255.0)
    sharp = _taubin_aa(m_f, scale, 0.70)
    conf_up = cv2.resize(conf_src, (w_out, h_out), interpolation=cv2.INTER_LINEAR)
    out = np.clip(m_f * (1.0 - conf_up) + sharp * conf_up, 0.0, 1.0)
    return Image.fromarray((out * 255.0).round().astype(np.uint8))


def _infer_dual_bg_tile(patch, mask_patch, floor_patch, ceil_patch, inner_slice,
                        inner_bleed, profile, model, device, use_half, mirror, native, check):
    """Run neural inference on black and white backgrounds to recover aligned RGB and alpha."""
    import numpy as np
    from PIL import Image
    iy0, iy1, ix0, ix1 = inner_slice
    f_in = np.asarray(patch, dtype=np.float32) * (1.0 / 255.0)
    a_in = np.asarray(mask_patch, dtype=np.float32)[:, :, None] * (1.0 / 255.0)
    premult = f_in * a_in
    black_in = Image.fromarray((premult * 255.0).round().astype(np.uint8))
    white_in = Image.fromarray(((premult + (1.0 - a_in)) * 255.0).round().astype(np.uint8))
    b_out = infer_patch(black_in, profile, model, device, use_half, mirror)[iy0:iy1, ix0:ix1]
    check()
    w_out = infer_patch(white_in, profile, model, device, use_half, mirror)[iy0:iy1, ix0:ix1]
    b_f = b_out.astype(np.float32) * (1.0 / 255.0)
    w_f = w_out.astype(np.float32) * (1.0 / 255.0)
    a_raw = np.clip(1.0 - (w_f - b_f).mean(axis=2), 0.0, 1.0)
    pw, ph = mask_patch.size
    up_size = (pw * native, ph * native)
    fl = np.asarray(floor_patch.resize(up_size, Image.Resampling.BILINEAR), np.float32)[iy0:iy1, ix0:ix1] * (1.0 / 255.0)
    ce = np.asarray(ceil_patch.resize(up_size, Image.Resampling.BILINEAR), np.float32)[iy0:iy1, ix0:ix1] * (1.0 / 255.0)
    a_out = np.clip(a_raw, fl, ce)
    # Least-squares unpremultiplication cancels symmetric black/white background overshoot.
    a_3 = a_out[:, :, None]
    pre_out = np.clip(0.5 * (b_f + w_f - (1.0 - a_3)), 0.0, a_3)
    f_raw = np.clip(pre_out / np.maximum(a_3, 1e-4), 0.0, 1.0)
    out_h, out_w = a_out.shape
    f_bleed = np.asarray(inner_bleed.resize((out_w, out_h), Image.Resampling.LANCZOS), np.float32) * (1.0 / 255.0)
    trust = np.clip((a_out - 0.02) / 0.10, 0.0, 1.0)[:, :, None]
    f_out = f_raw * trust + f_bleed * (1.0 - trust)
    return (f_out * 255.0).round().astype(np.uint8), (a_out * 255.0).round().astype(np.uint8)


def infer_patch(patch, profile, model, device, use_half, mirror):
    import numpy as np
    import torch
    array = patch if isinstance(patch, np.ndarray) else np.asarray(patch)
    if profile == ILLUSTRATION:
        ph, pw = array.shape[:2]
        padded = np.pad(array, ((0, ph % 2), (0, pw % 2), (0, 0)), mode="edge")
        tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float16) / np.float16(255)
        output = model.run(None, {"input": tensor})[0][0]
        pixels = (output.transpose(1, 2, 0).astype(np.float32).clip(0, 1)*255).round().astype(np.uint8)
    elif profile in CV_MODELS:
        bgr = np.ascontiguousarray(array[:, :, ::-1])
        pixels = model.upsample(bgr)[:, :, ::-1]
    elif isinstance(model, _OnnxUpscaler):
        dtype = np.float16 if model.is_fp16 else np.float32
        tensor = np.ascontiguousarray(array.transpose(2, 0, 1)[None], dtype=dtype) / dtype(255)
        output = model.session.run(None, {model.input_name: tensor})[0][0]
        pixels = (output.transpose(1, 2, 0).astype(np.float32).clip(0, 1) * 255).round().astype(np.uint8)
    else:
        if not array.flags.writeable or not array.flags.c_contiguous:
            array = np.ascontiguousarray(array).copy()
        ph, pw = array.shape[:2]
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        pad_h = pad_w = 0
        req = getattr(model, "size_requirements", None)
        if req is not None:
            mult = max(1, int(getattr(req, "multiple_of", 1) or 1))
            min_dim = max(1, int(getattr(req, "minimum", 1) or 1))
            pad_h = max(min_dim - ph, (mult - ph % mult) % mult)
            pad_w = max(min_dim - pw, (mult - pw % mult) % mult)
        with torch.inference_mode():
            tensor = tensor.to(device.lower(), dtype=torch.float16 if use_half else torch.float32).div_(255)
            if pad_h or pad_w:
                from torch.nn import functional as F
                tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="replicate")
            output = model(tensor)
            if mirror:
                output = (output + model(tensor.flip(-1)).flip(-1)) * 0.5
            if pad_h or pad_w:
                sc = max(1, int(getattr(model, "scale", 1) or 1))
                output = output[:, :, :ph * sc, :pw * sc]
        pixels = output[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    return pixels


def _extract_metadata(raw):
    meta = {}
    icc = raw.info.get("icc_profile")
    if isinstance(icc, (bytes, bytearray)) and icc:
        meta["icc_profile"] = bytes(icc)
    try:
        exif = raw.getexif()
        if exif:
            exif[274] = 1  # Orientation already baked by exif_transpose
            data = exif.tobytes()
            if data:
                meta["exif"] = data
    except Exception:
        pass
    return meta


def _apply_post(image, post, check):
    if post is None or not post.is_active():
        return image
    from PIL import Image, ImageEnhance, ImageFilter
    import numpy as np
    out = image
    if post.contrast != 100:
        check()
        out = ImageEnhance.Contrast(out).enhance(post.contrast / 100.0)
    if post.saturation != 100:
        check()
        out = ImageEnhance.Color(out).enhance(post.saturation / 100.0)
    if post.sharpen > 0:
        check()
        out = out.filter(ImageFilter.UnsharpMask(radius=1.2, percent=int(round(post.sharpen * 1.6)), threshold=2))
    if post.grain > 0:
        arr = np.array(out, dtype=np.uint8, copy=True)
        h, w = arr.shape[:2]
        sigma = float(post.grain) * 0.16
        rng = np.random.default_rng((w * 73856093) ^ (h * 19349663) ^ int(post.grain))
        strip = max(128, 4_000_000 // max(1, w))
        for y in range(0, h, strip):
            check()
            y1 = min(h, y + strip)
            noise = rng.normal(0.0, sigma, (y1 - y, w, 1)).astype(np.float32)
            block = arr[y:y1].astype(np.float32) + noise
            arr[y:y1] = np.clip(block, 0.0, 255.0).round().astype(np.uint8)
        out = Image.fromarray(arr, mode="RGB")
    return out


def _run_tiled(rgb, rgb_arr, alpha, alpha_floor, alpha_ceil, use_ai_mask, tile, pad,
               index, total, profile, model, native, device, use_half, mirror, progress, check):
    import numpy as np
    from PIL import Image
    h, w = rgb_arr.shape[:2]
    result_arr = np.empty((h * native, w * native, 3), dtype=np.uint8)
    ai_mask_arr = np.empty((h * native, w * native), dtype=np.uint8) if use_ai_mask else None
    alpha_arr = np.asarray(alpha) if use_ai_mask else None
    inv_area = 1.0 / max(1, w * h)
    for y in range(0, h, tile):
        y1 = min(y + tile, h)
        top = max(0, y - pad)
        bottom = min(h, y1 + pad)
        iy0, iy1 = (y - top) * native, (y1 - top) * native
        oy0, oy1 = y * native, y1 * native
        for x in range(0, w, tile):
            check()
            x1 = min(x + tile, w)
            left = max(0, x - pad)
            right = min(w, x1 + pad)
            ix0, ix1 = (x - left) * native, (x1 - left) * native
            ox0, ox1 = x * native, x1 * native
            patch_arr = rgb_arr[top:bottom, left:right]
            if ai_mask_arr is not None:
                m_slice = alpha_arr[top:bottom, left:right]
                low = int(m_slice.min())
                high = int(m_slice.max())
                if high == 0:
                    inner_rgb = rgb.crop((x, y, x1, y1)).resize(((x1 - x) * native, (y1 - y) * native),
                                                                Image.Resampling.BILINEAR)
                    result_arr[oy0:oy1, ox0:ox1] = np.asarray(inner_rgb)
                    ai_mask_arr[oy0:oy1, ox0:ox1] = 0
                elif low == high:
                    pixels = infer_patch(patch_arr, profile, model, device, use_half, mirror)
                    result_arr[oy0:oy1, ox0:ox1] = pixels[iy0:iy1, ix0:ix1]
                    ai_mask_arr[oy0:oy1, ox0:ox1] = low
                else:
                    crop_box = (left, top, right, bottom)
                    rgb_tile, mask_tile = _infer_dual_bg_tile(
                        patch_arr, alpha.crop(crop_box), alpha_floor.crop(crop_box), alpha_ceil.crop(crop_box),
                        (iy0, iy1, ix0, ix1), rgb.crop((x, y, x1, y1)),
                        profile, model, device, use_half, mirror, native, check,
                    )
                    result_arr[oy0:oy1, ox0:ox1] = rgb_tile
                    ai_mask_arr[oy0:oy1, ox0:ox1] = mask_tile
            else:
                pixels = infer_patch(patch_arr, profile, model, device, use_half, mirror)
                result_arr[oy0:oy1, ox0:ox1] = pixels[iy0:iy1, ix0:ix1]
            progress(int(100 * (index + (y * w + x1 * (y1 - y)) * inv_area) / total))
    return Image.fromarray(result_arr), (Image.fromarray(ai_mask_arr) if ai_mask_arr is not None else None)


def _tiled_with_retry(rgb, alpha, use_ai_mask, options, profile, model, native, device,
                      use_half, index, total, progress, check, colorizer_active):
    import numpy as np
    w, h = rgb.size
    alpha_floor = alpha_ceil = None
    if use_ai_mask:
        from PIL import ImageFilter
        alpha_floor = alpha.filter(ImageFilter.MinFilter(3))
        alpha_ceil = alpha.filter(ImageFilter.MaxFilter(3))
    pad = options.padding
    if options.auto_tile:
        tile = choose_auto_tile(profile, device, w, h, pad, use_half, options.mirror)
        tile_idx = TILE_SIZES.index(tile) if tile in TILE_SIZES else 0
    else:
        tile = options.tile
        tile_idx = 0
    rgb_arr = np.asarray(rgb)
    while True:
        try:
            return _run_tiled(
                rgb, rgb_arr, alpha, alpha_floor, alpha_ceil, use_ai_mask, tile, pad,
                index, total, profile, model, native, device, use_half, options.mirror, progress, check,
            )
        except InterruptedError:
            raise
        except Exception as exc:
            if options.auto_tile and _is_oom_error(exc) and tile_idx > 0:
                if not colorizer_active:
                    _evict_colorizer_cache()
                _clear_cuda_cache()
                tile_idx -= 1
                tile = TILE_SIZES[tile_idx]
                continue
            raise


def _process_frame(frame, is_raw, profile, model, native, scale, target_size, fmt_out, device,
                   use_half, resize_filter, frame_progress, check, face_enhance, face_model,
                   face_strength, face_fidelity, tree, dejpeg, options, colorizer, color_strength,
                   bg_bundle, post, roi=None, color_hints=None):
    from PIL import Image, ImageChops, ImageFilter
    crop_box = None
    if roi is not None:
        fw, fh = frame.size
        rx0 = max(0, min(fw - 1, int(roi[0])))
        ry0 = max(0, min(fh - 1, int(roi[1])))
        rx1 = max(rx0 + 1, min(fw, int(roi[2])))
        ry1 = max(ry0 + 1, min(fh, int(roi[3])))
        crop_box = (rx0, ry0, rx1, ry1)
        frame = frame.crop(crop_box)
    w, h = frame.size
    rgb = frame.convert("RGB")
    alpha = frame.getchannel("A")
    minimum, maximum = alpha.getextrema()
    if minimum < 255 and maximum > 0:
        rgb = extend_edge_colors(rgb, alpha)
    if tree and not is_raw:
        from studio_raw import denoise_rendered
        rgb = denoise_rendered(rgb, device, check)
    if dejpeg:
        from studio_dejpeg import clean_jpeg
        check()
        rgb = clean_jpeg(rgb, device, check)
    size = target_size.resolve(w, h, scale) if target_size is not None else (w * scale, h * scale)
    eff_scale = max(size[0] / float(max(1, w)), size[1] / float(max(1, h)))
    second_pass = (native > 1 and eff_scale >= native * 1.75
                   and max(w * native, h * native) <= 2048)
    use_ai_mask = options.alpha_mode == "Use selected AI model" and minimum != maximum

    if second_pass:
        p1_prog = lambda p: frame_progress(int(p * 0.35))
        p2_prog = lambda p: frame_progress(35 + int(p * 0.65))
        mid_rgb, mid_mask = _tiled_with_retry(
            rgb, alpha, use_ai_mask, options, profile, model, native, device, use_half,
            0, 1, p1_prog, check, colorizer is not None,
        )
        mid_alpha = mid_mask if mid_mask is not None else alpha.resize(mid_rgb.size, Image.Resampling.BICUBIC)
        result, ai_mask = _tiled_with_retry(
            mid_rgb, mid_alpha, use_ai_mask, options, profile, model, native, device, use_half,
            0, 1, p2_prog, check, colorizer is not None,
        )
    else:
        result, ai_mask = _tiled_with_retry(
            rgb, alpha, use_ai_mask, options, profile, model, native, device, use_half,
            0, 1, frame_progress, check, colorizer is not None,
        )

    if result.size != size:
        result = result.resize(size, resize_filter)
    if options.blend < 100 or options.preserve_chroma:
        reference = rgb.resize(size, resize_filter)
        if options.preserve_chroma:
            _, cb, cr = reference.convert("YCbCr").split()
            result = Image.merge("YCbCr", (result.convert("YCbCr").getchannel("Y"), cb, cr)).convert("RGB")
        if options.blend < 100:
            result = Image.blend(reference, result, options.blend / 100.0)
    if face_enhance and face_strength > 0:
        from studio_faces import restore_faces
        check()
        result = restore_faces(rgb, result, eff_scale, device, check,
                               model_name=face_model, strength=face_strength, fidelity=face_fidelity)
    if colorizer is not None:
        from studio_colorize import colorize_image, crop_hints_to_roi
        check()
        active_hints = crop_hints_to_roi(color_hints, crop_box) if (color_hints and crop_box) else color_hints
        result = colorize_image(result, colorizer, color_strength,
                                alpha if minimum < 255 else None, check,
                                hints=active_hints, hint_space=(w, h))
    if post is not None and post.is_active():
        result = _apply_post(result, post, check)

    mask = None
    if minimum < 255:
        if ai_mask is not None:
            mask = _refine_ai_mask(ai_mask, alpha, size, max(1, round(eff_scale)))
        elif options.alpha_mode == "Anti-aliased edges":
            mask = antialias_mask(alpha, size, max(1, round(eff_scale)))
        elif options.alpha_mode == "Smooth edges" and minimum != maximum and eff_scale > 1:
            mask = alpha.resize(size, Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(0.45 * eff_scale))
        else:
            mask = alpha.resize(size, Image.Resampling.LANCZOS)
    if bg_bundle is not None:
        from studio_bgremove import predict_mask
        check()
        bg_mask = predict_mask(result, bg_bundle, check)
        mask = bg_mask if mask is None else ImageChops.darker(mask, bg_mask)
    if mask is not None:
        result.putalpha(mask)
        if fmt_out in ("JPEG", "BMP", "PPM"):
            background = Image.new("RGB", size, "white")
            background.paste(result, mask=result.getchannel("A"))
            result = background
    return result


def _enhance_one(source, index, total, profile, model, native, scale, fmt, device, use_half,
                 resize_filter, folder, progress, check, completed, face_enhance, tree, options,
                 encoding, colorizer=None, color_strength=1.0, face_model=DEFAULT_FACE_MODEL,
                 face_strength=1.0, face_fidelity=0.5, dejpeg=False, bg_bundle=None,
                 target_size=None, post=None, export_options=None, roi=None, color_hints=None):
    from PIL import Image, ImageOps, ImageSequence
    exp = export_options or ExportOptions()
    is_raw = source.suffix.lower() in RAW_EXT
    metadata = {}
    frames_in = []
    durations = []
    loop = 0
    animated = False

    if is_raw:
        from studio_raw import decode
        frames_in.append(decode(source, tree, device, check).convert("RGBA"))
    else:
        with Image.open(source) as raw:
            n_frames = getattr(raw, "n_frames", 1)
            if n_frames > 1:
                animated = True
                default_dur = int(raw.info.get("duration", 100) or 100)
                loop = int(raw.info.get("loop", 0) or 0)
                for fr in ImageSequence.Iterator(raw):
                    check()
                    durations.append(int(fr.info.get("duration", default_dur) or default_dur))
                    frames_in.append(fr.convert("RGBA"))
            else:
                frames_in.append(ImageOps.exif_transpose(raw).convert("RGBA"))
            if exp.preserve_metadata:
                metadata = _extract_metadata(raw)

    fmt_out = fmt
    if animated and fmt not in ("GIF", "WebP", "PNG"):
        fmt_out = "GIF" if source.suffix.lower() == ".gif" else "WebP"

    frames_out = []
    n_tot = len(frames_in)
    for fi, frame in enumerate(frames_in):
        check()
        def fprog(pct, _fi=fi):
            overall = (index + (_fi + pct / 100.0) / n_tot) / total
            progress(min(99, int(100 * overall)))
        frames_out.append(_process_frame(
            frame, is_raw, profile, model, native, scale, target_size, fmt_out, device,
            use_half, resize_filter, fprog, check, face_enhance, face_model,
            face_strength, face_fidelity, tree, dejpeg, options, colorizer, color_strength,
            bg_bundle, post, roi=roi, color_hints=color_hints,
        ))
    check()
    folder.mkdir(parents=True, exist_ok=True)
    first = frames_out[0]
    scale_lbl = target_size.label(scale) if target_size is not None else f"{scale}x"
    base = format_export_stem(
        exp.naming_pattern,
        name=source.stem,
        model=MODELS[profile][0],
        scale_label=scale_lbl,
        width=first.width,
        height=first.height,
        fmt=fmt_out,
        colorized=colorizer is not None,
        bg_removed=bg_bundle is not None,
        roi=roi is not None,
    )
    ext = FORMATS[fmt_out]
    with NamedTemporaryFile(dir=folder, delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        presets = ENCODING.get(fmt_out, {})
        kwargs = dict(presets[encoding] if (encoding and encoding in presets)
                      else (presets[next(iter(presets))] if presets else {}))
        if exp.preserve_metadata and metadata and fmt_out in ("PNG", "JPEG", "WebP", "TIFF", "AVIF"):
            if "icc_profile" in metadata:
                kwargs["icc_profile"] = metadata["icc_profile"]
            if "exif" in metadata:
                kwargs["exif"] = metadata["exif"]
        if animated and len(frames_out) > 1:
            save_kw = dict(kwargs, save_all=True, append_images=frames_out[1:],
                           duration=durations, loop=loop)
            if fmt_out == "GIF":
                save_kw["disposal"] = 2
            first.save(stage, format=fmt_out.upper(), **save_kw)
        else:
            first.save(stage, format=fmt_out.upper(), **kwargs)
        check()
        number = 1
        while True:
            suffix = "" if number == 1 else f"_{number}"
            path = folder / f"{base}{suffix}.{ext}"
            try:
                stage.rename(path)  # Windows refuses to overwrite existing files.
                break
            except FileExistsError:
                number += 1
        write_large_preview(first.copy() if first.width * first.height > 32_000_000 else first, path)
        progress(int(100 * (index + 1) / total))
        completed(source, path)
    finally:
        stage.unlink(missing_ok=True)


def enhance(files, profile, scale, fmt, device, folder, progress, check, completed,
            denoise=1.0, face_enhance=False, tree=False, options=ModelOptions(),
            encoding=None, on_item=None, on_error=None,
            colorize=False, colorize_model=DEFAULT_COLORIZER, color_strength=1.0,
            face_model=DEFAULT_FACE_MODEL, face_strength=1.0, face_fidelity=0.5,
            dejpeg=False, bg_remove=False, bg_model=DEFAULT_BG_MODEL,
            target_size=None, post=None, export_options=None, roi=None, color_hints=None):
    files = list(files)
    if not files:
        return
    import torch
    from PIL import Image
    if device == "Auto" and profile in CV_MODELS:
        device = "OpenCL" if opencl_gpu() else "CPU"
    if device == "Auto" and (profile == ILLUSTRATION or (profile in CUSTOM_MODELS and CUSTOM_MODELS[profile].suffix.lower() == ".onnx")):
        import onnxruntime as ort
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            device = "CPU"
    if device == "Auto":
        device = "CUDA" if torch.cuda.is_available() else "CPU"
    want_colorize = bool(colorize and color_strength > 0)
    if not want_colorize:
        _evict_colorizer_cache()
    if not bg_remove:
        mod = sys.modules.get("studio_bgremove")
        if mod is not None:
            mod.clear_cache()
    if not dejpeg:
        mod = sys.modules.get("studio_dejpeg")
        if mod is not None:
            mod.clear_cache()
    if not (face_enhance and face_strength > 0):
        mod = sys.modules.get("studio_faces")
        if mod is not None:
            mod.clear_cache()
    use_half = options.half and device == "CUDA" and supports_cuda_half(profile)
    model = _get_cached_model(profile, checkpoint(profile), device, denoise, options.threads, use_half)
    native = native_scale(profile)
    colorizer = _get_cached_colorizer(colorize_model, device, options.threads) if want_colorize else None
    bg_bundle = None
    if bg_remove:
        from studio_bgremove import load_bg_model
        bg_bundle = load_bg_model(bg_model, device, options.threads)
    try:
        resize_filter = Image.Resampling[options.resample]
        total = len(files)
        for index, source in enumerate(files):
            check()
            if on_item is not None:
                on_item(index, total, source)
            try:
                _enhance_one(source, index, total, profile, model, native, scale, fmt, device,
                             use_half, resize_filter, folder, progress, check, completed,
                             face_enhance, tree, options, encoding, colorizer, color_strength,
                             face_model=face_model, face_strength=face_strength, face_fidelity=face_fidelity,
                             dejpeg=dejpeg, bg_bundle=bg_bundle, target_size=target_size,
                             post=post, export_options=export_options, roi=roi, color_hints=color_hints)
            except InterruptedError:
                raise
            except Exception as exc:
                if on_error is not None and total > 1:
                    on_error(source, exc)
                    progress(int(100 * (index + 1) / total))
                    continue
                raise
    finally:
        if device == "CUDA" and torch.cuda.is_available():
            torch.cuda.empty_cache()
