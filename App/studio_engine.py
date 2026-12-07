from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
import os
import sys
from studio_colorize import COLORIZER_HASHES, COLORIZER_URLS, DEFAULT_COLORIZER, weight_name as colorizer_weight
from studio_options import ModelOptions, ENCODING, FORMATS
from studio_raw import RAW_EXT, WEIGHT, URL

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


ROOT = Path(__file__).resolve().parent


def checkpoint(profile):
    if profile in JANAI_V3:
        return ROOT / 'checkpoints' / JANAI_V3[profile][0]
    if profile == ILLUSTRATION:
        return ROOT / "checkpoints" / ILLUSTRATION_FILE
    name = CV_MODELS[profile][2] if profile in CV_MODELS else MODELS[profile][0] + ".pth"
    return ROOT / "checkpoints" / name


EXTRA_URLS = {
    ILLUSTRATION_FILE: "https://github.com/komi-kun/komi-kun-upscale-models/releases/download/upscale-models-v1/" + ILLUSTRATION_FILE,
    WEIGHT: URL,
    "yunet.onnx": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "gfpgan_1.4.onnx": "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gfpgan_1.4.onnx",
    "realesr-general-wdn-x4v3.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
    **COLORIZER_URLS,
}


def missing_weights(profile, denoise=1.0, face_enhance=False, tree=False, colorize=False, colorize_model=DEFAULT_COLORIZER):
    paths = [checkpoint(profile)]
    if profile == "Photos" and denoise != 1:
        paths.append(paths[0].with_name("realesr-general-wdn-x4v3.pth"))
    if face_enhance:
        paths.extend(paths[0].with_name(name) for name in ("yunet.onnx", "gfpgan_1.4.onnx"))
    if tree:
        paths.append(paths[0].with_name(WEIGHT))
    if colorize:
        paths.append(paths[0].with_name(colorizer_weight(colorize_model)))
    return [path for path in paths if not path.is_file() or path.stat().st_size == 0]


def download(profile, progress, check, denoise=1.0, face_enhance=False, tree=False, colorize=False, colorize_model=DEFAULT_COLORIZER):
    name, _, release = MODELS[profile]
    primary_url = f"https://github.com/xinntao/Real-ESRGAN/releases/download/{release}/{name}.pth"
    if profile in CV_MODELS:
        _, _, filename, repo = CV_MODELS[profile]
        primary_url = f"https://raw.githubusercontent.com/{repo}/{filename}"
    if profile in JANAI_V3:
        variant = JANAI_V3[profile][2]
        primary_url = f"https://github.com/the-database/MangaJaNai/releases/download/3.0.0/IllustrationJaNai_V3{variant}.zip"
    for path in missing_weights(profile, denoise, face_enhance, tree, colorize, colorize_model):
        check()
        path.parent.mkdir(parents=True, exist_ok=True)
        fetch_weight(profile, path, EXTRA_URLS.get(path.name, primary_url), progress, check)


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
        request = Request(url, headers={"User-Agent": "IlariaImageUpscaler/1.0"})
        with urlopen(request, timeout=45) as response, partial.open("wb") as stream:
            total = int(response.headers.get("Content-Length", 0))
            while block := response.read(262144):
                check()
                stream.write(block)
                if total:
                    progress(min(99, stream.tell() * 100 // total))
        if total and partial.stat().st_size != total:
            raise OSError(f"Incomplete download: {path.name}")
        if profile in JANAI_V3 and path == checkpoint(profile):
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
        if path.name == WEIGHT:
            if _sha256_file(partial, check) != "0074e2f7bec359c613305811c2c4e7123f738010fb3a98ce67044c48ecfc0129":
                raise OSError("TreeNet checkpoint checksum mismatch.")
        if path.name in COLORIZER_HASHES:
            if _sha256_file(partial, check) != COLORIZER_HASHES[path.name]:
                raise OSError(f"Colorizer checkpoint checksum mismatch: {path.name}")
        if path == checkpoint(profile):
            load_model(profile, partial, "cpu")
        check()
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def load_model(profile, path, device, denoise=1.0, threads=0):
    if profile in JANAI_V3:
        portable = ROOT / "hat_dependencies"
        if portable.is_dir() and str(portable) not in sys.path:
            sys.path.insert(0, str(portable))
        from safetensors.torch import load_file
        from spandrel import ModelLoader
        descriptor = ModelLoader().load_from_state_dict(load_file(str(path)))
        return descriptor.eval().to(device)
    if profile == ILLUSTRATION:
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
    array = np.array(patch)
    if profile == ILLUSTRATION:
        ph, pw = array.shape[:2]
        padded = np.pad(array, ((0, ph % 2), (0, pw % 2), (0, 0)), mode="edge")
        tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float16) / np.float16(255)
        output = model.run(None, {"input": tensor})[0][0]
        pixels = (output.transpose(1, 2, 0).astype(np.float32).clip(0, 1)*255).round().astype(np.uint8)
    elif profile in CV_MODELS:
        bgr = np.ascontiguousarray(array[:, :, ::-1])
        pixels = model.upsample(bgr)[:, :, ::-1]
    else:
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        with torch.inference_mode():
            tensor = tensor.to(device.lower(), dtype=torch.float16 if use_half else torch.float32).div_(255)
            output = model(tensor)
            if mirror:
                output = (output + model(tensor.flip(-1)).flip(-1)) * 0.5
        pixels = output[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    return pixels


def _enhance_one(source, index, total, profile, model, native, scale, fmt, device, use_half,
                 resize_filter, folder, progress, check, completed, face_enhance, tree, options,
                 encoding, colorizer=None, color_strength=1.0):
    from PIL import Image, ImageOps
    if source.suffix.lower() in RAW_EXT:
        from studio_raw import decode
        frame = decode(source, tree, device, check).convert("RGBA")
    else:
        with Image.open(source) as raw:
            if getattr(raw, "n_frames", 1) > 1:
                raise ValueError(f"{source.name}: select a still image.")
            frame = ImageOps.exif_transpose(raw).convert("RGBA")
    w, h = frame.size
    rgb = frame.convert("RGB")
    alpha = frame.getchannel("A")
    minimum, maximum = alpha.getextrema()
    if minimum < 255 and maximum > 0:
        rgb = extend_edge_colors(rgb, alpha)
    if tree and source.suffix.lower() not in RAW_EXT:
        from studio_raw import denoise_rendered
        rgb = denoise_rendered(rgb, device, check)
    result = Image.new("RGB", (w * native, h * native))
    ai_mask = (Image.new("L", result.size) if options.alpha_mode == "Use selected AI model"
               and minimum != maximum else None)
    alpha_floor = alpha_ceil = None
    if ai_mask is not None:
        from PIL import ImageFilter
        alpha_floor = alpha.filter(ImageFilter.MinFilter(3))
        alpha_ceil = alpha.filter(ImageFilter.MaxFilter(3))
    tile = options.tile
    pad = options.padding
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            check()
            x1, y1 = min(x + tile, w), min(y + tile, h)
            left, top = max(0, x - pad), max(0, y - pad)
            crop_box = (left, top, min(w, x1 + pad), min(h, y1 + pad))
            patch = rgb.crop(crop_box)
            iy0, iy1 = (y - top) * native, (y1 - top) * native
            ix0, ix1 = (x - left) * native, (x1 - left) * native
            box = (x * native, y * native, x1 * native, y1 * native)
            if ai_mask is not None:
                mask_patch = alpha.crop(crop_box)
                low, high = mask_patch.getextrema()
                if high == 0:
                    inner_rgb = rgb.crop((x, y, x1, y1)).resize(((x1 - x) * native, (y1 - y) * native),
                                                                Image.Resampling.BILINEAR)
                    result.paste(inner_rgb, (x * native, y * native))
                    ai_mask.paste(0, box)
                elif low == high:
                    pixels = infer_patch(patch, profile, model, device, use_half, options.mirror)
                    result.paste(Image.fromarray(pixels[iy0:iy1, ix0:ix1]), (x * native, y * native))
                    ai_mask.paste(low, box)
                else:
                    rgb_tile, mask_tile = _infer_dual_bg_tile(
                        patch, mask_patch, alpha_floor.crop(crop_box), alpha_ceil.crop(crop_box),
                        (iy0, iy1, ix0, ix1), rgb.crop((x, y, x1, y1)),
                        profile, model, device, use_half, options.mirror, native, check,
                    )
                    result.paste(Image.fromarray(rgb_tile), (x * native, y * native))
                    ai_mask.paste(Image.fromarray(mask_tile), box)
            else:
                pixels = infer_patch(patch, profile, model, device, use_half, options.mirror)
                result.paste(Image.fromarray(pixels[iy0:iy1, ix0:ix1]), (x * native, y * native))
            progress(int(100 * (index + (y*w + x1*(y1-y))/(w*h)) / total))
    size = (w * scale, h * scale)
    if result.size != size:
        result = result.resize(size, resize_filter)
    if options.blend < 100 or options.preserve_chroma:
        reference = rgb.resize(size, resize_filter)
        if options.preserve_chroma:
            _, cb, cr = reference.convert("YCbCr").split()
            result = Image.merge("YCbCr", (result.convert("YCbCr").getchannel("Y"), cb, cr)).convert("RGB")
        if options.blend < 100:
            result = Image.blend(reference, result, options.blend / 100)
    if face_enhance:
        from studio_faces import restore_faces
        check()
        result = restore_faces(rgb, result, scale, device, check)
    if colorizer is not None:
        from studio_colorize import colorize_image
        check()
        result = colorize_image(result, colorizer, color_strength,
                                alpha if minimum < 255 else None, check)
    if minimum < 255:
        if ai_mask is not None:
            mask = _refine_ai_mask(ai_mask, alpha, size, scale)
        elif options.alpha_mode == "Anti-aliased edges":
            mask = antialias_mask(alpha, size, scale)
        elif options.alpha_mode == "Smooth edges" and minimum != maximum and scale > 1:
            from PIL import ImageFilter
            mask = alpha.resize(size, Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(0.45 * scale))
        else:
            mask = alpha.resize(size, Image.Resampling.LANCZOS)
        result.putalpha(mask)
        if fmt in ("JPEG", "BMP", "PPM"):
            background = Image.new("RGB", size, "white")
            background.paste(result, mask=result.getchannel("A"))
            result = background
    check()
    folder.mkdir(parents=True, exist_ok=True)
    base = source.stem + "_" + MODELS[profile][0] + f"_{scale}x" + ("_color" if colorizer is not None else "")
    ext = FORMATS[fmt]
    with NamedTemporaryFile(dir=folder, delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        presets = ENCODING.get(fmt, {})
        kwargs = presets[encoding or next(iter(presets))] if presets else {}
        result.save(stage, format=fmt.upper(), **kwargs)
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
        write_large_preview(result, path)
        completed(source, path)
    finally:
        stage.unlink(missing_ok=True)


def enhance(files, profile, scale, fmt, device, folder, progress, check, completed,
            denoise=1.0, face_enhance=False, tree=False, options=ModelOptions(),
            encoding=None, on_item=None, on_error=None,
            colorize=False, colorize_model=DEFAULT_COLORIZER, color_strength=1.0):
    files = list(files)
    if not files:
        return
    import torch
    from PIL import Image
    if device == "Auto" and profile in CV_MODELS:
        device = "OpenCL" if opencl_gpu() else "CPU"
    if device == "Auto" and profile == ILLUSTRATION:
        import onnxruntime as ort
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            device = "CPU"
    if device == "Auto":
        device = "CUDA" if torch.cuda.is_available() else "CPU"
    model = load_model(profile, checkpoint(profile), device.lower(), denoise, options.threads)
    colorizer = None
    try:
        if colorize and color_strength > 0:
            from studio_colorize import load_colorizer
            colorizer = load_colorizer(colorize_model, device, options.threads)
        native = CV_MODELS[profile][1] if profile in CV_MODELS else 4
        if profile in RRDB_MODELS:
            native = RRDB_MODELS[profile][1]
        if profile == ILLUSTRATION:
            native = 2
        if profile in JANAI_V3:
            native = JANAI_V3[profile][1]
        use_half = options.half and device == "CUDA" and supports_cuda_half(profile)
        if use_half:
            model.half()
        resize_filter = Image.Resampling[options.resample]
        total = len(files)
        for index, source in enumerate(files):
            check()
            if on_item is not None:
                on_item(index, total, source)
            try:
                _enhance_one(source, index, total, profile, model, native, scale, fmt, device,
                             use_half, resize_filter, folder, progress, check, completed,
                             face_enhance, tree, options, encoding, colorizer, color_strength)
            except InterruptedError:
                raise
            except Exception as exc:
                if on_error is not None and total > 1:
                    on_error(source, exc)
                    progress(int(100 * (index + 1) / total))
                    continue
                raise
    finally:
        del colorizer
        del model
        if device == "CUDA" and torch.cuda.is_available():
            torch.cuda.empty_cache()
