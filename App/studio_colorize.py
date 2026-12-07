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
    "DeOldify Stable (Balanced / Landscapes)": (
        "deoldify_stable.onnx", "deoldify", 512,
        FACEFUSION_BASE + "deoldify_stable.onnx",
        "b1623cecd1bace5966d0364b86920e9a1421a7fd0f55d63604e359e9ab9c4824",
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


def crop_hints_to_roi(hints, roi):
    """Translate source-pixel color-hint strokes into ROI-local coordinates, dropping non-overlapping strokes."""
    if not hints or roi is None:
        return hints
    rx0, ry0, rx1, ry1 = roi
    rw, rh = rx1 - rx0, ry1 - ry0
    kept = []
    for radius, r, g, b, points in hints:
        if not points:
            continue
        pad = float(radius) + 2.0
        xs = [p[0] - rx0 for p in points]
        ys = [p[1] - ry0 for p in points]
        if max(xs) < -pad or min(xs) > rw + pad or max(ys) < -pad or min(ys) > rh + pad:
            continue
        shifted = tuple((p[0] - rx0, p[1] - ry0) for p in points)
        kept.append((radius, r, g, b, shifted))
    return tuple(kept) if kept else None


def _rasterize_hints(cv2, hints, hint_space, mw, mh):
    """Rasterize immutable hint strokes `(radius, r, g, b, ((x, y), ...))` onto a (mh, mw) canvas.

    Strokes with `r < 0` act as smooth pixel-accurate eraser strokes clearing `hint_mask`.
    """
    if not hints:
        return None, None, 0.0
    sw, sh = hint_space
    sx = mw / float(max(1, sw))
    sy = mh / float(max(1, sh))
    sr = 0.5 * (sx + sy)
    hint_rgb = np.zeros((mh, mw, 3), dtype=np.uint8)
    hint_mask = np.zeros((mh, mw), dtype=np.uint8)
    radii = []
    for radius, r, g, b, points in hints:
        if not points:
            continue
        is_eraser = int(r) < 0
        rad = max(2, int(round(float(radius) * sr)))
        if not is_eraser:
            radii.append(float(rad))
        color = (0, 0, 0) if is_eraser else (int(r), int(g), int(b))
        mval = 0 if is_eraser else 255
        pts = [(int(round(px * sx)), int(round(py * sy))) for px, py in points]
        if len(pts) == 1:
            cv2.circle(hint_rgb, pts[0], rad, color, -1, cv2.LINE_8)
            cv2.circle(hint_mask, pts[0], rad, mval, -1, cv2.LINE_8)
        else:
            for p0, p1 in zip(pts, pts[1:]):
                cv2.line(hint_rgb, p0, p1, color, rad * 2, cv2.LINE_8)
                cv2.line(hint_mask, p0, p1, mval, rad * 2, cv2.LINE_8)
            for p in pts:
                cv2.circle(hint_rgb, p, rad, color, -1, cv2.LINE_8)
                cv2.circle(hint_mask, p, rad, mval, -1, cv2.LINE_8)
    if int(hint_mask.max()) == 0:
        return None, None, 0.0
    mean_rad = float(sum(radii) / max(1, len(radii)))
    return hint_rgb, hint_mask, mean_rad


def _isotropic_hint_propagate(cv2, guide_gray_u8, hint_rgb, hint_mask, *,
                              sigma_edge=7.5, decay=0.00025, iters_coarse=110, iters_fine=80):
    """2D isotropic edge-stopping color diffusion (Levin-style Red-Black SOR) with zero stripe artifacts.

    Returns (fill_lab [H,W,3], alpha [H,W] in [0,1]) where alpha is ~1 inside edge-bounded
    regions touched by hints and ~0 across ink lines / strong luminance edges / distant areas.
    """
    h, w = guide_gray_u8.shape[:2]
    # Remove fine film grain before computing edge weights while keeping crisp contours.
    clean_full = cv2.bilateralFilter(guide_gray_u8, 5, 16.0, 2.5)
    hint_lab_full = cv2.cvtColor(hint_rgb.astype(np.float32) * (1.0 / 255.0), cv2.COLOR_RGB2LAB)

    def _solve_level(gray_u8, h_lab, h_mask_b, init_state, n_iters, dec):
        g = gray_u8.astype(np.float32)
        gh, gw = g.shape
        # Stronger barrier on dark ink outlines so thin 1-2px lines never leak.
        ink = g < 60.0
        inv_2s2 = 1.0 / max(1.0, 2.0 * float(sigma_edge) * float(sigma_edge))

        def _aff(a, b, ia, ib):
            d = a - b
            w_ab = np.exp(-(d * d) * inv_2s2)
            w_ab *= np.where(ia != ib, 0.0, 1.0)
            w_ab *= np.where(np.abs(d) > sigma_edge * 3.0, 0.0, 1.0)
            return w_ab.astype(np.float32)

        # Pad by 1 pixel so 4-neighbor Red-Black SOR updates stay vectorised and fast.
        st = np.zeros((gh + 2, gw + 2, 4), dtype=np.float32)
        seed = np.zeros((gh, gw, 4), dtype=np.float32)
        seed[h_mask_b, 0] = 1.0
        seed[h_mask_b, 1:] = h_lab[h_mask_b]
        if init_state is not None:
            st[1:-1, 1:-1] = init_state
        st[1:-1, 1:-1][h_mask_b] = seed[h_mask_b]

        wl = np.zeros((gh, gw), dtype=np.float32)
        wr = np.zeros((gh, gw), dtype=np.float32)
        wu = np.zeros((gh, gw), dtype=np.float32)
        wd = np.zeros((gh, gw), dtype=np.float32)
        wh = _aff(g[:, :-1], g[:, 1:], ink[:, :-1], ink[:, 1:])
        wv = _aff(g[:-1, :], g[1:, :], ink[:-1, :], ink[1:, :])
        wr[:, :-1] = wh
        wl[:, 1:] = wh
        wd[:-1, :] = wv
        wu[1:, :] = wv
        inv_wsum = (1.0 / np.maximum(wl + wr + wu + wd + np.float32(dec), 1e-6))[:, :, None]
        # Pre-normalise weights so each SOR step needs only 4 multiplies + adds.
        pl = wl[:, :, None] * inv_wsum
        pr = wr[:, :, None] * inv_wsum
        pu = wu[:, :, None] * inv_wsum
        pd = wd[:, :, None] * inv_wsum
        free = (~h_mask_b)[:, :, None]
        omega = np.float32(1.78)
        one_m_w = np.float32(1.0 - 1.78)

        # Two checkerboards (red = (y+x)%2==0, black = (y+x)%2==1) via 4 strided slice groups.
        phases = (
            ((0, 0), (1, 1)),
            ((0, 1), (1, 0)),
        )
        for _ in range(n_iters):
            for pairs in phases:
                for ry, rx in pairs:
                    sy = slice(ry, gh, 2)
                    sx = slice(rx, gw, 2)
                    cy = slice(ry + 1, gh + 1, 2)
                    cx = slice(rx + 1, gw + 1, 2)
                    gs = (pl[sy, sx] * st[cy, slice(rx, gw, 2)]
                          + pr[sy, sx] * st[cy, slice(rx + 2, gw + 2, 2)]
                          + pu[sy, sx] * st[slice(ry, gh, 2), cx]
                          + pd[sy, sx] * st[slice(ry + 2, gh + 2, 2), cx])
                    cur = st[cy, cx]
                    upd = cur * one_m_w + gs * omega
                    st[cy, cx] = np.where(free[sy, sx], upd, cur)
        return st[1:-1, 1:-1]

    def _down_gray(src, dw, dh):
        avg = cv2.resize(src, (dw, dh), interpolation=cv2.INTER_AREA)
        mn = cv2.resize(cv2.erode(src, np.ones((2, 2), np.uint8)), (dw, dh), interpolation=cv2.INTER_AREA)
        return np.where(mn < 70, np.minimum(avg, mn), avg)

    scale_f = min(1.0, 256.0 / float(max(h, w)))
    fw, fh = max(32, round(w * scale_f)), max(32, round(h * scale_f))
    cw, ch = max(24, fw // 2), max(24, fh // 2)

    g_f = _down_gray(clean_full, fw, fh)
    m_f = cv2.resize(hint_mask, (fw, fh), interpolation=cv2.INTER_NEAREST) > 0
    lab_f = cv2.resize(hint_lab_full, (fw, fh), interpolation=cv2.INTER_NEAREST)

    g_c = _down_gray(g_f, cw, ch)
    m_c = cv2.resize(hint_mask, (cw, ch), interpolation=cv2.INTER_AREA) > 40
    lab_c = cv2.resize(hint_lab_full, (cw, ch), interpolation=cv2.INTER_NEAREST)

    if m_c.any():
        st_c = _solve_level(g_c, lab_c, m_c, None, iters_coarse, decay * 2.0)
        init_f = cv2.resize(st_c, (fw, fh), interpolation=cv2.INTER_NEAREST)
    else:
        init_f = None
    st_f = _solve_level(g_f, lab_f, m_f, init_f, iters_fine, decay)

    inf_f = np.clip(st_f[:, :, 0], 0.0, 1.0)
    fill_f = st_f[:, :, 1:] / np.maximum(inf_f[:, :, None], 1e-4)
    # Clamp Lab components to valid range (mild SOR overshoot protection).
    fill_f[:, :, 0] = np.clip(fill_f[:, :, 0], 0.0, 100.0)
    fill_f[:, :, 1:] = np.clip(fill_f[:, :, 1:], -127.0, 127.0)
    t = np.clip((inf_f - 0.12) / 0.30, 0.0, 1.0)
    alpha_f = t * t * (3.0 - 2.0 * t)
    alpha_f[m_f] = 1.0

    fill_up = cv2.resize(fill_f, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha_up = cv2.resize(alpha_f, (w, h), interpolation=cv2.INTER_LINEAR)
    ximg = getattr(cv2, "ximgproc", None)
    if ximg is not None and hasattr(ximg, "guidedFilter"):
        g_norm = clean_full.astype(np.float32) * (1.0 / 255.0)
        alpha_up = np.clip(ximg.guidedFilter(g_norm, alpha_up.astype(np.float32), 4, 0.002), 0.0, 1.0)
    alpha_up[hint_mask > 0] = 1.0
    fill_up[hint_mask > 0] = hint_lab_full[hint_mask > 0]
    return fill_up, alpha_up


def _propagate_ab_hints(cv2, guide_gray_u8, pred_ab, hint_rgb, hint_mask, _mean_rad):
    """Apply edge-bounded user color hints onto DDColor / DeOldify Lab (a, b) predictions."""
    fill_lab, alpha = _isotropic_hint_propagate(
        cv2, guide_gray_u8, hint_rgb, hint_mask, sigma_edge=9.5, decay=0.00025,
    )
    a3 = alpha[:, :, None]
    out = pred_ab * (1.0 - a3) + fill_lab[:, :, 1:] * a3
    return np.clip(out, -127.0, 127.0).astype(np.float32)


def _propagate_manga_hints(cv2, guide_gray_u8, pred_rgb, hint_rgb, hint_mask, _mean_rad):
    """Reinforce native Manga Colorization v2 hints inside ink-bounded regions without leaking."""
    pred_lab = cv2.cvtColor(np.clip(pred_rgb, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB)
    fill_lab, alpha = _isotropic_hint_propagate(
        cv2, guide_gray_u8, hint_rgb, hint_mask, sigma_edge=8.0, decay=0.00015,
    )
    ink_keep = np.clip((guide_gray_u8.astype(np.float32) - 45.0) / 50.0, 0.0, 1.0)
    a = np.clip(alpha * ink_keep, 0.0, 1.0)
    # Blend lightness strongly enough for white paper to take vivid paint while preserving dark shading.
    a_l = a * 0.82
    pred_lab[:, :, 0] = np.clip(pred_lab[:, :, 0] * (1.0 - a_l) + fill_lab[:, :, 0] * a_l, 0.0, 100.0)
    pred_lab[:, :, 1] = np.clip(pred_lab[:, :, 1] * (1.0 - a) + fill_lab[:, :, 1] * a, -127.0, 127.0)
    pred_lab[:, :, 2] = np.clip(pred_lab[:, :, 2] * (1.0 - a) + fill_lab[:, :, 2] * a, -127.0, 127.0)
    return np.clip(cv2.cvtColor(pred_lab, cv2.COLOR_LAB2RGB), 0.0, 1.0)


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


def colorize_image(image, bundle, strength=1.0, alpha=None, check=lambda: None,
                   hints=None, hint_space=None):
    """Colorize a PIL RGB image using a preloaded (session, kind, target_size) bundle and optional color hints."""
    strength = float(max(0.0, min(1.0, strength)))
    if strength <= 0.0:
        return image
    cv2 = _cv2()
    session, kind, target_size = bundle
    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    hspace = hint_space if hint_space else (w, h)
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
        if hints:
            h_rgb, h_mask, mrad = _rasterize_hints(cv2, hints, hspace, mw, mh)
            if h_mask is not None:
                pred_ab = _propagate_ab_hints(cv2, gray, pred_ab, h_rgb, h_mask, mrad)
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
        if hints:
            h_rgb, h_mask, mrad = _rasterize_hints(cv2, hints, hspace, mw, mh)
            if h_mask is not None:
                pred_ab = _propagate_ab_hints(cv2, gray, pred_ab, h_rgb, h_mask, mrad)
                check()
        return Image.fromarray(_merge_lab_strips(rgb, pred_ab, strength, check))

    if kind == "manga":
        mw, mh = _manga_size(w, h, short_target=target_size)
        raw_small = cv2.resize(rgb, (mw, mh), interpolation=_resize_interp(cv2, w, h, mw, mh))
        small = _composite_small_on_white(raw_small, alpha, mw, mh) if alpha is not None else raw_small
        gray_u8 = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        gray_m = gray_u8.astype(np.float32) * (1.0 / 255.0)
        tensor = np.zeros((1, 5, mh, mw), dtype=np.float32)
        tensor[0, 0] = gray_m
        h_rgb = h_mask = None
        mrad = 0.0
        if hints:
            h_rgb, h_mask, mrad = _rasterize_hints(cv2, hints, hspace, mw, mh)
            if h_mask is not None:
                mask_f = (h_mask > 0).astype(np.float32)
                # Official manga-colorization-v2 convention: RGB normalized to [-1, 1] * mask, ch4 = mask.
                hint_norm = h_rgb.astype(np.float32) * (1.0 / 127.5) - 1.0
                tensor[0, 1:4] = (hint_norm * mask_f[:, :, None]).transpose(2, 0, 1)
                tensor[0, 4] = mask_f
        pred_rgb = session.run(None, {input_name: tensor})[0][0].transpose(1, 2, 0).astype(np.float32)
        check()
        if h_mask is not None:
            pred_rgb = _propagate_manga_hints(cv2, gray_u8, pred_rgb, h_rgb, h_mask, mrad)
            check()
        base_gray = (gray_m if alpha is None
                     else cv2.cvtColor(raw_small, cv2.COLOR_RGB2GRAY).astype(np.float32) * (1.0 / 255.0))
        return Image.fromarray(_merge_manga_strips(rgb, pred_rgb, base_gray, strength, check))

    raise ValueError(f"Unsupported colorizer type: {kind}")
