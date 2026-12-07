import math

from studio_engine import CUSTOM_MODELS, CV_MODELS
from studio_vram_data import PEAK_MIB


def vram_info(profile, device, options, tree=False, faces=False, weak=False,
              colorize_model=None, face_model="GFPGAN 1.4", dejpeg=False, bg_model=None):
    """Report a hardware-specific reference, never a hard admission limit."""
    if device == "CPU":
        return "VRAM: 0 GiB (CPU)", "All selected processing runs on the CPU and uses system RAM."
    is_custom = profile in CUSTOM_MODELS
    key = "PhotosWDN" if profile == "Photos" and weak else profile
    base_mib = PEAK_MIB.get(key, 1024)
    parts = [(profile, base_mib)]
    if tree and profile not in CV_MODELS:
        parts.append(("TreeNetDenoiseHeavy", PEAK_MIB["TreeNet"]))
    if dejpeg and profile not in CV_MODELS:
        parts.append(("SCUNet De-JPEG", PEAK_MIB["SCUNet"]))
    if faces and profile not in CV_MODELS:
        f_key = "CodeFormer" if face_model == "CodeFormer" else "GFPGAN"
        parts.append((face_model, PEAK_MIB[f_key]))
    if colorize_model and profile not in CV_MODELS and colorize_model in PEAK_MIB:
        parts.append((colorize_model, PEAK_MIB[colorize_model]))
    if bg_model and profile not in CV_MODELS and bg_model in PEAK_MIB:
        parts.append((bg_model, PEAK_MIB[bg_model]))
    # The probes run separately. Summing them plus headroom is a conservative budget.
    budget = math.ceil((sum(mib for _, mib in parts) / 1024 + 0.75) * 2) / 2
    changed = is_custom or options.auto_tile or options.tile != 160 or options.padding != 40 or options.mirror or options.half
    prefix = "Reference estimate" if changed else "Estimated free VRAM"
    backend = "OpenCL" if profile in CV_MODELS else "CUDA"
    text = f"{prefix}: {budget:g} GiB on {backend}"
    details = [f"{name}: ~{mib:,} MiB" if (is_custom and name == profile) else f"{name}: {mib:,} MiB observed"
               for name, mib in parts]
    if is_custom:
        details.append("Custom model VRAM depends on architecture and parameter count (1,024 MiB placeholder used).")
    if options.auto_tile:
        details.append("Automatic tile sizing enabled: tile size adapts to available memory with automatic step-down on OOM.")
    if profile in CV_MODELS and (tree or dejpeg or faces or colorize_model or bg_model):
        details.append("Optional denoising, De-JPEG, face restoration, colorization and background removal run on CPU with this backend.")
    if weak:
        details.append("The weak-denoise checkpoint is blended on CPU before loading one Photos network on GPU.")
    if faces:
        details.append("YuNet: 0 GiB (CPU face detection).")
    details.extend([
        "Test GPU: NVIDIA GeForce RTX 4070, 12 GiB. Separate processes, two inference passes per checkpoint.",
        "Upscaling: tile 160 px + 40 px context per side. TreeNet: 256 px. Faces: 512 px. Colorizers: 512–576 px. BG: 1024 px.",
        "Budget includes 0.75 GiB headroom, rounded up to 0.5 GiB.",
        "Driver, precision and tile settings affect usage. Larger tiles can require more. Auto on CPU uses 0 GiB VRAM.",
    ])
    return text, "\n".join(details)
