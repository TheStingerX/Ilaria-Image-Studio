import math

from studio_engine import CV_MODELS
from studio_vram_data import PEAK_MIB


def vram_info(profile, device, options, tree=False, faces=False, weak=False, colorize_model=None):
    """Report a hardware-specific reference, never a hard admission limit."""
    if device == "CPU":
        return "VRAM: 0 GiB (CPU)", "All selected processing runs on the CPU and uses system RAM."
    key = "PhotosWDN" if profile == "Photos" and weak else profile
    parts = [(profile, PEAK_MIB[key])]
    if tree and profile not in CV_MODELS:
        parts.append(("TreeNetDenoiseHeavy", PEAK_MIB["TreeNet"]))
    if faces and profile not in CV_MODELS:
        parts.append(("GFPGAN 1.4", PEAK_MIB["GFPGAN"]))
    if colorize_model and profile not in CV_MODELS and colorize_model in PEAK_MIB:
        parts.append((colorize_model, PEAK_MIB[colorize_model]))
    # The probes run separately. Summing them plus headroom is a conservative budget.
    budget = math.ceil((sum(mib for _, mib in parts) / 1024 + 0.75) * 2) / 2
    changed = options.tile != 160 or options.padding != 40 or options.mirror or options.half
    prefix = "Default-settings reference" if changed else "Estimated free VRAM"
    backend = "OpenCL" if profile in CV_MODELS else "CUDA"
    text = f"{prefix}: {budget:g} GiB on {backend}"
    details = [f"{name}: {mib:,} MiB observed" for name, mib in parts]
    if profile in CV_MODELS and (tree or faces or colorize_model):
        details.append("Optional denoising, face restoration and colorization run on CPU with this backend.")
    if weak:
        details.append("The weak-denoise checkpoint is blended on CPU before loading one Photos network on GPU.")
    if faces:
        details.append("YuNet: 0 GiB (CPU face detection).")
    details.extend([
        "Test GPU: NVIDIA GeForce RTX 4070, 12 GiB. Separate processes, two inference passes per checkpoint.",
        "Upscaling: tile 160 px + 40 px context per side. TreeNet: 256 px. GFPGAN: 512 px. Colorizers: 512–576 px.",
        "Sampled increase in device memory. Budget includes 0.75 GiB headroom, rounded up to 0.5 GiB.",
        "Driver, precision and tile settings affect usage. Larger tiles can require more. Auto on CPU uses 0 GiB VRAM.",
    ])
    return text, "\n".join(details)
