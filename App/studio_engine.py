from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import os
import sys
from studio_raw import RAW_EXT, WEIGHT, URL

MODELS = {
    "Photos": ("realesr-general-x4v3", 32, "v0.2.5.0"),
    "Anime / Cartoons": ("realesr-animevideov3", 16, "v0.2.5.0"),
}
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


def cv_network(profile, path):
    vendor = str(ROOT / "vendor")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    import cv2
    network = cv2.dnn_superres.DnnSuperResImpl_create()
    network.readModel(str(path))
    family, factor, _, _ = CV_MODELS[profile]
    network.setModel(family, factor)
    return network


ROOT = Path(__file__).resolve().parent


def checkpoint(profile):
    name = CV_MODELS[profile][2] if profile in CV_MODELS else MODELS[profile][0] + ".pth"
    return ROOT / "checkpoints" / name


EXTRA_URLS = {
    WEIGHT: URL,
    "yunet.onnx": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "gfpgan_1.4.onnx": "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gfpgan_1.4.onnx",
    "realesr-general-wdn-x4v3.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
}


def missing_weights(profile, denoise=1.0, face_enhance=False, tree=False):
    paths = [checkpoint(profile)]
    if profile == "Photos" and denoise != 1:
        paths.append(paths[0].with_name("realesr-general-wdn-x4v3.pth"))
    if face_enhance:
        paths.extend(paths[0].with_name(name) for name in ("yunet.onnx", "gfpgan_1.4.onnx"))
    if tree:
        paths.append(paths[0].with_name(WEIGHT))
    return [path for path in paths if not path.is_file() or path.stat().st_size == 0]


def download(profile, progress, check, denoise=1.0, face_enhance=False, tree=False):
    name, _, release = MODELS[profile]
    primary_url = f"https://github.com/xinntao/Real-ESRGAN/releases/download/{release}/{name}.pth"
    if profile in CV_MODELS:
        _, _, filename, repo = CV_MODELS[profile]
        primary_url = f"https://raw.githubusercontent.com/{repo}/{filename}"
    for path in missing_weights(profile, denoise, face_enhance, tree):
        check()
        path.parent.mkdir(parents=True, exist_ok=True)
        fetch_weight(profile, path, EXTRA_URLS.get(path.name, primary_url), progress, check)


def fetch_weight(profile, path, url, progress, check):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with urlopen(url, timeout=45) as response, partial.open("wb") as stream:
            total = int(response.headers.get("Content-Length", 0))
            while block := response.read(262144):
                check()
                stream.write(block)
                if total:
                    progress(min(99, stream.tell() * 100 // total))
        if total and partial.stat().st_size != total:
            raise OSError(f"Incomplete download: {path.name}")
        if path.name == WEIGHT:
            import hashlib
            if hashlib.sha256(partial.read_bytes()).hexdigest() != "0074e2f7bec359c613305811c2c4e7123f738010fb3a98ce67044c48ecfc0129":
                raise OSError("TreeNet checkpoint checksum mismatch.")
        if path == checkpoint(profile):
            load_model(profile, partial, "cpu")
        check()
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def load_model(profile, path, device, denoise=1.0):
    if profile in CV_MODELS:
        return cv_network(profile, path)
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


def enhance(files, profile, scale, fmt, device, folder, progress, check, completed, denoise=1.0, face_enhance=False, tree=False):
    import torch
    import numpy as np
    from PIL import Image, ImageOps
    if device == "Auto":
        device = "CUDA" if torch.cuda.is_available() else "CPU"
    model = load_model(profile, checkpoint(profile), device.lower(), denoise)
    native = CV_MODELS[profile][1] if profile in CV_MODELS else 4
    if profile in RRDB_MODELS:
        native = RRDB_MODELS[profile][1]
    for index, source in enumerate(files):
        check()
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
        if tree and source.suffix.lower() not in RAW_EXT:
            from studio_raw import denoise_rendered
            rgb = denoise_rendered(frame, device, check)
        result = Image.new("RGB", (w * native, h * native))
        tile = 160
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                check()
                x1, y1 = min(x + tile, w), min(y + tile, h)
                left, top = max(0, x - 40), max(0, y - 40)
                patch = rgb.crop((left, top, min(w, x1 + 40), min(h, y1 + 40)))
                array = np.array(patch)
                if profile in CV_MODELS:
                    bgr = np.ascontiguousarray(array[:, :, ::-1])
                    pixels = model.upsample(bgr)[:, :, ::-1]
                else:
                    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
                    with torch.inference_mode():
                        output = model(tensor.to(device.lower(), dtype=torch.float32).div_(255))
                    pixels = output[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
                pixels = pixels[(y-top)*native:(y1-top)*native, (x-left)*native:(x1-left)*native]
                result.paste(Image.fromarray(pixels), (x*native, y*native))
                progress(int(100 * (index + (y*w + x1*(y1-y))/(w*h)) / len(files)))
        size = (w * scale, h * scale)
        if result.size != size:
            result = result.resize(size, Image.Resampling.LANCZOS)
        if face_enhance:
            from studio_faces import restore_faces
            check()
            result = restore_faces(rgb, result, scale, device, check)
        alpha = frame.getchannel("A")
        if alpha.getextrema()[0] < 255:
            result.putalpha(alpha.resize(size, Image.Resampling.LANCZOS))
            if fmt == "JPEG":
                background = Image.new("RGB", size, "white")
                background.paste(result, mask=result.getchannel("A"))
                result = background
        check()
        folder.mkdir(parents=True, exist_ok=True)
        base = source.stem + "_" + MODELS[profile][0] + f"_{scale}x"
        ext = {"JPEG": "jpg", "PNG": "png", "WebP": "webp"}[fmt]
        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            stage = Path(tmp.name)
        try:
            result.save(stage, format=fmt.upper(), quality=95)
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
