from dataclasses import dataclass
import re
from PIL import Image

FORMATS = {"PNG": "png", "JPEG": "jpg", "WebP": "webp", "TIFF": "tif", "BMP": "bmp",
           "TGA": "tga", "PPM": "ppm", "GIF": "gif"}
Image.init()
if "AVIF" in Image.SAVE:
    FORMATS["AVIF"] = "avif"

TILE_SIZES = (64, 96, 128, 160, 256, 384, 512, 640, 768, 896, 1024)
DEFAULT_NAMING = "{name}_{model}_{scale}"
_INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


@dataclass(frozen=True)
class ModelOptions:
    tile: int = 160
    padding: int = 40
    blend: int = 100
    resample: str = "LANCZOS"
    mirror: bool = False
    half: bool = False
    threads: int = 0
    preserve_chroma: bool = False
    alpha_mode: str = "Anti-aliased edges"
    auto_tile: bool = False


@dataclass(frozen=True)
class PostOptions:
    sharpen: int = 0
    grain: int = 0
    contrast: int = 100
    saturation: int = 100

    def is_active(self):
        return self.sharpen > 0 or self.grain > 0 or self.contrast != 100 or self.saturation != 100


@dataclass(frozen=True)
class TargetSize:
    mode: str = "scale"  # "scale", "max_side", "exact"
    width: int = 3840
    height: int = 2160
    keep_aspect: bool = True

    def resolve(self, src_w, src_h, scale):
        src_w, src_h = max(1, int(src_w)), max(1, int(src_h))
        if self.mode == "max_side":
            cap = max(16, int(self.width))
            ratio = cap / float(max(src_w, src_h))
            return max(1, round(src_w * ratio)), max(1, round(src_h * ratio))
        if self.mode == "exact":
            tw, th = max(16, int(self.width)), max(16, int(self.height))
            if self.keep_aspect:
                ratio = min(tw / float(src_w), th / float(src_h))
                return max(1, round(src_w * ratio)), max(1, round(src_h * ratio))
            return tw, th
        return max(1, int(src_w * scale)), max(1, int(src_h * scale))

    def label(self, scale):
        if self.mode == "max_side":
            return f"max{int(self.width)}px"
        if self.mode == "exact":
            return f"{int(self.width)}x{int(self.height)}"
        return f"{int(scale)}x"

    def is_custom(self):
        return self.mode in ("max_side", "exact")


@dataclass(frozen=True)
class ExportOptions:
    preserve_metadata: bool = True
    naming_pattern: str = DEFAULT_NAMING
    include_subfolders: bool = False
    keep_folder_structure: bool = True


def format_export_stem(pattern, *, name, model, scale_label, width, height, fmt,
                       colorized=False, bg_removed=False, roi=False):
    raw = (pattern or "").strip() or DEFAULT_NAMING
    values = {
        "name": name,
        "model": model,
        "scale": scale_label,
        "w": width,
        "h": height,
        "fmt": fmt.lower(),
        "color": "_color" if colorized else "",
        "bg": "_nobg" if bg_removed else "",
    }
    try:
        rendered = raw.format_map(values)
    except (KeyError, ValueError, IndexError):
        rendered = DEFAULT_NAMING.format_map(values)
        raw = DEFAULT_NAMING
    if raw == DEFAULT_NAMING:
        if colorized:
            rendered += "_color"
        if bg_removed:
            rendered += "_nobg"
    if roi and not rendered.endswith("_roi"):
        rendered += "_roi"
    cleaned = _INVALID_CHARS.sub("_", rendered).strip(" .")
    return cleaned or f"{name}_{scale_label}"


ENCODING = {
    "PNG": {"Balanced": {"compress_level": 6}, "Fast": {"compress_level": 1}, "Smallest": {"compress_level": 9}},
    "JPEG": {"High": {"quality": 95}, "Compact": {"quality": 80}, "Maximum": {"quality": 100, "subsampling": 0}},
    "WebP": {"High": {"quality": 95}, "Compact": {"quality": 80}, "Lossless": {"lossless": True}},
    "TIFF": {"Uncompressed": {}, "Deflate": {"compression": "tiff_adobe_deflate"}, "LZW": {"compression": "tiff_lzw"}},
    "TGA": {"Uncompressed": {}, "RLE": {"compression": "tga_rle"}},
    "AVIF": {"High": {"quality": 90}, "Compact": {"quality": 65}, "Maximum": {"quality": 100}},
}
