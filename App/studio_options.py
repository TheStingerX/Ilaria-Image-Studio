from dataclasses import dataclass
from PIL import Image

FORMATS = {"PNG":"png", "JPEG":"jpg", "WebP":"webp", "TIFF":"tif", "BMP":"bmp",
           "TGA":"tga", "PPM":"ppm"}
Image.init()
if "AVIF" in Image.SAVE:
    FORMATS["AVIF"] = "avif"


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


ENCODING = {
    "PNG": {"Balanced": {"compress_level":6}, "Fast": {"compress_level":1}, "Smallest": {"compress_level":9}},
    "JPEG": {"High": {"quality":95}, "Compact": {"quality":80}, "Maximum": {"quality":100,"subsampling":0}},
    "WebP": {"High": {"quality":95}, "Compact": {"quality":80}, "Lossless": {"lossless":True}},
    "TIFF": {"Uncompressed": {}, "Deflate": {"compression":"tiff_adobe_deflate"}, "LZW": {"compression":"tiff_lzw"}},
    "TGA": {"Uncompressed": {}, "RLE": {"compression":"tga_rle"}},
    "AVIF": {"High": {"quality":90}, "Compact": {"quality":65}, "Maximum": {"quality":100}},
}
