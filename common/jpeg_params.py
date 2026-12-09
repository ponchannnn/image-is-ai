"""JPEG変換の固定パラメータ。

比較の前提は「同じ画素 + 同じパラメータ + 同じエンコーダ → 同じJPEG」なので、
変換は必ずこのモジュール経由で行う。
"""
from pathlib import Path

from PIL import Image

JPEG_PARAMS = {
    "quality": 90,
    "subsampling": 2,      # 0=4:4:4, 1=4:2:2, 2=4:2:0
    "optimize": False,
    "progressive": False,
}


def save_jpeg(img: Image.Image, dst: Path, **overrides) -> None:
    """固定パラメータで保存。overrides で quality などを上書きできる。"""
    img.convert("RGB").save(dst, format="JPEG", **{**JPEG_PARAMS, **overrides})  # アルファはJPEG非対応なので落とす


def png_to_jpeg(src: Path, dst: Path, **overrides) -> None:
    save_jpeg(Image.open(src), dst, **overrides)
