"""PNG → 固定パラメータJPEG。AIに渡す画像を作る。

使い方: python make_jpeg.py images/original.png images/input.jpg [--quality 20]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # リポジトリ直下を import 対象にする
from common.jpeg_params import JPEG_PARAMS, png_to_jpeg

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--quality", type=int, default=JPEG_PARAMS["quality"])
    args = ap.parse_args()
    png_to_jpeg(args.src, args.dst, quality=args.quality)
    print(f"{args.src} -> {args.dst}  params={ {**JPEG_PARAMS, 'quality': args.quality} }")
