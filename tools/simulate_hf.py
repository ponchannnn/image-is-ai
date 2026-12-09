"""高周波手法の検証用シミュレーション(AIが変更部分以外を完全に保つ理想ケース)。

images_sim/
  original.png     : 質感のある元画像
  input_q20.jpg    : AIに渡す低品質JPEG(高周波を落とす)
  ai_q100.jpg      : AI出力の模擬。input_q20 をデコード → ゴミ箱を描画 → quality 100 で保存
  control_q100.jpg : 対照。input_q20 をデコード → 何も描かず quality 100 で保存
  noprior_q100.jpg : 対照。低品質を経由せず original に直接ゴミ箱 → quality 100
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # リポジトリ直下を import 対象にする
from common.jpeg_params import save_jpeg

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sim"
W, H = 1024, 768
AI_PARAMS = {"quality": 100, "subsampling": 2}  # Geminiの出力に合わせる


def make_original(rng: np.random.Generator) -> Image.Image:
    yy, xx = np.mgrid[0:H, 0:W]
    arr = np.empty((H, W, 3))
    arr[:] = [225, 220, 210]                                # 壁
    floor = yy > H * 0.72
    grain = 20 * np.sin(xx / 3.0 + 4 * np.sin(yy / 40.0))  # 木目
    arr[floor] = np.array([150, 100, 60]) + grain[floor, None]
    arr += rng.normal(0, 4, arr.shape)                     # センサーノイズ風
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.rectangle([100, 380, 520, 400], fill=(140, 95, 60))  # 机
    for x in (110, 495):
        d.rectangle([x, 400, x + 15, 640], fill=(130, 85, 55))
    d.rectangle([200, 270, 360, 375], fill=(70, 70, 75))   # ノートPC
    return img.filter(ImageFilter.GaussianBlur(0.6))


def draw_trash_can(img: Image.Image, rng: np.random.Generator, x: int = 650, y: int = 470) -> Image.Image:
    img = img.copy()
    d = ImageDraw.Draw(img)
    d.rectangle([x, y, x + 110, y + 170], fill=(55, 80, 60))
    d.rectangle([x - 4, y - 15, x + 114, y], fill=(45, 65, 50))
    for i in range(1, 6):
        d.line([(x + i * 18, y + 10), (x + i * 18, y + 160)], fill=(35, 50, 40), width=2)
    arr = np.asarray(img, dtype=np.float64)
    region = (slice(y - 15, y + 171), slice(x - 4, x + 115))
    arr[region] += rng.normal(0, 6, arr[region].shape)      # 金属の質感
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-quality", type=int, default=20)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    OUT.mkdir(exist_ok=True)
    original = make_original(rng)
    original.save(OUT / "original.png")

    save_jpeg(original, OUT / "input_q20.jpg", quality=args.input_quality)
    received = Image.open(OUT / "input_q20.jpg").convert("RGB")

    save_jpeg(draw_trash_can(received, rng), OUT / "ai_q100.jpg", **AI_PARAMS)
    save_jpeg(received, OUT / "control_q100.jpg", **AI_PARAMS)
    save_jpeg(draw_trash_can(original, rng), OUT / "noprior_q100.jpg", **AI_PARAMS)
    print(f"input quality={args.input_quality} / AI出力 {AI_PARAMS}")
    print("generated:", *sorted(p.name for p in OUT.iterdir()))
