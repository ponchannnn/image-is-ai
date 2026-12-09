"""テスト用画像の生成。

1. images/original.png   : 元画像(自前の写真があれば差し替えてOK)
2. images/input.jpg      : 固定パラメータでJPEG化(AIに渡すもの)
3. images/ai_ideal.png   : 理想的なAI出力の模擬(ゴミ箱以外は完全に無変更)
4. images/ai_realistic.png: 現実的なAI出力の模擬(全体に微小ノイズ + ゴミ箱)
"""

import numpy as np
import sys
from PIL import Image, ImageDraw, ImageFilter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # リポジトリ直下を import 対象にする
from common.jpeg_params import png_to_jpeg

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "data" / "sample"
W, H = 640, 480


def make_original() -> Image.Image:
    rng = np.random.default_rng(0)
    y = np.linspace(0, 1, H)[:, None]
    sky = np.stack([120 + 80 * y, 170 + 50 * y, 230 - 20 * y], axis=-1) * np.ones((1, W, 1))
    arr = sky.copy()
    arr[H * 2 // 3:] = [90, 140, 70]  # 地面
    arr += rng.normal(0, 6, arr.shape)  # 写真っぽいテクスチャ
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.rectangle([60, 150, 260, 330], fill=(180, 120, 90))   # 建物
    d.polygon([(40, 150), (160, 70), (280, 150)], fill=(140, 60, 50))
    d.rectangle([130, 250, 180, 330], fill=(80, 50, 30))     # ドア
    d.ellipse([480, 40, 560, 120], fill=(255, 230, 120))     # 太陽
    return img.filter(ImageFilter.GaussianBlur(0.7))


def draw_trash_can(img: Image.Image, x: int, y: int) -> Image.Image:
    img = img.copy()
    d = ImageDraw.Draw(img)
    d.polygon([(x, y), (x + 60, y), (x + 52, y + 90), (x + 8, y + 90)], fill=(70, 75, 80))
    d.rectangle([x - 5, y - 10, x + 65, y], fill=(50, 55, 60))
    for i in range(3):
        d.line([(x + 15 + i * 15, y + 10), (x + 15 + i * 15, y + 80)], fill=(40, 40, 45), width=3)
    return img


if __name__ == "__main__":
    IMG_DIR.mkdir(exist_ok=True)
    make_original().save(IMG_DIR / "original.png")
    png_to_jpeg(IMG_DIR / "original.png", IMG_DIR / "input.jpg")

    # AIは input.jpg をデコードした画素を受け取る、という想定
    received = Image.open(IMG_DIR / "input.jpg").convert("RGB")

    draw_trash_can(received, 400, 260).save(IMG_DIR / "ai_ideal.png")

    noisy = np.asarray(received, dtype=np.float32)
    noisy += np.random.default_rng(1).normal(0, 1.5, noisy.shape)
    noisy_img = Image.fromarray(np.clip(np.round(noisy), 0, 255).astype(np.uint8))
    draw_trash_can(noisy_img, 400, 260).save(IMG_DIR / "ai_realistic.png")
    print("generated:", *sorted(p.name for p in IMG_DIR.iterdir()))
