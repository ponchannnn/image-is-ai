"""最終画像1枚だけから、高周波成分が局所的に多い領域(=AIが描き足した疑い)を探す。

前提: AIに渡す前に低品質JPEGで高周波を落としてあり、AIの出力は高品質JPEG。
      → 無加工部分は高周波がほぼ無く、AIが新しく描いた部分だけ高周波が残る。

使い方: python hf_detect.py images_sim/ai_q100.jpg [--min-freq 6] [--threshold 1.5] [--out output/hf]

出力:
  hf_heatmap.png : 8x8ブロックごとの高周波エネルギー(log)
  hf_mask.png    : threshold を超えたブロック
  hf_overlay.png : 疑わしいブロックを赤、最大連結領域を黄枠で表示
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def dct_matrix(n: int = 8) -> np.ndarray:
    k = np.arange(n)
    m = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n)) * np.sqrt(2 / n)
    m[0] /= np.sqrt(2)
    return m


def block_dct(y: np.ndarray) -> np.ndarray:
    """(H, W) → (H/8, W/8, 8, 8) のブロックDCT係数。JPEGと同じ8x8グリッド(左上起点)。"""
    h, w = y.shape[0] // 8 * 8, y.shape[1] // 8 * 8
    blocks = y[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
    d = dct_matrix()
    return d @ blocks @ d.T


def jpeg_quality_hint(img: Image.Image) -> str:
    q = getattr(img, "quantization", None)
    if not q:
        return "JPEGではない"
    return f"輝度量子化テーブル平均 {np.mean(q[0]):.1f} (1.0 なら quality 100 相当)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--min-freq", type=int, default=6, help="u+v がこの値以上の係数を高周波とみなす")
    ap.add_argument("--threshold", type=float, default=1.5, help="log10(1+高周波エネルギー) の閾値")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "latest")
    args = ap.parse_args()

    img = Image.open(args.image)
    rgb = np.asarray(img.convert("RGB"), dtype=np.float64)
    y = rgb @ np.array([0.299, 0.587, 0.114]) - 128  # JPEGと同じ輝度式

    coef = block_dct(y)
    u, v = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    hf = (u + v) >= args.min_freq
    energy = np.log10(1 + (coef[..., hf] ** 2).sum(axis=-1))  # (H/8, W/8)

    mask = energy > args.threshold
    mask = ndimage.binary_opening(mask)                # 孤立ブロックを除去
    mask = ndimage.binary_closing(mask, iterations=2)  # 物体内部の平坦部を埋める

    print(f"画像              : {args.image} {img.size[0]}x{img.size[1]}")
    print(f"量子化            : {jpeg_quality_hint(img)}")
    print(f"高周波エネルギー  : 中央値 {np.median(energy):.2f} / 95% {np.percentile(energy, 95):.2f} / 最大 {energy.max():.2f}")
    print(f"疑わしいブロック  : {mask.sum()} / {mask.size} ({mask.mean():.2%})")

    args.out.mkdir(parents=True, exist_ok=True)
    bh, bw = energy.shape
    heat = (np.clip(energy / max(energy.max(), 1e-9), 0, 1) * 255).astype(np.uint8)
    Image.fromarray(heat).resize((bw * 8, bh * 8), Image.NEAREST).save(args.out / "hf_heatmap.png")
    Image.fromarray((mask * 255).astype(np.uint8)).resize((bw * 8, bh * 8), Image.NEAREST).save(args.out / "hf_mask.png")

    overlay = rgb[: bh * 8, : bw * 8].astype(np.uint8).copy()
    px_mask = np.kron(mask, np.ones((8, 8), dtype=bool))
    overlay[px_mask] = (0.4 * overlay[px_mask] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
    overlay_img = Image.fromarray(overlay)
    labels, n = ndimage.label(mask)
    if n:
        largest = np.argmax(ndimage.sum(mask, labels, range(1, n + 1))) + 1
        sl = ndimage.find_objects((labels == largest).astype(int))[0]
        box = (sl[1].start * 8, sl[0].start * 8, sl[1].stop * 8 - 1, sl[0].stop * 8 - 1)
        ImageDraw.Draw(overlay_img).rectangle(box, outline=(255, 255, 0), width=3)
        print(f"最大領域(bbox)    : x={box[0]}..{box[2]}, y={box[1]}..{box[3]}  (連結領域 {n} 個)")
    overlay_img.save(args.out / "hf_overlay.png")
    print(f"出力先            : {args.out}/")


if __name__ == "__main__":
    main()
