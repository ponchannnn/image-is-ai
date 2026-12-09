"""AIに渡したJPEGと、AIが返したPNGの画素差分を出力する。

使い方: python diff.py images/input.jpg images/ai_ideal.png [--threshold 0] [--out output]

出力:
  diff_heatmap.png : 画素ごとの差(RGB最大値)を強調表示
  diff_mask.png    : threshold を超えた画素を白
  diff_overlay.png : 元画像に変更箇所を赤で重ねたもの + バウンディングボックス
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jpeg", type=Path, help="AIに渡したJPEG")
    ap.add_argument("ai_png", type=Path, help="AIが返したPNG")
    ap.add_argument("--threshold", type=int, default=0, help="この値を超える差を『変更』とみなす")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "latest")
    args = ap.parse_args()

    a, b = load_rgb(args.jpeg), load_rgb(args.ai_png)
    if a.shape != b.shape:
        raise SystemExit(f"サイズ不一致: {args.jpeg}={a.shape[1]}x{a.shape[0]}, "
                         f"{args.ai_png}={b.shape[1]}x{b.shape[0]} (AIがリサイズしている可能性)")

    diff = np.abs(a - b).max(axis=-1)  # 画素ごとにRGBの最大差
    mask = diff > args.threshold
    total = diff.size

    print(f"画像サイズ        : {a.shape[1]}x{a.shape[0]}")
    print(f"完全一致画素      : {(diff == 0).sum() / total:.2%}")
    print(f"変更画素(>{args.threshold:>3}) : {mask.sum()} px ({mask.sum() / total:.2%})")
    print(f"差の最大 / 平均   : {diff.max()} / {diff.mean():.3f}")
    print("差のヒストグラム  :", {k: int((diff == k).sum()) for k in range(6)}, f"6以上: {int((diff >= 6).sum())}")

    args.out.mkdir(parents=True, exist_ok=True)
    scale = 255 / max(int(diff.max()), 1)
    Image.fromarray((diff * scale).astype(np.uint8)).save(args.out / "diff_heatmap.png")
    Image.fromarray((mask * 255).astype(np.uint8)).save(args.out / "diff_mask.png")

    overlay = a.astype(np.uint8).copy()
    overlay[mask] = (0.4 * overlay[mask] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
    overlay_img = Image.fromarray(overlay)
    if mask.any():
        ys, xs = np.nonzero(mask)
        box = (xs.min(), ys.min(), xs.max(), ys.max())
        ImageDraw.Draw(overlay_img).rectangle(box, outline=(255, 255, 0), width=2)
        print(f"変更領域(bbox)    : x={box[0]}..{box[2]}, y={box[1]}..{box[3]}")
    overlay_img.save(args.out / "diff_overlay.png")
    print(f"出力先            : {args.out}/")


if __name__ == "__main__":
    main()
