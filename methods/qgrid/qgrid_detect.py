"""最終画像1枚 + AIに渡したJPEGの quality だけから、加工領域を探す(二重JPEG圧縮の解析)。

考え方: AIに渡したJPEGのDCT係数はすべて「量子化ステップ Q の整数倍」になっている。
        AIが全体を作り直しても、無加工部分は画素がほぼ保たれるので係数は格子の近くに残る。
        AIが新しく描いた部分は格子と無関係な値になる(格子からの距離が 0〜0.5 に一様に散る)。

使い方: python qgrid_detect.py images/dst_q80.jpg --quality 20 [--threshold 0.08] [--gt output/gt_gemini/diff_mask.png]

出力:
  qgrid_heatmap.png : ブロックごとの「格子からのずれ」(白いほど格子から外れている)
  qgrid_mask.png    : threshold を超えたブロック
  qgrid_overlay.png : 疑わしいブロックを赤、最大連結領域を黄枠で表示
"""
import argparse
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # リポジトリ直下を import 対象にする
from methods.hf.hf_detect import block_dct
from common.jpeg_params import save_jpeg


def luma_qtable(quality: int) -> np.ndarray:
    """同じエンコーダ(Pillow)で quality を指定したときの輝度量子化テーブル(8x8)。"""
    buf = io.BytesIO()
    save_jpeg(Image.new("RGB", (8, 8)), buf, quality=quality)
    return np.array(Image.open(buf).quantization[0], dtype=np.float64).reshape(8, 8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--quality", type=int, required=True, help="AIに渡したJPEGの quality")
    ap.add_argument("--max-freq", type=int, default=4, help="1 <= u+v <= この値 の係数を使う")
    ap.add_argument("--threshold", type=float, default=0.08, help="格子からの平均距離(0〜0.5)の閾値")
    ap.add_argument("--smooth", type=int, default=3, help="スコアを平均するブロック範囲(1で無効)")
    ap.add_argument("--gt", type=Path, help="正解マスク(diff.py の diff_mask.png)。あれば精度を表示")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "latest")
    args = ap.parse_args()

    img = Image.open(args.image)
    y = np.asarray(img.convert("YCbCr"), dtype=np.float64)[..., 0] - 128  # JPEG内部と同じY
    q = luma_qtable(args.quality)

    coef = block_dct(y)
    ratio = coef / q
    dist = np.abs(ratio - np.round(ratio))  # 0=格子上, 0.5=格子の真ん中
    u, v = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    sel = (u + v >= 1) & (u + v <= args.max_freq)
    score = dist[..., sel].mean(axis=-1)  # (H/8, W/8)
    if args.smooth > 1:
        score = ndimage.uniform_filter(score, size=args.smooth)

    mask = score > args.threshold
    mask = ndimage.binary_opening(mask)
    mask = ndimage.binary_closing(mask, iterations=2)

    print(f"画像              : {args.image} {img.size[0]}x{img.size[1]}")
    print(f"想定した入力      : quality {args.quality} (輝度Q平均 {q.mean():.1f})")
    print(f"格子ずれスコア    : 中央値 {np.median(score):.3f} / 95% {np.percentile(score, 95):.3f} / 最大 {score.max():.3f}  (一様乱数なら 0.25)")
    print(f"疑わしいブロック  : {mask.sum()} / {mask.size} ({mask.mean():.2%})")

    bh, bw = score.shape
    if args.gt:
        gt = np.asarray(Image.open(args.gt).convert("L"))[: bh * 8, : bw * 8] > 0
        gt_b = gt.reshape(bh, 8, bw, 8).mean(axis=(1, 3)) > 0.3
        tp, fp, fn = (mask & gt_b).sum(), (mask & ~gt_b).sum(), (~mask & gt_b).sum()
        print(f"正解との比較      : precision {tp / max(tp + fp, 1):.2%} / recall {tp / max(tp + fn, 1):.2%} / IoU {tp / max(tp + fp + fn, 1):.2%}")

    args.out.mkdir(parents=True, exist_ok=True)
    heat = (np.clip(score / 0.25, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(heat).resize((bw * 8, bh * 8), Image.NEAREST).save(args.out / "qgrid_heatmap.png")
    Image.fromarray((mask * 255).astype(np.uint8)).resize((bw * 8, bh * 8), Image.NEAREST).save(args.out / "qgrid_mask.png")

    rgb = np.asarray(img.convert("RGB"))
    overlay = rgb[: bh * 8, : bw * 8].copy()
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
    overlay_img.save(args.out / "qgrid_overlay.png")
    print(f"出力先            : {args.out}/")


if __name__ == "__main__":
    main()
