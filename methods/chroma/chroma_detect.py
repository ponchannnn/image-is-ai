"""色(Cb/Cr)の細かい変化が局所的に残っている領域を探す。

考え方: JPEGは明るさより色を強く間引く(4:2:0 + 粗い量子化)。低品質JPEGを経た部分は
        色の細かい変化がほぼ消え、まだら状の平坦な色になる。後から描かれた部分には
        色の細かい変化が残る。AIが明るさの質感を描き直しても、色のまだらは
        真似したまま残ることがあるので、明るさより差が出やすいと期待できる。

8x8グリッドに依存しないよう、DCTではなく「元の色 − ぼかした色」の残差で高周波を測る。
(リサイズされた画像でもそのまま使える)

使い方: python chroma_detect.py images/dst.png [--channel chroma|luma] [--gt 正解マスク.png]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # リポジトリ直下を import 対象にする
from common.forensics_common import block_mean, evaluate, robust_mask, save_results


def highpass_energy(ch: np.ndarray, sigma: float, b: int) -> np.ndarray:
    residual = ch - ndimage.gaussian_filter(ch, sigma)
    return np.log10(1 + block_mean(residual**2, b))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--channel", choices=["chroma", "luma"], default="chroma", help="luma は比較用")
    ap.add_argument("--sigma", type=float, default=1.5, help="高周波を取り出すぼかしの強さ")
    ap.add_argument("--block", type=int, default=16, help="集計ブロックの大きさ(px)")
    ap.add_argument("--z", type=float, default=3.0, help="中央値から何σ外れたら疑わしいとするか")
    ap.add_argument("--gt", type=Path, help="正解マスク(採点用)")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "latest")
    args = ap.parse_args()

    img = Image.open(args.image).convert("RGB")
    ycc = np.asarray(img.convert("YCbCr"), dtype=np.float64)
    if args.channel == "chroma":
        score = highpass_energy(ycc[..., 1], args.sigma, args.block) + highpass_energy(ycc[..., 2], args.sigma, args.block)
    else:
        score = highpass_energy(ycc[..., 0], args.sigma, args.block)
    mask = robust_mask(score, args.z)

    print(f"画像              : {args.image} {img.size[0]}x{img.size[1]}  チャンネル={args.channel}")
    print(f"高周波エネルギー  : 中央値 {np.median(score):.3f} / 95% {np.percentile(score, 95):.3f} / 最大 {score.max():.3f}")
    if args.gt:
        evaluate(score, mask, args.gt, args.block, img.size)
    save_results(np.asarray(img), score, mask, args.block, args.out, args.channel)


if __name__ == "__main__":
    main()
