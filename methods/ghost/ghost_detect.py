"""JPEG Ghost: 最終画像を同じ品質で再圧縮し、変化の大きさで加工領域を探す。

考え方: すでに quality q で圧縮された部分は、もう一度 q で圧縮してもほとんど変わらない。
        後から描かれた高品質な部分は、q で圧縮すると大きく崩れる。
        → 「再圧縮での変化が大きいブロック」= q を経ていない = 後から追加された疑い。

正規化: 平坦な壁はどの q でも変化が小さく、質感のある部分は大きいので、
        生の変化量だと「内容の違い」を拾ってしまう。そこでブロックごとに
        全 q での変化量の最小〜最大で 0〜1 に正規化する(Farid 2009)。
        無加工部分は q_in で谷(≈0)になり、追加部分は谷にならない。

使い方: python ghost_detect.py images/dst.png [--quality 5] [--gt 正解マスク.png]
        --quality を省略すると、画像全体の谷から入力品質を推定する。
"""
import argparse
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # リポジトリ直下を import 対象にする
from common.forensics_common import block_mean, evaluate, robust_mask, save_results

QUALITIES = list(range(2, 31, 1)) + list(range(35, 96, 5))


def recompress_diff(img: Image.Image, rgb: np.ndarray, q: int, b: int) -> np.ndarray:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q, subsampling=2)
    re = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float64)
    return block_mean(((rgb - re) ** 2).mean(axis=-1), b)


def estimate_quality(curves: dict[int, np.ndarray], tol: float = 0.005) -> int:
    """画像全体の正規化変化量が底(≈0)に達する最小の q を返す。

    q_in 以上ではどの q でも変化が小さくなるので、「底に着いた最初の q」が q_in の推定になる。
    高品質側(q>50)は何を入れても変化が小さいので候補から外す。
    """
    qs = [q for q in sorted(curves) if q <= 50]
    glob = {q: np.median(curves[q]) for q in qs}
    floor = min(glob.values())
    return next(q for q in qs if glob[q] <= floor + tol)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--quality", type=int, help="AIに渡したJPEGの quality(省略で推定)")
    ap.add_argument("--block", type=int, default=16, help="集計ブロックの大きさ(px)")
    ap.add_argument("--z", type=float, default=3.0, help="中央値から何σ外れたら疑わしいとするか")
    ap.add_argument("--min-score", type=float, default=0.05, help="これ以下の ghost スコアは疑わしいとしない")
    ap.add_argument("--gt", type=Path, help="正解マスク(採点用)")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "latest")
    args = ap.parse_args()

    img = Image.open(args.image).convert("RGB")
    rgb = np.asarray(img, dtype=np.float64)

    raw = {q: recompress_diff(img, rgb, q, args.block) for q in QUALITIES}
    stack = np.stack([raw[q] for q in QUALITIES])
    lo, hi = stack.min(axis=0), stack.max(axis=0)
    norm = {q: (raw[q] - lo) / (hi - lo + 1.0) for q in QUALITIES}  # +1 は平坦部のゼロ割り対策

    q_in = args.quality or estimate_quality(norm)
    score = norm[q_in]
    mask = robust_mask(score, args.z, min_value=args.min_score)

    print(f"画像              : {args.image} {img.size[0]}x{img.size[1]}")
    print(f"入力品質          : q{q_in} ({'指定' if args.quality else '画像全体の谷から推定'})")
    print("全体の谷(中央値)  : " + " ".join(f"q{q}:{np.median(norm[q]):.2f}" for q in QUALITIES if q <= 30 and q % 5 in (0, 2)))
    print(f"ghostスコア       : 中央値 {np.median(score):.3f} / 95% {np.percentile(score, 95):.3f} / 最大 {score.max():.3f}")
    if args.gt:
        evaluate(score, mask, args.gt, args.block, img.size)
    save_results(rgb, score, mask, args.block, args.out, "ghost")


if __name__ == "__main__":
    main()
