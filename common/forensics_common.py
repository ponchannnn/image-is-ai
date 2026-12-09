"""検出スクリプト共通の処理: ブロック集計、閾値処理、結果画像の保存、正解との採点。

判定に使うのは最終画像だけ。正解マスク(gt)は採点にだけ使う。
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def block_mean(x: np.ndarray, b: int) -> np.ndarray:
    """(H, W) → (H/b, W/b) のブロック平均。端の余りは捨てる。"""
    h, w = x.shape[0] // b * b, x.shape[1] // b * b
    return x[:h, :w].reshape(h // b, b, w // b, b).mean(axis=(1, 3))


def robust_mask(score: np.ndarray, z: float, min_value: float = -np.inf) -> np.ndarray:
    """画像内の中央値から大きく外れたブロックを抽出する(画像ごとに閾値を合わせるため)。

    min_value: スコアがほぼ一定の画像で、ごく小さな揺らぎが外れ値扱いされるのを防ぐ下限。
    """
    med = np.median(score)
    mad = np.median(np.abs(score - med)) * 1.4826 + 1e-9
    mask = ((score - med) / mad > z) & (score > min_value)
    mask = ndimage.binary_opening(mask)
    return ndimage.binary_closing(mask, iterations=2)


def save_results(rgb: np.ndarray, score: np.ndarray, mask: np.ndarray, b: int, out: Path, prefix: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    bh, bw = score.shape
    lo, hi = np.percentile(score, [1, 99.5])
    heat = (np.clip((score - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
    Image.fromarray(heat).resize((bw * b, bh * b), Image.NEAREST).save(out / f"{prefix}_heatmap.png")
    Image.fromarray((mask * 255).astype(np.uint8)).resize((bw * b, bh * b), Image.NEAREST).save(out / f"{prefix}_mask.png")

    overlay = rgb[: bh * b, : bw * b].astype(np.uint8).copy()
    px_mask = np.kron(mask, np.ones((b, b), dtype=bool))
    overlay[px_mask] = (0.4 * overlay[px_mask] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
    overlay_img = Image.fromarray(overlay)
    labels, n = ndimage.label(mask)
    if n:
        largest = np.argmax(ndimage.sum(mask, labels, range(1, n + 1))) + 1
        sl = ndimage.find_objects((labels == largest).astype(int))[0]
        box = (sl[1].start * b, sl[0].start * b, sl[1].stop * b - 1, sl[0].stop * b - 1)
        ImageDraw.Draw(overlay_img).rectangle(box, outline=(255, 255, 0), width=3)
        print(f"最大領域(bbox)    : x={box[0]}..{box[2]}, y={box[1]}..{box[3]}  (連結領域 {n} 個)")
    overlay_img.save(out / f"{prefix}_overlay.png")
    print(f"疑わしいブロック  : {mask.sum()} / {mask.size} ({mask.mean():.2%})")
    print(f"出力先            : {out}/")


def evaluate(score: np.ndarray, mask: np.ndarray, gt_path: Path, b: int, size: tuple[int, int]) -> None:
    """正解マスクとの比較(採点専用)。gt は画像サイズに合わせて拡大縮小する。"""
    from sklearn.metrics import roc_auc_score

    gt = Image.open(gt_path).convert("L").resize(size, Image.NEAREST)
    gt_b = block_mean(np.asarray(gt) > 0, b)[: score.shape[0], : score.shape[1]] > 0.5
    tp, fp, fn = (mask & gt_b).sum(), (mask & ~gt_b).sum(), (~mask & gt_b).sum()
    auc = roc_auc_score(gt_b.ravel(), score.ravel()) if 0 < gt_b.mean() < 1 else float("nan")
    print(f"[採点] AUC {auc:.3f} / precision {tp / max(tp + fp, 1):.2%} / recall {tp / max(tp + fn, 1):.2%} / IoU {tp / max(tp + fp + fn, 1):.2%}")
