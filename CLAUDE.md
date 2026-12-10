# image_is_ai — AIによる画像加工箇所の検出研究

## 研究の目的
AI（Gemini、ChatGPT など）に写真の一部を加工させたとき、**最終画像だけを見て、どこが後から追加・変更されたかを判定できるか**を調べる。
例：部屋の写真に「ゴミ箱を追加して（他は一切変えないで）」と頼み、出力画像のどこにゴミ箱が追加されたかを、元画像なしで特定する。

## 基本の流れ
1. ユーザーが元画像（PNG）を用意する
2. **固定パラメータ（主に低品質）でJPEG化**して AI に渡す（`make_jpeg.py`）
3. AI に物体（ゴミ箱）を追加させ、出力を受け取る
4. **出力画像1枚だけ**で、加工された領域を推定する

## 中心となるアイデア
- AI に渡す画像を低品質JPEG（q5〜q20）にして、8×8ブロック内の高周波（細かい凹凸）を消しておく
- AI が新しく描いた部分は高品質で出力されるので、高周波や JPEG の痕跡がそこだけ違う
- → 最終画像の中で「一部分だけ性質が違う領域」を探せば、加工箇所がわかるはず

## 守るべきルール
- **判定は最終画像だけで行う。** 元画像やAIに渡したJPEGを判定の入力に使わない（位置合わせ・差分などもダメ）
- 使ってよい事前情報は「AIに渡したJPEGのパラメータ（quality など）」だけ。これは研究者が自分で決めた値なので既知とみなす
- 元画像との差分（`diff.py`）は**正解マスクを作って採点するためだけ**に使う
- 採点は AUC / precision / recall / IoU で行い、編集なしの対照画像で誤検出が出ないかも確認する

## 環境
- Windows 11、Python 3.13（Pillow 12、numpy、scipy、scikit-learn）。OpenCV は未導入
- Git Bash から日本語を出力すると文字化けするので `python -X utf8` で実行する
- JPEG の保存は `common/jpeg_params.py` 経由で行い、エンコーダとパラメータを固定する
- スクリプトはどのディレクトリからでも実行できる（各スクリプトがリポジトリ直下を import パスに追加する）

## フォルダ構成
手法ごとのフォルダに、スクリプトとその結果（`results/`）をまとめている。

```
common/                 共通モジュール
  jpeg_params.py          JPEG 固定パラメータと save_jpeg() / png_to_jpeg()
  forensics_common.py     検出スクリプト共通（閾値処理・結果画像の保存・採点）
tools/                  データを作る道具
  make_jpeg.py            PNG → AIに渡すJPEG（--quality 指定可）
  make_sample.py          合成画像（data/sample/）を作る
  simulate_hf.py          高周波手法の検証用合成画像（data/sim/）を作る
data/
  real/                   実験に使う実画像（AIの入出力）
  sim/, sample/           合成画像
groundtruth/            正解マスク作成（採点専用。判定には使わない）
  diff.py                 2枚の画素差分
  results/                正解マスクなど
methods/                検出手法（判定は最終画像だけで行う）
  hf/                     8×8ブロックDCTの高周波エネルギー
  qgrid/                  DCT係数が入力品質の量子化格子からどれだけずれているか
  ghost/                  JPEG Ghost：同じ品質で再圧縮したときの変化量（品質の自動推定つき）
  chroma/                 色（Cb/Cr）の高周波。グリッドに依存しない
    *_detect.py, README.md（手法の説明と結果）, results/<条件名>/
archive/chatgpt_alignment/  元画像で位置合わせした中間ファイル（ルール違反のため参考扱い）
```

- 結果を残すときは `--out methods/<手法>/results/<条件名>` を指定する。省略すると `results/latest/` に出力され、git には入らない

経緯と結果は `research.md` にまとめている。
