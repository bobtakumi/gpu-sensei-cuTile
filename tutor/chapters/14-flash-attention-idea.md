# 第 14 章 FlashAttention のアイデア

- 本文: `book/14-flash-attention-idea.md`（Web: https://zenn.dev/bobtk/books/gpu-sensei-cutile-python/viewer/flash-attention-idea ）

## 節

- 14.1 Attentionの分割処理
- 14.2 オンラインSoftmax
	- 14.2.1 softmaxが行全体を必要とする理由
	- 14.2.2 総和で割る前の値
	- 14.2.3 タイルごとの更新
	- 14.2.4 タイルに分けても結果が同じになる理由
- 14.3 NumPyによる実装
- 14.4 タイリングによる計算の流れ
	- 14.4.1 タイルの数と大きさ
	- 14.4.2 因果マスクで計算を省けるタイル
- 14.5 DRAMへのリクエスト量
- 参考文献

## この章で説明する用語

- FlashAttention（）
- 部分Softmax（14.2.2 総和で割る前の値）
- オンラインSoftmax（online softmax）（14.2.4 タイルに分けても結果が同じになる理由）

## 図

- 図14.1 1つのブロックが読み書きするデータと計算の流れのイメージ（因果マスクなし）（14.4 タイリングによる計算の流れ）
- 図14.2 因果マスクを掛けたときに計算するタイルと省けるタイルの配置（14.4.2 因果マスクで計算を省けるタイル）
- 図14.3 ナイーブな実装とFlashAttentionのDRAMへのリクエスト量（14.5 DRAMへのリクエスト量）

## 番号つきの枠

| 枠 | 見出し | 掲載コード |
|---|---|---|
| 14.3-1 | タイルごとに更新する変数を初期化する | `chapters/part4/14-flash-attention-idea/code/online_softmax.py` |
| 14.3-2 | タイルごとに最大値・総和・出力を更新し、最後に総和で割る | `chapters/part4/14-flash-attention-idea/code/online_softmax.py` |

## コマンドと出力例

出力例はDGX Sparkのものです。時間や速さの値は環境で変わります。

### 14.3 NumPyによる実装

```bash
cd ~/gpu-sensei-cuTile/chapters/part4/14-flash-attention-idea/code
python online_softmax.py
```
