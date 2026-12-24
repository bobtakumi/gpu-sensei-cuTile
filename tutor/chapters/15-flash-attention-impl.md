# 第 15 章 FlashAttention-2 実装

- 本文: `book/15-flash-attention-impl.md`（Web: https://zenn.dev/bobtk/books/gpu-sensei-cutile-python/viewer/flash-attention-impl ）

## 節

- 15.1 ブロックへのタイルの割り当てとグリッド
- 15.2 カーネルの実装
	- 15.2.1 カーネルの起動
	- 15.2.2 カーネルの引数とループの前の準備
	- 15.2.3 K・Vのタイルの読み込みとマスク
	- 15.2.4 オンラインSoftmaxの更新
	- 15.2.5 出力の正規化と書き出し
	- 15.2.6 SDPAとの突き合わせ
- 15.3 DRAMへのリクエスト量と推論でのprefillの時間
	- 15.3.1 カーネル単体のDRAMへのリクエスト量と時間
	- 15.3.2 推論でのprefillの時間
	- 15.3.3 prefillのカーネル時間の内訳
- 参考文献

## この章で説明する用語

- FlashAttention-2（15.1 ブロックへのタイルの割り当てとグリッド）

## 図

- 図15.1 Q・K・Vのタイル分割と、QKᵀでできるSのタイルの位置（15.1 ブロックへのタイルの割り当てとグリッド）
- 図15.2 ブロックの数とSMの数（左: ヘッドごとに1ブロック、右: Qのタイルごとに1ブロック）（15.1 ブロックへのタイルの割り当てとグリッド）
- 図15.3 グリッドの番号と、ブロックが計算するQのヘッドとタイルの対応（15.1 ブロックへのタイルの割り当てとグリッド）
- 図15.4 番号(2, 5)のブロックが読み書きするデータと計算の流れのイメージ（因果マスクあり）（15.2 カーネルの実装）
- 図15.5 ループの前に読み込むQのタイルと、初期値を入れる3つのタイル（15.2.2 カーネルの引数とループの前の準備）
- 図15.6 KとVのタイル1組の読み込みと、sのマスク（15.2.3 K・Vのタイルの読み込みとマスク）
- 図15.7 ループの1周でのオンラインSoftmaxの更新（15.2.4 オンラインSoftmaxの更新）
- 図15.8 総和での割り算と、出力のタイルの書き出し（15.2.5 出力の正規化と書き出し）
- 図15.9 ナイーブな実装とFlashAttention-2のprefill 1回のカーネル時間の内訳（4,096トークンのプロンプト）（15.3.3 prefillのカーネル時間の内訳）

## 番号つきの枠

| 枠 | 見出し | 掲載コード |
|---|---|---|
| 15.2-1 | 倍率と出力の配列と因果マスクの有無を用意し、fa2_kernelを起動する | `chapters/part4/15-flash-attention-impl/code/cutile_fa2_attn.py` |
| 15.2-2 | カーネルの引数 | `chapters/part4/15-flash-attention-impl/code/cutile_fa2_attn.py` |
| 15.2-3 | ループの前の準備 | `chapters/part4/15-flash-attention-impl/code/cutile_fa2_attn.py` |
| 15.2-4 | ループの先頭: Kのトークン番号の計算とK・Vタイルのロード | `chapters/part4/15-flash-attention-impl/code/cutile_fa2_attn.py` |
| 15.2-5 | S = Q Kᵀとマスク | `chapters/part4/15-flash-attention-impl/code/cutile_fa2_attn.py` |
| 15.2-6 | オンラインSoftmaxの更新 | `chapters/part4/15-flash-attention-impl/code/cutile_fa2_attn.py` |
| 15.2-7 | 出力の正規化と書き出し | `chapters/part4/15-flash-attention-impl/code/cutile_fa2_attn.py` |
| 15.3-1 | 入力を作り、ncuに測らせるAttentionを1回呼ぶ | `chapters/part4/15-flash-attention-impl/code/fa2_attention_once.py` |

## コマンドと出力例

出力例はDGX Sparkのものです。時間や速さの値は環境で変わります。

### 15.2.6 SDPAとの突き合わせ

```bash
cd ~/gpu-sensei-cuTile/chapters/part4/15-flash-attention-impl/code
python cutile_fa2_attn.py
```

### 15.3.1 カーネル単体のDRAMへのリクエスト量と時間

```bash
cd ~/gpu-sensei-cuTile/chapters/part4/15-flash-attention-impl/code
ncu --section-folder sections --section BookValues python fa2_attention_once.py
```

### 15.3.2 推論でのprefillの時間

```bash
cd ~/gpu-sensei-cuTile
python mini-infer/bench_speed.py
```

### 15.3.3 prefillのカーネル時間の内訳

```bash
python mini-infer/profile_step.py prefill
```
