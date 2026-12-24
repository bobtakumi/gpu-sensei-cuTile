# 第 12 章 ナイーブな Attention の実装

- 本文: `book/12-mini-infer-naive.md`（Web: https://zenn.dev/bobtk/books/gpu-sensei-cutile-python/viewer/mini-infer-naive ）

## 節

- 12.1 Attentionの処理の流れ
- 12.2 自作Attentionの差し込み口
- 12.3 ナイーブなAttentionのカーネル
	- 12.3.1 カーネルに渡す配列の準備
	- 12.3.2 カーネル起動1（S = QKᵀ）
	- 12.3.3 カーネル起動2（倍率と因果マスク）
	- 12.3.4 カーネル起動3（P = softmax(S′)）
	- 12.3.5 カーネル起動4（Out = PV）
- 12.4 単体でのSDPAとの突き合わせ
- 12.5 差し替え後のカーネルの記録と速さ

## 図

- 図12.1 ナイーブなAttentionの4回のカーネル起動と、グローバルメモリの読み書き（12.1 Attentionの処理の流れ）
- 図12.2 モデルの読み込み時の呼び出し（forwardの登録）（12.2 自作Attentionの差し込み口）
- 図12.3 推論の実行時の呼び出し（prefillとdecode）（12.2 自作Attentionの差し込み口）
- 図12.4 同じK・Vを共有する4本のQを縦に並べる配置（12.3.1 カーネルに渡す配列の準備）
- 図12.5 縦に並べたQとKᵀのタイル割り（12.3.2 カーネル起動1（S = QKᵀ））
- 図12.6 カーネル起動1（S = QKᵀ）のグリッドとct.bid()の割り当て（12.3.2 カーネル起動1（S = QKᵀ））
- 図12.7 カーネル起動1（S = QKᵀ）のグリッドと、読む配列・書く配列（12.3.2 カーネル起動1（S = QKᵀ））
- 図12.8 カーネル起動2（倍率と因果マスク）のグリッドと、読む配列・書く配列（12.3.3 カーネル起動2（倍率と因果マスク））
- 図12.9 12.3-6のscale_mask_kernelのブロックが処理する端のタイル3枚（prefill）（12.3.3 カーネル起動2（倍率と因果マスク））
- 図12.10 12.3-6のscale_mask_kernelで1つのブロックが処理するタイル（decode）（12.3.3 カーネル起動2（倍率と因果マスク））
- 図12.11 カーネル起動3（P = softmax(S′)）のグリッドと、読む配列・書く配列（12.3.4 カーネル起動3（P = softmax(S′)））
- 図12.12 カーネル起動4（Out = PV）のグリッドと、読む配列・書く配列（12.3.5 カーネル起動4（Out = PV））
- 図12.13 3水準のプロンプト長でのprefillの実行時間とdecodeの生成速度（10組の中央値）（12.5 差し替え後のカーネルの記録と速さ）

## 番号つきの枠

| 枠 | 見出し | 掲載コード |
|---|---|---|
| 12.2-1 | モジュールを読み込み、forwardをTransformersに登録する | `mini-infer/engine.py` |
| 12.2-2 | attentionを呼び、軸を入れ替えて返す | `chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py` |
| 12.3-1 | モジュールとカーネルをimportし、定数の型を定義する | `chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py` |
| 12.3-2 | S・P・Outを確保し、Q・K・Vとともに行列積に渡すshapeにする | `chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py` |
| 12.3-3 | カーネル起動1: S = Q Kᵀ（batch_matmul_kernel） | `chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py` |
| 12.3-4 | 第6章のmatmul_kernelに、行列の枚数の軸を足した行列積 | `chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py` |
| 12.3-5 | カーネル起動2: Sに1/√dを掛けてマスクする | `chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py` |
| 12.3-6 | Sのタイルに1/√dを掛け、因果マスクの位置を −∞ にする | `chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py` |
| 12.3-7 | カーネル起動3: P = softmax(S′)（配列はS。第8章のsoftmax） | `chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py` |
| 12.3-8 | カーネル起動4: Out = P V（batch_matmul_kernel） | `chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py` |
| 12.4-1 | 単体の突き合わせ: モデルと同じshapeの乱数でSDPAと比べる | `chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py` |

## コマンドと出力例

出力例はDGX Sparkのものです。時間や速さの値は環境で変わります。

### 12.4 単体でのSDPAとの突き合わせ

```bash
cd ~/gpu-sensei-cuTile/chapters/part3/12-mini-infer-naive/code
python cutile_naive_attn.py
```

```
seq_len_q=  17 seq_len_kv=  17: PyTorchのSDPAと一致（許容誤差 atol=3 * 2**-6）
seq_len_q= 128 seq_len_kv= 128: PyTorchのSDPAと一致（許容誤差 atol=3 * 2**-6）
seq_len_q=4097 seq_len_kv=4097: PyTorchのSDPAと一致（許容誤差 atol=3 * 2**-6）
seq_len_q=   1 seq_len_kv=4097: PyTorchのSDPAと一致（許容誤差 atol=3 * 2**-6）
```

### 12.5 差し替え後のカーネルの記録と速さ

```bash
cd ~/gpu-sensei-cuTile
python mini-infer/bench_speed.py
```

```
Attention: cutile_naive_attn / prompt: 6 トークン
Run 1: prefill 0.0768 秒, decode 12.83 tokens/sec
Run 2: prefill 0.0777 秒, decode 12.88 tokens/sec
Run 3: prefill 0.0775 秒, decode 12.87 tokens/sec
広がるのは、

- 静かな湖と、
- 山々が連なる風景です。

この景色は、まるで絵画のように美しく、心が洗われるような感覚になります。
…
```

### 12.5 差し替え後のカーネルの記録と速さ

```bash
python mini-infer/profile_step.py decode
```
