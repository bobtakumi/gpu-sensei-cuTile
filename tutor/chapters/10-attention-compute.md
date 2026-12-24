# 第 10 章 Attention の実装と推論の計算量

- 本文: `book/10-attention-compute.md`（Web: https://zenn.dev/bobtk/books/gpu-sensei-cutile-python/viewer/attention-compute ）

## 節

- 10.1 LLM-jp-4.1 8Bの諸元とデータの幅
- 10.2 KVキャッシュの大きさ
- 10.3 decodeの重みの転送と所要時間の下限
- 10.4 ナイーブな実装の3つのステップ
- 10.5 NumPyによる実装とSDPAとの突き合わせ
- 参考文献

## この章で説明する用語

- ナイーブな実装（10.4 ナイーブな実装の3つのステップ）

## 図

- 図10.1 LLM-jp-4.1 8Bの諸元を次トークンの予測の流れに当てはめた図（10.1 LLM-jp-4.1 8Bの諸元とデータの幅）
- 図10.2 GQAにおけるヘッドの分割と共有（10.1 LLM-jp-4.1 8Bの諸元とデータの幅）
- 図10.3 2回の行列積で和を取る軸とタイル分割（10.4 ナイーブな実装の3つのステップ）
- 図10.4 KとVを読む量の数え方（10.4 ナイーブな実装の3つのステップ）
- 図10.5 ナイーブな実装の3つのステップ（10.4 ナイーブな実装の3つのステップ）

## 番号つきの枠

| 枠 | 見出し | 掲載コード |
|---|---|---|
| 10.5-1 | 行ごとにsoftmaxを取る | `chapters/part3/10-attention-compute/code/attention_numpy.py` |
| 10.5-2 | 1トークンずつの3つの計算をQの行の数だけ繰り返す | `chapters/part3/10-attention-compute/code/attention_numpy.py` |
| 10.5-3 | 複数トークンをまとめた行列の式に因果マスクを足す | `chapters/part3/10-attention-compute/code/attention_numpy.py` |
| 10.5-4 | 1トークンずつの計算と行列の式を比べる | `chapters/part3/10-attention-compute/code/attention_numpy.py` |
| 10.5-5 | 行列の式とPyTorchのSDPAを比べる | `chapters/part3/10-attention-compute/code/attention_numpy.py` |
| 10.5-6 | GQAでQのヘッドごとに読むK/Vのヘッドを選ぶ | `chapters/part3/10-attention-compute/code/attention_gqa_numpy.py` |
| 10.5-7 | GQAと、enable_gqa=TrueのSDPAを比べる | `chapters/part3/10-attention-compute/code/attention_gqa_numpy.py` |

## コマンドと出力例

出力例はDGX Sparkのものです。時間や速さの値は環境で変わります。

### 10.5 NumPyによる実装とSDPAとの突き合わせ

```bash
cd ~/gpu-sensei-cuTile/chapters/part3/10-attention-compute/code
python attention_numpy.py
python attention_gqa_numpy.py
```

```
1トークンずつと行列の式: 最大絶対誤差 4.74e-07
行列の式とPyTorch SDPA: 最大絶対誤差 1.00e-06
GQAとPyTorch SDPA (enable_gqa=True): 最大絶対誤差 5.00e-07
```
