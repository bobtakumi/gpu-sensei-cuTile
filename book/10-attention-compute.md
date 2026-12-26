# 第10章 Attentionの実装と推論の計算量

第9章で解説した次トークンの予測の流れに沿って、LLM-jp-4.2 8Bの諸元から推論で転送するデータの量を見積もり、Attentionを数式どおりに実装します。本章では、Attentionの実装と推論の計算量に関する以下のトピックを解説します。

- LLM-jp-4.2 8Bの諸元とデータの幅
- KVキャッシュの大きさ
- decodeの重みの転送と所要時間の下限
- ナイーブな実装の3つのステップ
- NumPyによる実装とSDPAとの突き合わせ

---

## 10.1 LLM-jp-4.2 8Bの諸元とデータの幅

推論で転送するデータの量（KVキャッシュの大きさや重みの転送量）は、層の数やヘッドの数などモデルの設定値（諸元）で決まります。本書で使うLLM-jp-4.2 8Bの諸元は次の表のとおりです。

| 項目 | 記号 | 設定値 |
|---|---|---:|
| 層の数 | $L$ | 32 |
| Qのヘッド数 | $H_q$ | 32 |
| K/Vのヘッド数 | $H_{kv}$ | 8 |
| ヘッド次元 | $d$ | 128 |
| 隠れ次元 | $d_{\mathrm{model}}$ | 4,096 |
| FFNの中間の次元 | $d_{\mathrm{ff}}$ | 14,336 |
| 語彙の数 | $n_{\mathrm{vocab}}$ | 196,608 |
| 重みのデータ型 | — | bfloat16 |
| 1要素のバイト数 | $b_e$ | 2 |

第9章の次トークンの予測の流れとAttentionの流れについて、表の値で各矢印を流れるデータの幅を図10.1に示します。

![図10.1 LLM-jp-4.2 8Bの諸元を次トークンの予測の流れに当てはめた図](images/10-attention-compute/attention-compute-model-dims.png)

隠れ次元 $d_{\mathrm{model}}$ と、Qのヘッド数 $\times$ ヘッド次元である $H_q d$ は、LLM-jp-4.2 8Bではどちらも4,096ですが、他のモデルでは必ずしも一致しません。重み行列 $W_Q$ の射影ではベクトルの要素数を $d_{\mathrm{model}}$ から $H_q d$ へ変え、重み行列 $W_O$ の射影では $H_q d$ から $d_{\mathrm{model}}$ へ戻します。FFNは、隠れ次元 $d_{\mathrm{model}}$ のベクトルに重み行列を掛けて中間の次元 $d_{\mathrm{ff}}$ へ広げる全結合層2本と、$d_{\mathrm{ff}}$ から $d_{\mathrm{model}}$ へ戻す全結合層1本を持ちます。

LLM-jp-4.2 8Bは、32本のQのヘッドに対して8本のK/Vのヘッドを持ち、1本のK/Vのヘッドを4本のQのヘッドで共有するGQAです。

Qのヘッド32本とK/Vのヘッド8本の対応、出力の連結、$W_O$ による射影の流れを図10.2に示します。

![図10.2 GQAにおけるヘッドの分割と共有](images/10-attention-compute/attention-compute-gqa.png)

Qのヘッド番号を $H_q / H_{kv}$（このモデルでは4）で割って切り捨てた値が、そのヘッドが読むK/Vのヘッド番号です。たとえばQのヘッド12〜15はK/Vのヘッド3、16〜19はヘッド4を読みます。

## 10.2 KVキャッシュの大きさ

層の数 $L$、K/Vのヘッド数 $H_{kv}$、ヘッド次元 $d$、1要素のバイト数 $b_e$ を用いると、1トークンあたりのKVキャッシュのデータ量 $M_{\mathrm{kv}}$ は式 (10.1) で求まります。

$$ M_{\mathrm{kv}} = 2\, L\, H_{kv}\, d\, b_e \tag{10.1} $$

式 (10.1) の先頭の2は、KとVの2種類を保持することを表しています。KVキャッシュの1要素も重みと同じbfloat16で保持するので、$b_e$ は2です。例として10.1節の表の値を代入すると、$2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ バイト（約131 KB）です。プロンプトが $N$ トークンのとき、decodeの $t$ ステップ目では系列長（列全体のトークン数）が $N + t$ になるため、系列全体のKVキャッシュのデータ量は $(N + t)\, M_{\mathrm{kv}}$ です。

もしこのモデルがGQAを採用しなかった場合を考えると、式 (10.1) のK/Vのヘッド数 $H_{kv}$ は32となり、1トークンあたりのKVキャッシュは4倍になります。GQAは、K/Vのヘッドを共有することでKVキャッシュのデータ量を4分の1に抑えています。

## 10.3 decodeの重みの転送と所要時間の下限

decodeでは重みの1要素（$b_e$ バイト）を1回の積和（2 FLOP）にしか使わないため、重みの演算強度は $2/b_e$ FLOP/Byteで、bfloat16（$b_e = 2$）では1 FLOP/Byteです。演算強度がこれだけ低いと、メモリ律速の領域に入ります。

KVキャッシュのK・Vの1要素は、そのK/Vのヘッドを共有する $H_q / H_{kv}$ 本のQのヘッドで1回ずつ積和に使われます。演算強度は $2(H_q / H_{kv}) / b_e$ FLOP/Byteで、bfloat16では $H_q / H_{kv}$ FLOP/Byteになります。例としてLLM-jp-4.2 8Bでは $H_q / H_{kv} = 4$ なので4 FLOP/Byteであり、decodeのKVキャッシュの転送もメモリ律速です。

メモリ律速なので、decodeの1ステップの所要時間の下限は、転送する重みのバイト数をメモリ帯域で割って見積もれます。まず、隠れ次元 $d_{\mathrm{model}}$、Qのヘッド数 $H_q$、K/Vのヘッド数 $H_{kv}$、ヘッド次元 $d$、FFNの中間の次元 $d_{\mathrm{ff}}$ を用いて、1層の重みの要素数 $P_{\mathrm{layer}}$ を式 (10.2) で求めます。正規化の重みは全体の要素数に比べて小さいため式に含めません。

$$ P_{\mathrm{layer}} = 2\, d_{\mathrm{model}} H_q d + 2\, d_{\mathrm{model}} H_{kv} d + 3\, d_{\mathrm{model}} d_{\mathrm{ff}} \tag{10.2} $$

式 (10.2) の各項の内訳は次のとおりです。

- 第1項: qと出力の射影に使う重み行列 $W_Q$・$W_O$ 2本の要素数
	- $d_{\mathrm{model}} \times H_q d + H_q d \times d_{\mathrm{model}}$
- 第2項: kとvの射影に使う重み行列 $W_K$・$W_V$ 2本の要素数
	- $d_{\mathrm{model}} \times H_{kv} d + d_{\mathrm{model}} \times H_{kv} d$
- 第3項: FFNの全結合層の重み3本の要素数で、隠れ次元から中間の次元へ広げる2本と隠れ次元へ戻す1本の合計
	- $d_{\mathrm{model}} \times d_{\mathrm{ff}} + d_{\mathrm{model}} \times d_{\mathrm{ff}} + d_{\mathrm{ff}} \times d_{\mathrm{model}}$

例として10.1節の表の値を代入すると、$2 \times 4{,}096 \times (32 \times 128) + 2 \times 4{,}096 \times (8 \times 128) + 3 \times 4{,}096 \times 14{,}336 = 218{,}103{,}808$ です。第1項が約15%、第2項が約4%、第3項が約81%で、1層の重みの大半はFFNの3本です。

層の数 $L$、1層の重みの要素数 $P_{\mathrm{layer}}$、隠れ次元 $d_{\mathrm{model}}$、語彙の数 $n_{\mathrm{vocab}}$、1要素のバイト数 $b_e$ を用いると、decodeで転送する重みのバイト数 $M_{\mathrm{w}}$ は式 (10.3) で求まります。

$$ M_{\mathrm{w}} = (L\, P_{\mathrm{layer}} + d_{\mathrm{model}}\, n_{\mathrm{vocab}})\, b_e \tag{10.3} $$

この $M_{\mathrm{w}}$ は、全 $L$ 層の重みと`lm_head`の重みを合わせた値です。式 (10.3) の第2項は`lm_head`の要素数であり、語彙すべてのロジットを計算するため`lm_head`の重み全体を転送します。一方、埋め込み層では入力されたトークンIDに対応する1行だけを読むため、式 (10.3) の転送量には含めません。例として式 (10.2) の結果と10.1節の表の値を代入すると、$(32 \times 218{,}103{,}808 + 4{,}096 \times 196{,}608) \times 2 \approx 15.6$ GBです。括弧の中の2つの項を比べると、第2項の`lm_head`の重みは、第1項の32層の重みの約1割で、小さいものの無視できる大きさではありません。

この転送量 $M_{\mathrm{w}}$ をDGX Spark（GB10）の公称メモリ帯域273 GB/s[1]で割ると、decodeの1ステップの所要時間の下限は $15.6\ \text{GB} \div 273\ \text{GB/s} \approx 57$ ms、生成速度の上限はその逆数で約18 tokens/secです。`lm_head`の転送は、この下限の約1割を占めます。この見積もりには重みだけの転送量を使っており、KVキャッシュの転送量は含んでいません。系列長が長くなるほどKVキャッシュの転送量も比例して増えるため、KVキャッシュを含めた1ステップの所要時間の下限はその分だけ長くなります。

## 10.4 ナイーブな実装の3つのステップ

Attentionの処理は、行列積 $Q K^{\top}$、行ごとの演算（$\sqrt{d}$ での除算・マスク・softmax）、行列積 $P V$ の順に進みます。このうち2回の行列積は、計算を小さなタイルに分割して効率的に進められる演算です。第6章の行列積と同じく、和を取る軸を小さなタイルに区切り、タイルごとの積をアキュムレータに累積します。そのため、1つのブロックが使うSMのレジスタや共有メモリに、和を取る軸の全要素を同時に置く必要がありません。

Attentionの2回の行列積それぞれで和を取る軸と、その軸を区切ったタイルの対応を図10.3に示します。

![図10.3 2回の行列積で和を取る軸とタイル分割](images/10-attention-compute/attention-compute-matmul-axes.png)

式 (8.1) の行ごとのsoftmaxを、行の長さ $T_k$ を書いて再掲します。

$$ \mathrm{softmax}(x)_j = \frac{\exp(x_j - m)}{\sum_{l=1}^{T_k} \exp(x_l - m)}, \quad m = \max_{1 \le l \le T_k} x_l \tag{8.1} $$

softmaxは異なる行どうしは独立ですが、最大値 $m$ と分母の総和はその行の $T_k$ 個の要素すべてを見ないと決まりません。したがって、Kのトークンの方向に小さなタイルで区切っても、タイル1枚の範囲内だけでsoftmaxの出力を確定させることはできません。

行の全要素が必要なことだけが問題であれば、第8章の融合softmaxのように、1行を1枚のタイルに収める方法が考えられます。たとえば $T_k$ が4,096でも、$S$ の1行はfloat32で16 KBであり、1つのSMの共有メモリ（100 KB、第8章）に収まります。このときQを1行ずつ処理すれば、1つのカーネルの中で $S$ の1行から $P$ の1行を求め、そのまま $V$ と掛けて出力の1行を書き出せます。したがって、$S$ も $P$ もグローバルメモリに書き出さずに、$Q K^{\top}$ から $P V$ までを1つのカーネルで計算できます。

ただし、Qを1行ずつ処理する形では、KとVをグローバルメモリから読む量が増えます。各ブロックで割り当てられたQの行を処理するたびに、ヘッド1本分のKとVを1回ずつ読み込むため、1行ずつ処理するとQの行数と同じ回数だけKとVを読み直します。そこで、Qを複数行ずつのタイルに分けて考えます。行をまとめるほどKとVを読み直す回数は減りますが、SMの中に置く $S$ は大きくなります。Qのタイルの行数ごとのKとVを読む量とSMの中に置く $S$ の大きさを見積もるため、次の記号を使います。

- $B_r$: Qのタイルの行数（1行ずつ処理する場合は $B_r = 1$）
- $b_e$: Q・K・Vと、グローバルメモリへ書き出す $S$ の1要素のバイト数で、10.1節の表と同じ値
- $|S|$: $S$ を重みと同じ型でグローバルメモリへ書き出したときの大きさを示し、$|S| = H_q T_q T_k b_e$

射影した直後のQはトークンごとに1行でヘッドが横に並びますが、Attentionはヘッドごとに分けて計算するため、タイルに分ける行はヘッド1本につき $T_q$ 行、$H_q$ 本で合わせて $H_q T_q$ 行になります。そのためタイルは $H_q T_q / B_r$ 枚になります。1つのブロックの処理ではヘッド1本分のKとV（KとVそれぞれ $T_k d\, b_e$ バイト）を読み込むため、KとVを読む量は次の数式で表せます。

$$ \frac{H_q T_q}{B_r} \times 2\,T_k\,d\,b_e = |S| \times \frac{2d}{B_r} \tag{10.4} $$

式 (10.4) の左辺のQのタイルの枚数と、タイル1枚ごとに読むKとVを図10.4に示します。

![図10.4 KとVを読む量の数え方](images/10-attention-compute/attention-compute-kv-reads.png)

1つのブロックは、Qのタイル1枚（$B_r$ 行）を処理し、図10.4の①〜③の順に計算します。Qのどの行も、Kのすべてのトークンとの内積を取り、Vのすべてのトークンの重みつき和を取るので、ブロックはKとVを $T_k$ 行すべて読みます。次のタイルを処理するブロックも同じKとVを読むため、タイルの枚数だけ読み直すことになります。タイル1枚分の $S$（$B_r$ 行 × $T_k$ 列）はブロックの中だけに置き、グローバルメモリには書き出しません。図の右の $S$ は、KとVを読む量を比べる基準として、書き出した場合の大きさを描いたものです。

タイル1枚分の $S$ は $B_r T_k$ 要素で、タイル1枚ごとに読むKとVの $2 T_k d$ 要素はその $2d/B_r$ 倍です。タイルの枚数 $H_q T_q / B_r$ を掛けた全体でも同じ比になるため、KとVを読む量は式 (10.4) の右辺のとおり $|S|$ の $2d/B_r$ 倍になります。

この倍率 $2d/B_r$ はヘッド数とバイト数によらず、ヘッド次元とQのタイルの行数だけで決まります。例として、LLM-jp-4.2 8Bの1層のAttention 1回分を見積もるため、10.1節の諸元に基づく次の値を式 (10.4) に代入します。

- $H_q = 32$
- $H_{kv} = 8$
- $d = 128$
- $b_e = 2$
- $T_q = T_k = 4{,}096$（系列長）

これらを代入すると $|S|$ は約1.1 GBになり、1行ずつ（$B_r = 1$）では $|S|$ の256倍を読みます。書き出す前の $S$ はfloat32なので、SMの中に置く $S$ は $B_r \times T_k \times 4$ バイトです。

次の表の「KとVを読む量」は、数式 (10.4) で求めたDRAMへのリクエスト量（第7章）です。数式 (10.4) の値は、同じKとVを読み直した延べの量にあたります。KとVそのもの（$2 H_{kv} T_k d\, b_e$ バイト）は約17 MBでL2キャッシュ（約25 MB、第8章）に収まるため、この量はDRAMとの実転送量ではありません。ただし、L2キャッシュに収まっていても、L2キャッシュからSMへの転送は読むたびに起きるため、このリクエスト量は減りません。

$B_r$ を変えたときの、SMの中に置く $S$ と、KとVを読む量は次のとおりです。

| Qのタイルの行数 $B_r$ | SMの中に置くS | KとVを読む量 |
|---:|---:|---:|
| 1 | 16 KB | 270 GB |
| 4 | 66 KB | 69 GB |
| 16 | 260 KB | 17 GB |
| 64 | 1 MB | 4.3 GB |

表の4つの行数のうち、$S$ が共有メモリの100 KBより小さいのは4行までで、そのときKとVを読む量は64行の16倍です。64行（第8章で測った64 $\times$ 64のタイルの行数）では $S$ は1 MBになり、1つのSMの共有メモリとレジスタ（65,536本、1本32ビット）を合わせても収まりません。

第9章の式 (9.1) を数式のとおりに計算する実装では、$S$ と $P$ をSMの中に置かず、行列の全体をグローバルメモリへ書き出して次のステップで読み戻します。$S$ と $P$ はどちらも $T_q \times T_k$ の行列です。この実装では、Attentionの処理は次の3つのステップに分かれます。

1. ステップ1（$Q K^{\top}$ の行列積）: スコア行列 $S$ 全体をグローバルメモリへ書き出す
2. ステップ2（$\sqrt{d}$ での除算・マスク・softmax）: $S$ を読み戻して $S'$（第9章）を求め、softmaxを実行し、確率行列 $P$ を再びグローバルメモリへ書き出す
3. ステップ3（$P V$ の行列積）: $P$ をもう一度読み出して $V$ との行列積を計算する

本書では、ステップのあいだで中間データの $S$ と $P$ をグローバルメモリへ書き出して読み戻す率直な実装を**ナイーブな実装**と呼ぶことにします。

チップの中で行う3つのステップと、チップの外のグローバルメモリに対する $S$ と $P$ の読み書きの流れを図10.5に示します。

![図10.5 ナイーブな実装の3つのステップ](images/10-attention-compute/attention-compute-three-stages.png)

ナイーブな実装は $S$ と $P$ をグローバルメモリへ書き出して読み戻します。第9章で示したように $S$ と $P$ はどちらも $T_q \times T_k$ であるため、prefill（$T_q = T_k$）では要素数が系列長の2乗に比例し、decode（$T_q = 1$）では系列長に比例します。

## 10.5 NumPyによる実装とSDPAとの突き合わせ

PyTorchには、既製のAttentionの関数として `torch.nn.functional.scaled_dot_product_attention`（Scaled Dot-Product Attention、以下SDPA）が用意されています。Transformersは、LLM-jp-4.2 8BのAttentionをこの関数で計算します。

第9章のAttentionの計算（トークン1つの計算・行列の式・GQA）をNumPyで実装し、2本のスクリプト（`attention_numpy.py` と `attention_gqa_numpy.py`）でSDPAと答えが一致することを確かめます。これらのスクリプトは、第3章で作った仮想環境 `.gpu-ai` を使い、GPUは使いません。NumPyは、第3章で追加したTransformersと一緒に入っています。

SDPAは、全ヘッドをまとめたテンソルを `(B, H, T, D)` という4つの軸を並べたshapeで受け取ります。

- B: バッチサイズ（同時に処理する入力の数）
- H: ヘッド数
- T: トークン数（第9章の $T_q$・$T_k$）
- D: ヘッド次元（数式の $d$）

本書では入力を1組ずつ処理するので、Bは1です。prefill（$N$ トークン）でAttentionに入るテンソルのshapeは、Qが `(1, 32, N, 128)`、KとVが `(1, 8, N, 128)` です。QとK・Vのようにヘッド数の違うテンソルをそのままSDPAに渡すときは、引数 `enable_gqa=True` を指定します。Qのヘッド4本ごとにK/Vのヘッド1本を対応させる処理は、SDPAが行います。

```python:chapters/part3/10-attention-compute/code/attention_numpy.py
import numpy as np
import torch
import torch.nn.functional as F

# LLM-jp-4.2 8Bの諸元（10.1節）
HEAD_DIM = 128
```

```python:chapters/part3/10-attention-compute/code/attention_numpy.py
def softmax_rows(s):
    """式 (8.1) のとおり、最後の軸で行ごとにsoftmaxを取った配列を返す。

    s: 入力配列、shapeは [n] か [T_q, T_k]
    戻り値: sと同じshapeの配列
    """
    # 10.5-1 行ごとにsoftmaxを取る

    # 行ごとの最大値
    m = np.max(s, axis=-1, keepdims=True)
    exp_s = np.exp(s - m)
    # 行ごとの分母（expの合計値）
    row_sum = np.sum(exp_s, axis=-1, keepdims=True)
    return exp_s / row_sum
```

`axis=-1` は配列の最後の軸（行の中に並ぶキーの軸）を指す指定で、2次元の $S$ でも1次元のスコア（軸が1本だけ）でも同じ書き方で行ごとに計算できます。`keepdims=True` は、最大値や合計を取って縮めた軸を長さ1で残す指定です。たとえば配列のshapeが `[T_q, T_k]` なら最大値を取った結果は `[T_q, 1]` になり、`[T_q, T_k]` から行ごとに引いたり割ったりできます。

```python:chapters/part3/10-attention-compute/code/attention_numpy.py
def attention_token_by_token(Q, K, V):
    """QとKの行数が同じとき（prefill）のAttentionの出力を1トークンずつ計算して返す。

    Q・K・V: shapeは [トークン, ヘッド次元]
    戻り値: 出力配列、shapeは [トークン, ヘッド次元]
    """
    # 10.5-2 1トークンずつの3つの計算をQの行の数だけ繰り返す

    _, head_dim = Q.shape
    outputs = []
    # i番目のトークンのクエリ
    for i, q in enumerate(Q):
        # 自分自身とそれより前のトークンのk・vを取り出す
        K_past = K[: i + 1]
        V_past = V[: i + 1]
        # 1. qとKの内積でスコアを出す（√dで割る）
        scores = (q @ K_past.T) / np.sqrt(head_dim)
        # 2. スコアをsoftmaxで、合計すると1になる重みにする
        weights = softmax_rows(scores)
        # 3. vの重みつき和
        outputs.append(weights @ V_past)
    return np.array(outputs)
```

`K[: i + 1]` と `V[: i + 1]` で $i$ 番目のトークン自身とそれより前のトークンだけを取り出すことで、因果マスクを足したのと同じ計算になります。

```python:chapters/part3/10-attention-compute/code/attention_numpy.py
def attention_causal(Q, K, V):
    """QとKの行数が同じとき（prefill）のAttentionの出力を返す。

    Q・K・V: shapeは [トークン, ヘッド次元]
    戻り値: Qと同じshape
    """
    # 10.5-3 複数トークンをまとめた行列の式に因果マスクを足す

    seq_len, head_dim = Q.shape
    # スコア行列S（√dで割る前）
    S = Q @ K.T
    # 未来の位置（対角より右上）を -inf にするマスク
    mask = np.triu(np.full((seq_len, seq_len), -np.inf), k=1)
    # Sを√dで割って因果マスクを足し、行ごとのsoftmaxで確率行列Pにする
    P = softmax_rows(S / np.sqrt(head_dim) + mask)
    return P @ V
```

因果マスクを作るNumPyの関数の働きは次のとおりです。

- `np.full` は、全要素を $-\infty$ にした正方行列（行数と列数がともに `seq_len`）を作ります
- `np.triu(…, k=1)` は、対角線より1つ右から右上の三角だけを残す指定で、対角線（自分自身）とその左下は0になります

`attention_numpy.py` の `main` では、乱数で作った2次元のQ・K・Vを使って次の2つを比較します。

- 1トークンずつの計算と行列の式
- 行列の式とPyTorchのSDPA

```python:chapters/part3/10-attention-compute/code/attention_numpy.py
def main():
    # Q・K・Vの乱数を毎回同じ値にする
    np.random.seed(42)
    seq_len = 64
    # randnはfloat64を返すので、float32に変換する
    Q = np.random.randn(seq_len, HEAD_DIM).astype(np.float32)
    K = np.random.randn(seq_len, HEAD_DIM).astype(np.float32)
    V = np.random.randn(seq_len, HEAD_DIM).astype(np.float32)
    # PyTorchのtorch.testing.assert_closeのfloat32既定と同じ（NumPy既定atol=0）
    atol = 1e-5

    # 10.5-4 1トークンずつの計算と行列の式を比べる
    expected = attention_causal(Q, K, V)
    actual = attention_token_by_token(Q, K, V)
    max_diff = np.max(np.abs(actual - expected))
    print(f"1トークンずつと行列の式: 最大絶対誤差 {max_diff:.2e}")
    np.testing.assert_allclose(actual, expected, atol=atol)

    # 10.5-5 行列の式とPyTorchのSDPAを比べる
    sdpa_output = F.scaled_dot_product_attention(
        torch.from_numpy(Q), torch.from_numpy(K), torch.from_numpy(V),
        is_causal=True, scale=1 / np.sqrt(HEAD_DIM)
    ).numpy()
    max_diff = np.max(np.abs(expected - sdpa_output))
    print(f"行列の式とPyTorch SDPA: 最大絶対誤差 {max_diff:.2e}")
    np.testing.assert_allclose(expected, sdpa_output, atol=atol)
```

関数と引数の働きは次のとおりです。

- `np.random.seed` は乱数の種を固定します
- `torch.from_numpy` はNumPyの配列をPyTorchのテンソルに変換します
- 末尾の `.numpy()` はSDPAから返ったテンソルをNumPyの配列に戻します
- `F.scaled_dot_product_attention` は、`(B, H, T, D)` の先頭の軸が無い2次元・3次元のテンソルもそのまま受け取るため、Q・K・Vは軸を足さずに渡します
- `scale` は内積に掛ける倍率で、第9章の式 (9.1) の $1/\sqrt{d}$ を渡します
- `is_causal=True` は、SDPAの中で因果マスクを足す指定です
- `np.testing.assert_allclose` は、差が許容誤差を超える要素があると `AssertionError` で止まります

次に、GQAの計算を確かめるスクリプト `attention_gqa_numpy.py` では、`attention_numpy.py` から `attention_causal` を読み込み、GQAの計算と `enable_gqa=True` を指定したSDPAを比べます。

```python:chapters/part3/10-attention-compute/code/attention_gqa_numpy.py
def attention_gqa(Q, K, V):
    """GQAの出力を返す。

    Q: shapeは [Qのヘッド数, トークン, ヘッド次元]
    K・V: shapeは [K/Vのヘッド数, トークン, ヘッド次元]
    戻り値: Qと同じshape
    """
    # 10.5-6 GQAでQのヘッドごとに読むK/Vのヘッドを選ぶ

    num_q_heads, _, _ = Q.shape
    num_kv_heads, _, _ = K.shape
    # 1本のK/Vのヘッドを共有するQのヘッドの数（LLM-jp-4.2 8Bでは4本）
    query_group_size = num_q_heads // num_kv_heads
    outputs = []
    for head_q_idx in range(num_q_heads):
        # 切り捨ての割り算 // で、連続する query_group_size 本のQのヘッドが
        # 同じK/Vのヘッドを読む（Qのヘッド0〜3番はK/Vのヘッド0番、4〜7番は1番）
        head_kv_idx = head_q_idx // query_group_size
        outputs.append(attention_causal(
            Q[head_q_idx], K[head_kv_idx], V[head_kv_idx]
        ))
    return np.array(outputs)
```

`attention_gqa_numpy.py` の `main` では、ヘッドの軸を足した3次元のshapeでQ・K・Vを作ります。

```python:chapters/part3/10-attention-compute/code/attention_gqa_numpy.py
def main():
    # Q・K・Vの乱数を毎回同じ値にする
    np.random.seed(42)
    seq_len = 64
    # randnはfloat64を返すので、float32に変換する
    Q = np.random.randn(NUM_Q_HEADS, seq_len, HEAD_DIM).astype(np.float32)
    K = np.random.randn(NUM_KV_HEADS, seq_len, HEAD_DIM).astype(np.float32)
    V = np.random.randn(NUM_KV_HEADS, seq_len, HEAD_DIM).astype(np.float32)
    # PyTorchのtorch.testing.assert_closeのfloat32既定と同じ（NumPy既定atol=0）
    atol = 1e-5

    # 10.5-7 GQAと、enable_gqa=TrueのSDPAを比べる
    actual = attention_gqa(Q, K, V)
    sdpa_output = F.scaled_dot_product_attention(
        torch.from_numpy(Q), torch.from_numpy(K), torch.from_numpy(V),
        is_causal=True, enable_gqa=True, scale=1 / np.sqrt(HEAD_DIM)
    ).numpy()
    max_diff = np.max(np.abs(actual - sdpa_output))
    print(
        "GQAとPyTorch SDPA (enable_gqa=True): "
        f"最大絶対誤差 {max_diff:.2e}"
    )
    np.testing.assert_allclose(actual, sdpa_output, atol=atol)
```

スクリプト `attention_numpy.py` の全文は次の折りたたみにあります。

:::details chapters/part3/10-attention-compute/code/attention_numpy.pyの全体
```python:chapters/part3/10-attention-compute/code/attention_numpy.py
"""NumPyで書いたAttentionを、
PyTorchのSDPA（既製のAttentionの関数）と突き合わせる。"""

import numpy as np
import torch
import torch.nn.functional as F

# LLM-jp-4.2 8Bの諸元（10.1節）
HEAD_DIM = 128

def softmax_rows(s):
    """式 (8.1) のとおり、最後の軸で行ごとにsoftmaxを取った配列を返す。

    s: 入力配列、shapeは [n] か [T_q, T_k]
    戻り値: sと同じshapeの配列
    """
    # 10.5-1 行ごとにsoftmaxを取る

    # 行ごとの最大値
    m = np.max(s, axis=-1, keepdims=True)
    exp_s = np.exp(s - m)
    # 行ごとの分母（expの合計値）
    row_sum = np.sum(exp_s, axis=-1, keepdims=True)
    return exp_s / row_sum

def attention_token_by_token(Q, K, V):
    """QとKの行数が同じとき（prefill）のAttentionの出力を1トークンずつ計算して返す。

    Q・K・V: shapeは [トークン, ヘッド次元]
    戻り値: 出力配列、shapeは [トークン, ヘッド次元]
    """
    # 10.5-2 1トークンずつの3つの計算をQの行の数だけ繰り返す

    _, head_dim = Q.shape
    outputs = []
    # i番目のトークンのクエリ
    for i, q in enumerate(Q):
        # 自分自身とそれより前のトークンのk・vを取り出す
        K_past = K[: i + 1]
        V_past = V[: i + 1]
        # 1. qとKの内積でスコアを出す（√dで割る）
        scores = (q @ K_past.T) / np.sqrt(head_dim)
        # 2. スコアをsoftmaxで、合計すると1になる重みにする
        weights = softmax_rows(scores)
        # 3. vの重みつき和
        outputs.append(weights @ V_past)
    return np.array(outputs)

def attention_causal(Q, K, V):
    """QとKの行数が同じとき（prefill）のAttentionの出力を返す。

    Q・K・V: shapeは [トークン, ヘッド次元]
    戻り値: Qと同じshape
    """
    # 10.5-3 複数トークンをまとめた行列の式に因果マスクを足す

    seq_len, head_dim = Q.shape
    # スコア行列S（√dで割る前）
    S = Q @ K.T
    # 未来の位置（対角より右上）を -inf にするマスク
    mask = np.triu(np.full((seq_len, seq_len), -np.inf), k=1)
    # Sを√dで割って因果マスクを足し、行ごとのsoftmaxで確率行列Pにする
    P = softmax_rows(S / np.sqrt(head_dim) + mask)
    return P @ V

def main():
    # Q・K・Vの乱数を毎回同じ値にする
    np.random.seed(42)
    seq_len = 64
    # randnはfloat64を返すので、float32に変換する
    Q = np.random.randn(seq_len, HEAD_DIM).astype(np.float32)
    K = np.random.randn(seq_len, HEAD_DIM).astype(np.float32)
    V = np.random.randn(seq_len, HEAD_DIM).astype(np.float32)
    # PyTorchのtorch.testing.assert_closeのfloat32既定と同じ（NumPy既定atol=0）
    atol = 1e-5

    # 10.5-4 1トークンずつの計算と行列の式を比べる
    expected = attention_causal(Q, K, V)
    actual = attention_token_by_token(Q, K, V)
    max_diff = np.max(np.abs(actual - expected))
    print(f"1トークンずつと行列の式: 最大絶対誤差 {max_diff:.2e}")
    np.testing.assert_allclose(actual, expected, atol=atol)

    # 10.5-5 行列の式とPyTorchのSDPAを比べる
    sdpa_output = F.scaled_dot_product_attention(
        torch.from_numpy(Q), torch.from_numpy(K), torch.from_numpy(V),
        is_causal=True, scale=1 / np.sqrt(HEAD_DIM)
    ).numpy()
    max_diff = np.max(np.abs(expected - sdpa_output))
    print(f"行列の式とPyTorch SDPA: 最大絶対誤差 {max_diff:.2e}")
    np.testing.assert_allclose(expected, sdpa_output, atol=atol)

if __name__ == "__main__":
    main()
```
:::

スクリプト `attention_gqa_numpy.py` の全文は次の折りたたみにあります。

:::details chapters/part3/10-attention-compute/code/attention_gqa_numpy.pyの全体
```python:chapters/part3/10-attention-compute/code/attention_gqa_numpy.py
"""NumPyで書いたGQAを、
PyTorchのSDPA（既製のAttentionの関数）と突き合わせる。"""

import numpy as np
import torch
import torch.nn.functional as F

from attention_numpy import attention_causal

# LLM-jp-4.2 8Bの諸元（10.1節）
NUM_Q_HEADS = 32
NUM_KV_HEADS = 8
HEAD_DIM = 128

def attention_gqa(Q, K, V):
    """GQAの出力を返す。

    Q: shapeは [Qのヘッド数, トークン, ヘッド次元]
    K・V: shapeは [K/Vのヘッド数, トークン, ヘッド次元]
    戻り値: Qと同じshape
    """
    # 10.5-6 GQAでQのヘッドごとに読むK/Vのヘッドを選ぶ

    num_q_heads, _, _ = Q.shape
    num_kv_heads, _, _ = K.shape
    # 1本のK/Vのヘッドを共有するQのヘッドの数（LLM-jp-4.2 8Bでは4本）
    query_group_size = num_q_heads // num_kv_heads
    outputs = []
    for head_q_idx in range(num_q_heads):
        # 切り捨ての割り算 // で、連続する query_group_size 本のQのヘッドが
        # 同じK/Vのヘッドを読む（Qのヘッド0〜3番はK/Vのヘッド0番、4〜7番は1番）
        head_kv_idx = head_q_idx // query_group_size
        outputs.append(attention_causal(
            Q[head_q_idx], K[head_kv_idx], V[head_kv_idx]
        ))
    return np.array(outputs)

def main():
    # Q・K・Vの乱数を毎回同じ値にする
    np.random.seed(42)
    seq_len = 64
    # randnはfloat64を返すので、float32に変換する
    Q = np.random.randn(NUM_Q_HEADS, seq_len, HEAD_DIM).astype(np.float32)
    K = np.random.randn(NUM_KV_HEADS, seq_len, HEAD_DIM).astype(np.float32)
    V = np.random.randn(NUM_KV_HEADS, seq_len, HEAD_DIM).astype(np.float32)
    # PyTorchのtorch.testing.assert_closeのfloat32既定と同じ（NumPy既定atol=0）
    atol = 1e-5

    # 10.5-7 GQAと、enable_gqa=TrueのSDPAを比べる
    actual = attention_gqa(Q, K, V)
    sdpa_output = F.scaled_dot_product_attention(
        torch.from_numpy(Q), torch.from_numpy(K), torch.from_numpy(V),
        is_causal=True, enable_gqa=True, scale=1 / np.sqrt(HEAD_DIM)
    ).numpy()
    max_diff = np.max(np.abs(actual - sdpa_output))
    print(
        "GQAとPyTorch SDPA (enable_gqa=True): "
        f"最大絶対誤差 {max_diff:.2e}"
    )
    np.testing.assert_allclose(actual, sdpa_output, atol=atol)

if __name__ == "__main__":
    main()
```
:::

`chapters/part3/10-attention-compute/code` ディレクトリで以下を実行します。

```bash
cd ~/gpu-sensei-cuTile/chapters/part3/10-attention-compute/code
python attention_numpy.py
python attention_gqa_numpy.py
```

`attention_numpy.py` は2行、`attention_gqa_numpy.py` は1行を出力し、2本合わせて3つの比較を行います。それぞれの比較では、2つの結果の差の絶対値の最大値（最大絶対誤差）を求めます。浮動小数点の計算では演算の順序が異なると一般にビット単位では一致しないため、完全一致ではなく許容誤差の範囲内で一致するかを基準にします。3つの比較は、それぞれ次の計算どうしを突き合わせます。

- `1トークンずつと行列の式`: 1トークンずつの計算と行列の式
- `行列の式とPyTorch SDPA`: 行列の式と既製のSDPA
- `GQAとPyTorch SDPA (enable_gqa=True)`: GQAの計算と `enable_gqa=True` を指定したSDPA

実行すると、3つの比較の最大絶対誤差が次のように出ます（値は実行するCPUによって変わりえます）。

```
1トークンずつと行列の式: 最大絶対誤差 4.74e-07
行列の式とPyTorch SDPA: 最大絶対誤差 1.00e-06
GQAとPyTorch SDPA (enable_gqa=True): 最大絶対誤差 5.00e-07
```

3つの最大絶対誤差がどれも許容誤差 `atol=1e-5` を下回り、3行が出力されて終了すれば合格です。

## 参考文献

- [1] NVIDIA Corporation. "[NVIDIA DGX Spark](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)".
