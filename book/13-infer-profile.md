# 第13章 推論パイプラインのプロファイリング

第12章でナイーブなAttentionを差し込んだ推論パイプラインを、カーネルごとの実行時間とDRAMへのリクエスト量で分析し、ボトルネックを特定します。本章では以下のトピックを解説します。

- prefillのカーネル時間の内訳
- ナイーブなAttentionのDRAMへのリクエスト量
- decode 1ステップのカーネル時間の内訳

---

## 13.1 prefillのカーネル時間の内訳

系列長 $N$（トークン数）に対して、線形層の演算量は $N$ に比例します。一方、Attentionのスコア行列 $S = Q K^\top$ と確率行列 $P$ は行も列も系列長 $N$ なので、$Q K^\top$ と $P V$ の2つの行列積の演算量と、$S$ と $P$ の要素数は $N^2$ に比例します。第12章のナイーブなAttentionは、$N \times N$ の $S$ と $P$ の全体をDRAMへ書き出して読み戻すため、DRAMとのデータのやり取りがボトルネックになりやすく、演算量だけでなくDRAMへの読み書きの量もAttentionの時間を左右します[1]。

prefillのカーネル時間がこれに応じて伸びるかを確かめるため、スクリプト `mini-infer/profile_step.py` を使い、カーネル時間をAttention・線形層・それ以外の3区分に分けて測ります。`mini-infer/config.py` の次の3つの値を書き換え、prefill 1ステップのカーネル時間を記録する引数 `prefill` を付けて実行します。

```python
ATTN_NAME = "cutile_naive_attn"
NUM_PROMPT_TOKENS = 1024
PROFILED_ATTN_KERNELS = (
    "batch_matmul_kernel", "scale_mask_kernel", "fused_softmax_kernel"
)
```

```bash
cd ~/gpu-sensei-cuTile
python mini-infer/profile_step.py prefill
```

Attentionの区分には、1層あたり4回のカーネル起動が入ります。`profile_step.py` はカーネルの名前で区分を決めます。

次に、`mini-infer/config.py` の `NUM_PROMPT_TOKENS` を `4096` にして同じコマンドをもう一度実行します。1,024トークンと4,096トークンの2回の実行で出力の末尾に並ぶ内訳（合計・Attention・線形層・それ以外）を図13.1にまとめました。

![図13.1 prefill 1ステップのカーネル時間の内訳（ナイーブな実装）](images/13-infer-profile/infer-profile-prefill-breakdown.png)

系列長を1,024トークンから4,096トークンへ4倍に伸ばすと、線形層は演算量が $N$ に比例するため、カーネル時間は約3.6倍になります（図13.1）。一方、Attentionは演算量と $S$・$P$ の要素数が $N^2$ に比例するため、カーネル時間は約15倍に伸びます。その結果、カーネル時間の合計に占めるAttentionの割合は約3割から約6割へ増えます。

## 13.2 ナイーブなAttentionのDRAMへのリクエスト量

13.1節では、系列長を4倍にするとAttentionの時間が約15倍に伸びました。そこで、ボトルネックとして想定される $S$ と $P$ のDRAMとの往復の量を数式で評価し、計測で確認します。

### 13.2.1 カーネル起動ごとの読み書きの量

DRAMへのリクエスト量は、カーネルが読み書きを要求したバイト数で、L2キャッシュでヒットした分も含みます（ncuの指標 `lts__t_bytes`）。そのため、カーネルが各配列を何回読み書きするかから求められます。

第12章のナイーブなAttentionは4回のカーネル起動に分かれています。カーネル起動2が書く $S'$（第9章）は、$S$ と同じ配列に上書きするため大きさは $S$ と同じです。以降「$S$ と $P$ の読み書き」は $S'$ の読み書きも含みます。

図13.2と本項の式では次の記号を使います。`TILE_M` と `TILE_N` は第12章で定めた定数です。

- Qのヘッド数: $H_q$
- KとVのヘッド数: $H_{kv}$
- 系列長: $N$
- ヘッド次元: $d$
- 1要素のバイト数: $b_e$
- $Q$ と $P$ のタイルの行数（`TILE_M`）: $B_r$
- $K$ と $V$ のタイルの行数（`TILE_N`）: $B_c$

4回のカーネル起動がそれぞれ何を何回読み書きするかを図13.2で整理します。

![図13.2 ナイーブなAttentionの4回のカーネル起動が読み書きする配列と回数](images/13-infer-profile/infer-profile-read-counts.png)

この記号で表すと、配列1枚あたりのバイト数はそれぞれ次のとおりです。

- $Q$ と $\mathrm{Out}$: $|Q| = |\mathrm{Out}| = H_q N d\, b_e$
- $K$ と $V$: $|K| = |V| = H_{kv} N d\, b_e$
- $S$ と $P$: $|S| = |P| = H_q N^2 b_e$

ここで $|S|$（または $|P|$）は、Qのヘッドすべての分を合わせた1枚のバイト数です。$S$ と $S'$ を合わせて4回、$P$ を2回読み書きするため、$S$ と $P$ のDRAMへの読み書きだけで1枚分の大きさ $|S|$ の6倍（$6|S|$）になります。

図13.2の回数に配列1枚のバイト数を掛けると、Q・K・Vの読み出し量は次のとおりです。

- 起動1の $Q$: $(N / B_c)|Q| = |S| d / B_c$
- 起動1の $K$: $((H_q / H_{kv}) N / B_r)|K| = |S| d / B_r$
- 起動4の $V$: $((H_q / H_{kv}) N / B_r)|V| = |S| d / B_r$

$S$ と $P$ の読み書き $6|S|$ に、この読み出し量と出力の書き込みを足します。出力の書き込み $|\mathrm{Out}| = |S| d / N$ は、系列長 $N$ がヘッド次元 $d$ より十分大きいので $|S|$ に比べて小さく、省きます。残りを足し合わせると、Attention 1回分のDRAMへのリクエスト量は式 (13.1) で表せます。

$$ \text{DRAMへのリクエスト量} \approx |S| \times \left( 6 + \frac{2d}{B_r} + \frac{d}{B_c} \right) \tag{13.1} $$

括弧の中に系列長 $N$ が入らないため、$B_r$ と $B_c$ を変えない限り、式 (13.1) では $S$ と $P$ の往復が占める割合は系列長によらず一定です。

### 13.2.2 SとPの往復が占める割合

例として、LLM-jp-4.2 8Bの諸元（$H_q = 32$、$H_{kv} = 8$、$d = 128$、bfloat16のため $b_e = 2$）と第12章のカーネルの $B_r = B_c = 64$ を式 (13.1) に代入すると、$2d / B_r = 4$、$d / B_c = 2$ となり、括弧の中は $6 + 4 + 2 = 12$ です。そのうち6が $S$ と $P$ の読み書きなので、DRAMへのリクエスト量の約半分は $S$ と $P$ の往復です。

系列長 $N = 4{,}096$ では $|S| = 32 \times 4{,}096 \times 4{,}096 \times 2$ バイト $\approx 1{,}073.7$ MBであり、GB10のL2キャッシュ（約25 MB）の約43倍なのでL2キャッシュに収まりません。そのため、$S$ と $P$ はカーネル起動のたびにDRAMとの間を往復します。

$S$ と $P$ は置き場も $N^2$ に比例して増えるので、系列長を伸ばすとメモリに載らなくなります。

### 13.2.3 カーネル起動ごとの所要時間

カーネル起動の所要時間のうち、$S$ と $P$ の読み書きにかかる分は、ncuでは直接測れません。ncuが出す所要時間はカーネル起動1回の全体の値で、どの配列の読み書きに何ミリ秒かかったかの内訳は出ないためです。そこで、読み書きするバイト数からその起動の所要時間の下限を予測します。$S$ と $P$ はL2キャッシュに収まらないので、読み書きのたびにDRAMまで届きます。そのため、カーネル起動ごとに $S$・$S'$・$P$ を読み書きするバイト数を公称のメモリ帯域273 GB/s（第10章）で割れば求まります。

- $S$ か $P$ の1枚を1回読むか書く時間: $1{,}073.7\ \text{MB} \div 273\ \text{GB/s} \approx 3.93$ ms
- カーネル起動1（S = QKᵀ）と起動4（Out = PV）: 1回分なので約3.9 ms
- カーネル起動2（倍率と因果マスク）と起動3（P = softmax(S′)）: 2回分なので $2 \times 3.93 \approx 7.9$ ms
- 4回の起動の合計: 6回分なので $6 \times 3.93 \approx 24$ ms

この予測には、$Q$・$K$・$V$ の読み出しと計算の時間は含みません。$Q$・$K$・$V$ の読み直しは一部がL2キャッシュから返るので、そのリクエスト量をメモリ帯域で割っても所要時間になりません。計算の時間も式からは求められません。

次に、予測をncuで測った4回のカーネル起動それぞれの所要時間と比べます。計測には、第12章の `attention` を1回だけ呼ぶスクリプト `chapters/part4/13-infer-profile/code/naive_attention_once.py` を使います。`attention` は `forward` が呼び、4回のカーネル起動でAttentionを計算する関数です。

```python:chapters/part4/13-infer-profile/code/naive_attention_once.py
"""4回のカーネル起動ごとの所要時間とDRAMへのリクエスト量を
ncuで測るために、第12章のナイーブなAttentionを1回呼ぶ。
"""

import torch

# 第12章で作ったナイーブなAttention
from gpusensei.ch12.cutile_naive_attn import attention
# LLM-jp-4.2 8Bのヘッド数とヘッド次元を定義したmini-inferの設定
from gpusensei.mini_infer import config

# 13.2-1 ナイーブなAttentionの1回分の呼び出し

# 系列長（トークン数）
SEQ_LEN = 4_096
# 入力のQ・K・Vの型
DTYPE = torch.bfloat16
# Q・K・Vのshape（バッチ・ヘッド・トークン・ヘッド次元）
q_shape = (1, config.NUM_Q_HEADS, SEQ_LEN, config.HEAD_DIM)
kv_shape = (1, config.NUM_KV_HEADS, SEQ_LEN, config.HEAD_DIM)
# 乱数生成カーネルをncuの計測対象に含めないため、入力はCPUで作ってGPUへ移す
Q = torch.randn(q_shape, dtype=DTYPE).cuda()
K = torch.randn(kv_shape, dtype=DTYPE).cuda()
V = torch.randn(kv_shape, dtype=DTYPE).cuda()
# 測るのはカーネルの実行だけなので、attentionの戻り値は使わない
attention(Q, K, V)
# カーネルの起動は完了を待たずに戻るので、カーネルが終わるまで待つ
torch.cuda.synchronize()
```

セクションファイル `code/sections/BookValues.section` は第7章と同じ形式で、時間とDRAMへのリクエスト量の2つの指標を並べます。この項では時間を読み、リクエスト量は第15章で使います。

```text:chapters/part4/13-infer-profile/code/sections/BookValues.section
Identifier: "BookValues"
DisplayName: "本文で確かめる値"
Header {
  Metrics {
    Label: "時間"
    Name: "gpu__time_duration.sum"
  }
  Metrics {
    Label: "DRAMへのリクエスト量"
    Name: "lts__t_bytes.sum"
  }
}
```

`chapters/part4/13-infer-profile/code` ディレクトリで、スクリプトの定数 `SEQ_LEN` が4,096の `naive_attention_once.py` をncuで実行します。

```bash
cd ~/gpu-sensei-cuTile/chapters/part4/13-infer-profile/code
ncu --section-folder sections --section BookValues python naive_attention_once.py
```

4,096トークンにおける4回のカーネル起動ごとの所要時間の実測に、$S$・$S'$・$P$ の読み書きの予測を重ねて図13.3に示します。

![図13.3 ナイーブなAttentionの4回のカーネル起動ごとの所要時間（4,096トークン）](images/13-infer-profile/infer-profile-ncu-launches.png)

1層あたり4回のカーネル起動にかかる所要時間の合計は約47 msで、32層分で図13.1に示したAttentionの約1.5秒にあたります（図13.3）。予測の合計約24 msは実測の合計の約半分にあたります。予測は下限なので、4回のカーネル起動すべてにある $S$ と $P$ の読み書きが、少なくとも所要時間の約半分を占めます。

## 13.3 decode 1ステップのカーネル時間の内訳

decodeは1ステップで1トークンを処理します。prefillと同じ3つの区分でカーネル時間を分け、Attentionの実装がdecodeの時間をどれだけ決めるかを確かめます。`mini-infer/config.py` の `NUM_PROMPT_TOKENS` は13.1節の `4096` のままにして、`profile_step.py` を引数 `decode` で実行します。

```bash
cd ~/gpu-sensei-cuTile
python mini-infer/profile_step.py decode
```

decode 1ステップのカーネル時間の内訳を、埋め込み層を除く重み約15.6 GBを読む時間の下限（第10章）と並べて図13.4に示します。

![図13.4 decode 1ステップのカーネル時間の内訳（ナイーブな実装・4,096トークン）](images/13-infer-profile/infer-profile-decode-breakdown.png)

実測の合計約83 msのうち線形層が約9割を占めています（図13.4）。線形層の約74 msのうち少なくとも約57 msは、公称のメモリ帯域で重みを読む時間（第10章）なので、decodeの時間の大半は重みの転送が占めます。Attentionは3.3%なので、実装を替えてもdecodeはほとんど縮まず、$S$ と $P$ の読み書きが時間を左右するのはprefillです。

$S$ と $P$ をDRAMに書き出さずにAttentionを計算する方法を第14章で解説します。

## 参考文献

- [1] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. "[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)". *NeurIPS*, 2022.
