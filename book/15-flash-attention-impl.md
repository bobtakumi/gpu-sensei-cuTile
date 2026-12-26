# 第15章 FlashAttention-2実装

第14章では、$K$ と $V$ のタイルを1枚ずつ読みながら、行ごとの最大値・指数の総和・総和で割る前の出力を補正して持ち回ると、スコア行列 $S$ と確率行列 $P$ をグローバルメモリへ書き出さずに出力を求められることを見ました。本章では、この計算をcuTile Pythonのカーネルとして実装し、mini-inferに差し込みます。本章では以下のトピックを解説します。

- ブロックへのタイルの割り当てとグリッド
- カーネルの実装
- DRAMへのリクエスト量と推論でのprefillの時間

---

## 15.1 ブロックへのタイルの割り当てとグリッド

第14章で、**FlashAttention-2**[1]の形にならい、$Q$ のタイル1枚ずつを別のブロックに割り当てることを見ました。本章のカーネルでは、このブロックをグリッドに並べます。

4,096トークンのprefillでは、ヘッドごとに $Q$・$K$・$V$ を64行（64トークン）ずつ、64枚のタイルに分けます。この分け方と積 $QK^\top$ でできる $S$ のタイルの位置を図15.1に示します。

![図15.1 Q・K・Vのタイル分割と、QKᵀでできるSのタイルの位置](images/15-flash-attention-impl/flash-attention-impl-qkv-tiles.png)

$Q$ のタイル1枚に $K$ のタイルを1枚ずつ順に掛けると、$S$ の同じ行に並ぶタイルが1枚ずつできます。それぞれに部分Softmax（14.2.2項）を適用して同じ番号の $V$ のタイルを掛け、足し合わせたあと、最後に指数の総和で割ると、出力のタイル1枚が求まります。

$Q$ のヘッド1本が64枚のタイルになるため、32本のヘッド全体で $64 \times 32 = 2{,}048$ 個のブロックになります。グリッドは `(64, 32)` の2次元で、1つ目の軸（`ct.bid(0)`）が $Q$ のタイルの番号、2つ目の軸（`ct.bid(1)`）が $Q$ のヘッドの番号です。番号はどちらも0から数えるため、番号 `(2, 5)` のブロックはヘッド5の3枚目のタイル（トークン128〜191）の出力を計算します。LLM-jp-4.2 8Bでは4本の $Q$ のヘッドが1本の $K$ と $V$ のヘッドを共有するので、ヘッド5のブロックは5を4で割って切り捨てたヘッド1を読みます。$K$ と $V$ のヘッドの番号は $Q$ のヘッドの番号から求まるため、グリッドの軸には入れません。

グリッドの番号と、そのブロックが計算する $Q$ のヘッドとタイルの対応を図15.2に示します。

![図15.2 グリッドの番号と、ブロックが計算するQのヘッドとタイルの対応](images/15-flash-attention-impl/flash-attention-impl-grid-blocks.png)

## 15.2 カーネルの実装

`fa2_kernel` は、15.1節のグリッドで起動するカーネルです。このカーネルは、LLM-jp-4.2 8Bのprefillに必要な次の3つに対応します。

- 因果マスクを掛けられます
- $K$ と $V$ のヘッドを複数の $Q$ のヘッドで共有するGQAを計算できます
- タイルの行数で割り切れない系列長の入力も計算できます

decode（$Q$ が1トークン）も同じカーネル関数で計算します。decodeでは $Q$ が1トークンなので、グリッドは `(1, 32)` になります。各ブロックは64行ぶんを計算しますが、そのうち $Q$ のトークンにあたるのは先頭の1行だけです（残りの行は0で埋めて読み、書き出しで捨てられます。15.2.3項）。

図15.3は、4,096トークンのprefillで3枚目の $Q$ のタイルを割り当てたブロックについて、データの読み書きと処理の流れを示します。

![図15.3 番号(2, 5)のブロックが読み書きするデータと計算の流れのイメージ（因果マスクあり）](images/15-flash-attention-impl/flash-attention-impl-tile-block.png)

第14章の図14.1と違い、因果マスクを掛けるprefillでは4枚目から後ろ（トークン192から後ろ）の $K$ と $V$ のタイルは未来のトークンにあたるので、このブロックは1〜3枚目だけを読み込み、対角線にかかる3枚目ではタイルの中で未来の位置だけを $-\infty$ にします。図の $S'$ は、第9章で定めた、$S$ に倍率を掛けて因果マスクを足した行列です。

図15.3の手順1〜6は、第14章の手順と同じです。それぞれを実装する項は次のとおりです。

1. $Q$ のタイル1枚をグローバルメモリから1回だけ読み込む（15.2.2項）
2. $K$ と $V$ のタイル1組を先頭から順に読み込む（15.2.3項）
3. $Q$ のタイルと $K$ のタイルの積で $S$ のタイルを求め、倍率を掛けて因果マスクを足す（15.2.3項）
4. 行ごとの最大値・指数の総和・出力のタイルを更新する（15.2.4項）
5. すべてのタイルを処理し終えたら、出力のタイルを指数の総和で1回だけ割る（15.2.5項）
6. 出力のタイルをグローバルメモリへ書き出す（15.2.5項）

### 15.2.1 カーネルの起動

関数 `attention` は、受け取った $Q$・$K$・$V$ のshapeから倍率と出力の配列と因果マスクの有無を用意し、15.1節のグリッドで `fa2_kernel` を起動します。

```python:chapters/part4/15-flash-attention-impl/code/cutile_fa2_attn.py
# コンパイル時に決まる定数の型
ConstInt = ct.Constant[int]
ConstBool = ct.Constant[bool]

# Qのタイル1枚あたりのQのトークンの数（Qのタイルの行数）
TILE_M = 64
# K・Vのタイル1枚あたりのK・Vのトークンの数（K・Vのタイルの行数）
TILE_N = 64

def attention(Q, K, V):
    """GQAのAttentionを計算してOutを返す。

    Q: shapeは [1, num_q_heads, seq_len_q, head_dim]
    K・V: shapeは [1, num_kv_heads, seq_len_kv, head_dim]
    戻り値: Out、shapeは [1, num_q_heads, seq_len_q, head_dim]
    """
    # 15.2-1 倍率と出力の配列と因果マスクの有無を用意し、fa2_kernelを起動する

    # 先頭はバッチの軸で、本書では常に1
    _, num_q_heads, seq_len_q, head_dim = Q.shape
    _, num_kv_heads, seq_len_kv, _ = K.shape
    # 1/√dの倍率。dはヘッド次元（head_dim）
    qk_scale = 1.0 / math.sqrt(head_dim)
    # 出力の配列Outを、Qと同じshapeと型で確保する
    Out = torch.empty(Q.shape, dtype=Q.dtype, device="cuda")

    # 因果マスクはprefill（Qがプロンプト全体）だけに掛ける
    # decodeのQは最後の1トークンで、Kのすべてのトークンを参照する
    is_causal = seq_len_q > 1

    stream = torch.cuda.current_stream()
    num_q_tiles = ct.cdiv(seq_len_q, TILE_M)
    # グリッド: (Qのタイルの枚数, Qのヘッドの数)
    fa2_grid = (num_q_tiles, num_q_heads)
    # fa2_kernel()の引数
    fa2_args = (Q, K, V, Out, qk_scale, seq_len_kv,
                num_q_heads, num_kv_heads, is_causal,
                TILE_M, TILE_N, head_dim)
    ct.launch(stream, fa2_grid, fa2_kernel, fa2_args)
    return Out
```

グリッド `fa2_grid` は、4,096トークンのprefillで15.1節の `(64, 32)` にあたります。15.2-1の `ct.launch` が、このグリッドの各ブロックで `fa2_kernel` を動かします。なお、ファイルの頭では `math`・`cuda.tile`（`ct`）・`torch` を import しています。`ConstInt` と `ConstBool` は `ct.Constant` の別名で、15.2-2のカーネルの引数の型として使います。

### 15.2.2 カーネルの引数とループの前の準備

`fa2_kernel` が受け取る引数と、ループの前に用意する変数は次のとおりです。

```python:chapters/part4/15-flash-attention-impl/code/cutile_fa2_attn.py
@ct.kernel
def fa2_kernel(
    # 15.2-2 カーネルの引数

    # 入出力の配列、倍率、KとVの系列長
    Q, K, V, Out, qk_scale, seq_len_kv,
    # コンパイル時の定数: ヘッドの数・因果マスクの有無・タイルのshape
    # TILE_Dはhead_dimと同じ値で、ヘッド次元のタイルの列数
    NUM_Q_HEADS: ConstInt, NUM_KV_HEADS: ConstInt, CAUSAL: ConstBool,
    TILE_M: ConstInt, TILE_N: ConstInt, TILE_D: ConstInt
):
    # このブロックは、Qのヘッドhead_q_idxのq_tile_idx番のタイルの出力を計算する
    # K・Vのタイルは先頭から1枚ずつ読む
```

`fa2_kernel` の引数のうち、コンパイル時の定数にするものとしないものは次のとおりです。

- `NUM_Q_HEADS`・`NUM_KV_HEADS`（`ConstInt`）: モデルの諸元で実行中に変わらないため、第12章の `TILE_M`・`TILE_N` と同じくコンパイル時の定数にします
- `CAUSAL`（`ConstBool`）: 値ごとに別のカーネルがコンパイルされるため、prefillとdecodeでは別々のカーネルが動き、`if CAUSAL:` の分岐は実行時に残りません
- `seq_len_kv`（`ConstInt` なし）: 実行時に整数を渡す引数です。値そのものをコンパイル時の定数にしないので、decodeで系列長が1トークン伸びるたびにカーネルをコンパイルし直すことはありません

ループに入る前に、ブロックは $Q$ のタイルを1枚読み込み、行ごとの最大値・指数の総和・総和で割る前の出力を入れるタイルを初期値で作ります（図15.4）。

![図15.4 ループの前に読み込むQのタイルと、初期値を入れる3つのタイル](images/15-flash-attention-impl/flash-attention-impl-step-setup.png)

4つのタイルは64行がそろっていて、同じ行が同じ $Q$ のトークンにあたります。

```python:chapters/part4/15-flash-attention-impl/code/cutile_fa2_attn.py
def fa2_kernel(
    # ……（15.2-2のコード）

    # 15.2-3 ループの前の準備

    # Qのタイルの番号とQのヘッドの番号
    q_tile_idx = ct.bid(0)
    head_q_idx = ct.bid(1)

    # GQA: このQのヘッドに対応するK・Vのヘッドの番号
    query_group_size = NUM_Q_HEADS // NUM_KV_HEADS
    head_kv_idx = head_q_idx // query_group_size

    # Qのタイルの各行のトークンの番号（因果マスクを掛けるprefillだけで作る）
    if CAUSAL:
        q_token_start = q_tile_idx * TILE_M
        # Qのタイルの末尾の行のトークンの番号
        q_token_last = q_token_start + TILE_M - 1
        # 各行に対応するQのトークンの番号を1次元配列 [TILE_M] で作る
        q_token_idx = ct.arange(TILE_M, dtype=ct.int32, start=q_token_start)
        # Kの番号と要素ごとに比べるため、列の軸を加えて [TILE_M, 1] にする
        q_token_idx = ct.expand_dims(q_token_idx, 1)
        # 横にTILE_N列へ広げて、タイルのshape [TILE_M, TILE_N] にそろえる
        q_token_idx = ct.broadcast_to(q_token_idx, (TILE_M, TILE_N))

    # Qのタイルのロード [TILE_M, TILE_D]
    q = ct.load(
        Q, index=(0, head_q_idx, q_tile_idx, 0),
        shape=(1, 1, TILE_M, TILE_D),
        padding_mode=ct.PaddingMode.ZERO
    ).reshape((TILE_M, TILE_D))

    # 処理したタイルまでの最大値m_i・指数の総和l_i・総和で割る前の出力o_i
    m_i = ct.full((TILE_M, 1), -math.inf, dtype=ct.float32)
    l_i = ct.full((TILE_M, 1), 0.0, dtype=ct.float32)
    o_i = ct.full((TILE_M, TILE_D), 0.0, dtype=ct.float32)

    # K・Vのタイルの総枚数
    num_kv_tiles = ct.cdiv(seq_len_kv, TILE_N)
```

15.2-3で用意する主な変数の役割は次のとおりです。

- `head_kv_idx` : このブロックが読む $K$ と $V$ のヘッドの番号
  - `head_q_idx` を `query_group_size`（1本の $K$ と $V$ のヘッドを共有する $Q$ のヘッドの数。LLM-jp-4.2 8Bでは32 ÷ 8 = 4）で割って求めます
- `q_token_last` : 15.2-4の `break` 判定に使う、この $Q$ のタイルの末尾のトークン番号
- `q_token_idx` : 15.2-5で、$K$ のトークンの番号を並べたタイル `k_token_idx` と要素ごとに比べるためのタイル
  - `ct.arange`（`start` から `TILE_M` 個の連番を作る）で各行の $Q$ のトークン番号を作り、`TILE_N` 列へ複製します
  - shapeは `(TILE_M, TILE_N)` です
- `m_i`・`l_i` : 第14章の $m_i$・$\ell_i$ にあたる、shape `(TILE_M, 1)` の行ごとの最大値と指数の総和
  - shapeの違うタイルどうしの演算では、大きさが1の軸が相手の大きさへ広げられるため（ブロードキャスト。NumPyと同じ規則）、`s`（`(TILE_M, TILE_N)`）との演算で行ごとの値が全列へ広がります
- `o_i` : 第14章の $\tilde{O}_{ik}$ にあたる、shape `(TILE_M, TILE_D)` の総和で割る前の出力

配列 `Q`（`[1, num_q_heads, seq_len_q, head_dim]`）から $Q$ のタイルを読み込む `ct.load` の `index` と `shape` では、各軸の読み出し範囲を次のように指定します。

- ヘッドの軸は `head_q_idx` の1本、トークンの軸は `q_tile_idx` 番のタイルの `TILE_M` 行です
- バッチの軸は0番の1つ、ヘッド次元の軸は先頭から `TILE_D` 列（全部）です

読み込んだ4次元タイルは `ct.mma` に渡すため、`reshape` で `(TILE_M, TILE_D)` の2次元タイルにします。

### 15.2.3 K・Vのタイルの読み込みとマスク

ループの1周で $K$ と $V$ のタイルを1組読みます。15.2-4〜15.2-6のループでは、`ct.mma` で、$\tilde{P}$ のタイル `p` と $V$ のタイルの積を、総和で割る前の出力 `o_i` に加算します。第6章の `matmul_kernel` が変数 `acc` に積和を累積したのと同じ進め方ですが、$V$ と掛ける `p` はグローバルメモリから読まず、$Q$ と $K$ のタイルからSMの中で計算します。ループの1周は次の3つのステップで進みます（図15.3の手順2〜4にあたります）。

1. $K$ と $V$ のタイルを読み込む（15.2-4）
2. スコアのタイル `s` を求めて、マスクで計算から除く位置を $-\infty$ にする（15.2-5）
3. 式 (14.6)〜(14.8) で `m_i`・`l_i`・`o_i` を更新する（15.2-6）

図15.5は、番号 `(2, 5)` のブロックが $K$ と $V$ の3枚目のタイル（`kv_tile_idx` = 2）を読む回を示しています。

![図15.5 KとVのタイル1組の読み込みと、sのマスク](images/15-flash-attention-impl/flash-attention-impl-step-mask.png)

1枚目と2枚目はすべての $K$ のトークンが $Q$ のトークンより前にあるのでマスクで除く位置が無く、対角線にかかる3枚目だけ、$Q$ のトークンより後ろの $K$ の位置を除きます。4枚目は先頭のトークンから $Q$ のタイルより後ろにあるので、読まずにループを抜けます。

```python:chapters/part4/15-flash-attention-impl/code/cutile_fa2_attn.py
def fa2_kernel(
    # ……（15.2-3までのコード）

    for kv_tile_idx in range(num_kv_tiles):
        # 15.2-4 ループの先頭: Kのトークン番号の計算とK・Vタイルのロード

        # このKのタイルの先頭のトークンの番号
        k_token_start = kv_tile_idx * TILE_N
        # 各列に対応するKのトークンの番号を1次元配列 [TILE_N] で作る
        k_token_idx = ct.arange(TILE_N, dtype=ct.int32, start=k_token_start)
        # Qの番号と比べるため、行の軸を加えて [1, TILE_N] にする
        k_token_idx = ct.expand_dims(k_token_idx, 0)
        # 縦にTILE_M行へ広げて、Qと同じshape [TILE_M, TILE_N] にそろえる
        k_token_idx = ct.broadcast_to(k_token_idx, (TILE_M, TILE_N))

        # prefillでKのタイルの先頭がQのタイルの末尾の行より後ろなら、ループを抜ける
        # それ以降のK・Vのタイルは、因果マスクですべて計算から除かれる
        if CAUSAL:
            if k_token_start > q_token_last:
                break

        # ct.mma(q, k, s)でQ Kᵀを計算するため、Kは転置した [TILE_D, TILE_N] で読む
        # order=(0, 1, 3, 2)で後ろの2つの軸を入れ替える
        k = ct.load(
            K, index=(0, head_kv_idx, 0, kv_tile_idx),
            shape=(1, 1, TILE_D, TILE_N),
            order=(0, 1, 3, 2), padding_mode=ct.PaddingMode.ZERO
        ).reshape((TILE_D, TILE_N))
        # Vのタイルのロード [TILE_N, TILE_D]
        v = ct.load(
            V, index=(0, head_kv_idx, kv_tile_idx, 0),
            shape=(1, 1, TILE_N, TILE_D),
            padding_mode=ct.PaddingMode.ZERO
        ).reshape((TILE_N, TILE_D))
```

`k_token_idx` はdecodeでも15.2-5のマスク条件 `k_token_idx < seq_len_kv` に使うため、`if CAUSAL:` の外で作ります。

$K$ の `order=(0, 1, 3, 2)` のように軸を並べ替えて読むとき、`index` には並べ替えたあとの軸の順にタイル単位の位置を指定します。そのため、$V$ の `index=(0, head_kv_idx, kv_tile_idx, 0)` では3番目にある `kv_tile_idx` が、転置して読む $K$ の `index=(0, head_kv_idx, 0, kv_tile_idx)` では4番目になります。

```python:chapters/part4/15-flash-attention-impl/code/cutile_fa2_attn.py
def fa2_kernel(
    # ……（15.2-3までのコード）
    for kv_tile_idx in range(num_kv_tiles):
        # ……（15.2-4までのコード）

        # 15.2-5 S = Q Kᵀとマスク

        # s: 倍率を掛けたスコアのタイル [TILE_M, TILE_N]
        # ct.mmaは積を第3引数に足し込むので、0で埋めたタイルを渡す
        s = ct.full((TILE_M, TILE_N), 0.0, dtype=ct.float32)
        s = ct.mma(q, k, s) * qk_scale

        # prefillはQより後ろのKの位置でsを −∞ にする
        # decodeはseq_len_kv以上の位置でsを −∞ にする
        if CAUSAL:
            mask = q_token_idx >= k_token_idx
        else:
            mask = k_token_idx < seq_len_kv
        neg_inf = ct.full((TILE_M, TILE_N), -math.inf, dtype=s.dtype)
        s = ct.where(mask, s, neg_inf)
```

系列長がタイルの行数（64）で割り切れない場合、末尾の $Q$ のタイルや $K$ と $V$ のタイルで配列の端をはみ出した要素は、`padding_mode=ct.PaddingMode.ZERO` により0として読み込まれます。`s` のうち $K$ の系列長より後ろの列を0のままsoftmaxへ渡すと、その位置の $\exp(0 - m_i)$ が `l_i` に加算されて分母が大きくなり、最後の割り算で出力の絶対値が小さくなります。0でパディングした要素が出力に影響しないよう、$Q$ の側・prefillの $K$ の側・decodeの $K$ の側のそれぞれで次のように対処しています。

- カーネルに `seq_len_q` は渡しません。$Q$ のトークン番号が `seq_len_q` 以上の行は配列の外にあたるため、第6章で見たとおり `ct.store` が書き込みを捨て、出力に残りません
- prefillではプロンプト全体を一度に渡すので `seq_len_q = seq_len_kv` で、$K$ の `seq_len_kv` 以上の列は `seq_len_q` 未満のどの $Q$ の行よりも後ろの位置にあたるため、`q_token_idx >= k_token_idx` によって $-\infty$ になります
- decodeの $K$ の `seq_len_kv` 以上の列は、マスク条件 `k_token_idx < seq_len_kv` によって $-\infty$ になります

### 15.2.4 オンラインSoftmaxの更新

$K$ と $V$ のタイル1枚ごとに、第14章の式 (14.6)〜(14.8) で最大値・指数の総和・総和で割る前の出力の3つの値を更新する部分です。番号 `kv_tile_idx`（0から数える）の $K$ と $V$ のタイルを第14章のタイル $b$（$b$ = `kv_tile_idx` + 1）とし、更新前のタイル $b-1$ までの最大値 $m_i^{(b-1)}$ を `m_i`、更新後の $m_i^{(b)}$ を `m_new` とします。なお、第14章の式は $\sqrt{d}$ で割る係数と因果マスクを省いて書いているため、数式の $S_{ij}$ には、倍率 `qk_scale` と因果マスクを適用した $S'$ のタイル `s` を使います。

これまでの最大値と処理中のタイルの最大値を比べて更新します。

$$m_i^{(b)} = \max\left(m_i^{(b-1)}, \max_{j \in b} S_{ij}\right) \tag{14.6}$$

過去の総和には、補正係数 $\alpha_i^{(b)} = \exp(m_i^{(b-1)} - m_i^{(b)})$ を掛けてから、処理中のタイルの指数の和を足します。

$$\ell_i^{(b)} = \alpha_i^{(b)} \ell_i^{(b-1)} + \sum_{j \in b} \exp\left(S_{ij} - m_i^{(b)}\right) \tag{14.7}$$

同じ補正係数を過去の出力にも掛けてから、処理中のタイルの寄与を足します。

$$\tilde{O}_{ik}^{(b)} = \alpha_i^{(b)} \tilde{O}_{ik}^{(b-1)} + \sum_{j \in b} \exp\left(S_{ij} - m_i^{(b)}\right) V_{jk} \tag{14.8}$$

図15.6は、この3つの更新をタイルの計算として並べたもので、青い枠の1行を追うと、$Q$ の1トークンの値がどう更新されるかが分かります。

![図15.6 ループの1周でのオンラインSoftmaxの更新](images/15-flash-attention-impl/flash-attention-impl-step-update.png)

```python:chapters/part4/15-flash-attention-impl/code/cutile_fa2_attn.py
def fa2_kernel(
    # ……（15.2-3までのコード）
    for kv_tile_idx in range(num_kv_tiles):
        # ……（15.2-5までのコード）

        # 15.2-6 オンラインSoftmaxの更新

        # 式 (14.6) の処理したタイルまでの最大値の更新
        m_new = ct.maximum(m_i, ct.max(s, axis=-1, keepdims=True))
        # 式 (14.7)・(14.8) の補正係数
        alpha = ct.exp(m_i - m_new)
        # 式 (14.7)・(14.8) の和に使う、最大値を引いたスコアの指数
        p = ct.exp(s - m_new)

        # 式 (14.7) の指数の総和の更新
        l_i = l_i * alpha + ct.sum(p, axis=-1, keepdims=True)
        # 式 (14.8) の総和で割る前の出力の更新
        # 補正係数を掛けてから、pとVの積を足す
        o_i = o_i * alpha
        # ct.mmaに渡すため、pをvと同じ型（bfloat16）に変換して掛ける
        o_i = ct.mma(p.astype(v.dtype), v, o_i)
        m_i = m_new
```

`ct.maximum` は2つのタイルの同じ位置どうしで大きいほうを取る関数です。`alpha` は式 (14.7)・(14.8) の補正係数 $\alpha_i^{(b)}$ を表します。15.2-5のマスクで $-\infty$ にした位置の `p` は0になるため、`l_i` と `o_i` の加算に入りません。

`fa2_kernel` で扱う配列と変数の型は次のとおりです。

- `Q`・`K`・`V`・`Out` : bfloat16の入出力の配列
- `q`・`k`・`v` : bfloat16のまま読み込んだタイル
- `s`・`m_i`・`l_i`・`o_i`・`p` : float32で保持する、カーネル内の計算の変数

`s` はグローバルメモリへ書き出さず、float32のままsoftmaxの計算へ渡すので、第12章のカーネルのように $S$ を配列へ書き出すときのbfloat16への丸めが入りません。`p` は `ct.mma` で $V$ と掛けるときだけ、$V$ と同じbfloat16に変換します。`ct.mma` は、2つの入力の型が違っても共通の型へ変換しないため、`p` を $V$ の型にそろえて渡します。

### 15.2.5 出力の正規化と書き出し

すべての $K$ と $V$ のタイルを処理したあとの、最後の割り算と書き出しです。

$$O_{ik} = \tilde{O}_{ik}^{(N_b)} / \ell_i^{(N_b)} \tag{14.9}$$

図15.7のとおり、割り算の結果を出力の配列の、$Q$ のタイルと同じ位置に書きます。

![図15.7 総和での割り算と、出力のタイルの書き出し](images/15-flash-attention-impl/flash-attention-impl-step-store.png)

系列長が64で割り切れないとき、配列をはみ出した行は `ct.store` が書かずに捨てます（図の右は17トークンの例）。

```python:chapters/part4/15-flash-attention-impl/code/cutile_fa2_attn.py
def fa2_kernel(
    # ……（15.2-6までのコード）

    # 15.2-7 出力の正規化と書き出し

    # 式 (14.9): 最後に1回だけ指数の総和で割る
    o = o_i / l_i
    # float32で計算したoをOutの型（bfloat16）に変換して書き出す
    ct.store(
        Out, index=(0, head_q_idx, q_tile_idx, 0),
        tile=o.reshape((1, 1, TILE_M, TILE_D)).astype(Out.dtype)
    )
```

式 (14.9) の $N_b$ は、第14章で $K$ と $V$ を分けたタイルの総数です。因果マスクを掛けるprefillでは、15.2-4の `break` でループを途中で抜けます。抜けたあとのタイルは、すべて未来のトークンにあたります。全部のタイルを処理しても、15.2-5のマスクで $-\infty$ にした位置の `p` は0になり、`l_i` と `o_i` に加算されません。そのため、`l_i` と `o_i` は最後に処理したタイルまでの値のままです。たとえば $Q$ の3枚目のタイルを担当する番号 `(2, 5)` のブロック（15.1節）では、3枚目のタイルまでの `o_i` と `l_i` が、式 (14.9) の $\tilde{O}_{ik}^{(N_b)}$ と $\ell_i^{(N_b)}$ にあたります。

`forward` は、TransformersのAttention層（`LlamaAttention`）から呼ばれる関数です。`attention` が返す `Out` は $Q$ と同じ `[1, num_q_heads, seq_len_q, head_dim]` の並びですが、Attention層が受け取るのは `[1, seq_len_q, num_q_heads, head_dim]` の並びなので、`forward` は `transpose(1, 2)` でヘッドとトークンの軸を入れ替えて返します。第12章の `forward` と同じ形です。全文は次のとおりです。

:::details chapters/part4/15-flash-attention-impl/code/cutile_fa2_attn.py
```python:chapters/part4/15-flash-attention-impl/code/cutile_fa2_attn.py
"""Transformersに登録して使う、FlashAttention-2のモジュール。

prefillとdecodeを同じカーネル関数で計算する。
"""

import math

import cuda.tile as ct
import torch

# コンパイル時に決まる定数の型
ConstInt = ct.Constant[int]
ConstBool = ct.Constant[bool]

# Qのタイル1枚あたりのQのトークンの数（Qのタイルの行数）
TILE_M = 64
# K・Vのタイル1枚あたりのK・Vのトークンの数（K・Vのタイルの行数）
TILE_N = 64

def attention(Q, K, V):
    """GQAのAttentionを計算してOutを返す。

    Q: shapeは [1, num_q_heads, seq_len_q, head_dim]
    K・V: shapeは [1, num_kv_heads, seq_len_kv, head_dim]
    戻り値: Out、shapeは [1, num_q_heads, seq_len_q, head_dim]
    """
    # 15.2-1 倍率と出力の配列と因果マスクの有無を用意し、fa2_kernelを起動する

    # 先頭はバッチの軸で、本書では常に1
    _, num_q_heads, seq_len_q, head_dim = Q.shape
    _, num_kv_heads, seq_len_kv, _ = K.shape
    # 1/√dの倍率。dはヘッド次元（head_dim）
    qk_scale = 1.0 / math.sqrt(head_dim)
    # 出力の配列Outを、Qと同じshapeと型で確保する
    Out = torch.empty(Q.shape, dtype=Q.dtype, device="cuda")

    # 因果マスクはprefill（Qがプロンプト全体）だけに掛ける
    # decodeのQは最後の1トークンで、Kのすべてのトークンを参照する
    is_causal = seq_len_q > 1

    stream = torch.cuda.current_stream()
    num_q_tiles = ct.cdiv(seq_len_q, TILE_M)
    # グリッド: (Qのタイルの枚数, Qのヘッドの数)
    fa2_grid = (num_q_tiles, num_q_heads)
    # fa2_kernel()の引数
    fa2_args = (Q, K, V, Out, qk_scale, seq_len_kv,
                num_q_heads, num_kv_heads, is_causal,
                TILE_M, TILE_N, head_dim)
    ct.launch(stream, fa2_grid, fa2_kernel, fa2_args)
    return Out

@ct.kernel
def fa2_kernel(
    # 15.2-2 カーネルの引数

    # 入出力の配列、倍率、KとVの系列長
    Q, K, V, Out, qk_scale, seq_len_kv,
    # コンパイル時の定数: ヘッドの数・因果マスクの有無・タイルのshape
    # TILE_Dはhead_dimと同じ値で、ヘッド次元のタイルの列数
    NUM_Q_HEADS: ConstInt, NUM_KV_HEADS: ConstInt, CAUSAL: ConstBool,
    TILE_M: ConstInt, TILE_N: ConstInt, TILE_D: ConstInt
):
    # このブロックは、Qのヘッドhead_q_idxのq_tile_idx番のタイルの出力を計算する
    # K・Vのタイルは先頭から1枚ずつ読む

    # 15.2-3 ループの前の準備

    # Qのタイルの番号とQのヘッドの番号
    q_tile_idx = ct.bid(0)
    head_q_idx = ct.bid(1)

    # GQA: このQのヘッドに対応するK・Vのヘッドの番号
    query_group_size = NUM_Q_HEADS // NUM_KV_HEADS
    head_kv_idx = head_q_idx // query_group_size

    # Qのタイルの各行のトークンの番号（因果マスクを掛けるprefillだけで作る）
    if CAUSAL:
        q_token_start = q_tile_idx * TILE_M
        # Qのタイルの末尾の行のトークンの番号
        q_token_last = q_token_start + TILE_M - 1
        # 各行に対応するQのトークンの番号を1次元配列 [TILE_M] で作る
        q_token_idx = ct.arange(TILE_M, dtype=ct.int32, start=q_token_start)
        # Kの番号と要素ごとに比べるため、列の軸を加えて [TILE_M, 1] にする
        q_token_idx = ct.expand_dims(q_token_idx, 1)
        # 横にTILE_N列へ広げて、タイルのshape [TILE_M, TILE_N] にそろえる
        q_token_idx = ct.broadcast_to(q_token_idx, (TILE_M, TILE_N))

    # Qのタイルのロード [TILE_M, TILE_D]
    q = ct.load(
        Q, index=(0, head_q_idx, q_tile_idx, 0),
        shape=(1, 1, TILE_M, TILE_D),
        padding_mode=ct.PaddingMode.ZERO
    ).reshape((TILE_M, TILE_D))

    # 処理したタイルまでの最大値m_i・指数の総和l_i・総和で割る前の出力o_i
    m_i = ct.full((TILE_M, 1), -math.inf, dtype=ct.float32)
    l_i = ct.full((TILE_M, 1), 0.0, dtype=ct.float32)
    o_i = ct.full((TILE_M, TILE_D), 0.0, dtype=ct.float32)

    # K・Vのタイルの総枚数
    num_kv_tiles = ct.cdiv(seq_len_kv, TILE_N)

    for kv_tile_idx in range(num_kv_tiles):
        # 15.2-4 ループの先頭: Kのトークン番号の計算とK・Vタイルのロード

        # このKのタイルの先頭のトークンの番号
        k_token_start = kv_tile_idx * TILE_N
        # 各列に対応するKのトークンの番号を1次元配列 [TILE_N] で作る
        k_token_idx = ct.arange(TILE_N, dtype=ct.int32, start=k_token_start)
        # Qの番号と比べるため、行の軸を加えて [1, TILE_N] にする
        k_token_idx = ct.expand_dims(k_token_idx, 0)
        # 縦にTILE_M行へ広げて、Qと同じshape [TILE_M, TILE_N] にそろえる
        k_token_idx = ct.broadcast_to(k_token_idx, (TILE_M, TILE_N))

        # prefillでKのタイルの先頭がQのタイルの末尾の行より後ろなら、ループを抜ける
        # それ以降のK・Vのタイルは、因果マスクですべて計算から除かれる
        if CAUSAL:
            if k_token_start > q_token_last:
                break

        # ct.mma(q, k, s)でQ Kᵀを計算するため、Kは転置した [TILE_D, TILE_N] で読む
        # order=(0, 1, 3, 2)で後ろの2つの軸を入れ替える
        k = ct.load(
            K, index=(0, head_kv_idx, 0, kv_tile_idx),
            shape=(1, 1, TILE_D, TILE_N),
            order=(0, 1, 3, 2), padding_mode=ct.PaddingMode.ZERO
        ).reshape((TILE_D, TILE_N))
        # Vのタイルのロード [TILE_N, TILE_D]
        v = ct.load(
            V, index=(0, head_kv_idx, kv_tile_idx, 0),
            shape=(1, 1, TILE_N, TILE_D),
            padding_mode=ct.PaddingMode.ZERO
        ).reshape((TILE_N, TILE_D))

        # 15.2-5 S = Q Kᵀとマスク

        # s: 倍率を掛けたスコアのタイル [TILE_M, TILE_N]
        # ct.mmaは積を第3引数に足し込むので、0で埋めたタイルを渡す
        s = ct.full((TILE_M, TILE_N), 0.0, dtype=ct.float32)
        s = ct.mma(q, k, s) * qk_scale

        # prefillはQより後ろのKの位置でsを −∞ にする
        # decodeはseq_len_kv以上の位置でsを −∞ にする
        if CAUSAL:
            mask = q_token_idx >= k_token_idx
        else:
            mask = k_token_idx < seq_len_kv
        neg_inf = ct.full((TILE_M, TILE_N), -math.inf, dtype=s.dtype)
        s = ct.where(mask, s, neg_inf)

        # 15.2-6 オンラインSoftmaxの更新

        # 式 (14.6) の処理したタイルまでの最大値の更新
        m_new = ct.maximum(m_i, ct.max(s, axis=-1, keepdims=True))
        # 式 (14.7)・(14.8) の補正係数
        alpha = ct.exp(m_i - m_new)
        # 式 (14.7)・(14.8) の和に使う、最大値を引いたスコアの指数
        p = ct.exp(s - m_new)

        # 式 (14.7) の指数の総和の更新
        l_i = l_i * alpha + ct.sum(p, axis=-1, keepdims=True)
        # 式 (14.8) の総和で割る前の出力の更新
        # 補正係数を掛けてから、pとVの積を足す
        o_i = o_i * alpha
        # ct.mmaに渡すため、pをvと同じ型（bfloat16）に変換して掛ける
        o_i = ct.mma(p.astype(v.dtype), v, o_i)
        m_i = m_new

    # 15.2-7 出力の正規化と書き出し

    # 式 (14.9): 最後に1回だけ指数の総和で割る
    o = o_i / l_i
    # float32で計算したoをOutの型（bfloat16）に変換して書き出す
    ct.store(
        Out, index=(0, head_q_idx, q_tile_idx, 0),
        tile=o.reshape((1, 1, TILE_M, TILE_D)).astype(Out.dtype)
    )

def forward(module, query, key, value, attention_mask, **kwargs):
    """TransformersのAttention層から呼ばれるAttention関数。

    引数の並びはTransformersのAttention層が指定する。
    query: Q、shapeは [1, num_q_heads, seq_len_q, head_dim]
    key・value: KとV、shapeは [1, num_kv_heads, seq_len_kv, head_dim]
    attention_mask: カーネル側で因果マスクを掛けるため使わない
    module・**kwargs（dropout・scalingなど）: 使わない
    戻り値: (出力, None)。出力のshapeは [1, seq_len_q, num_q_heads, head_dim]
    """
    # attentionを呼び、ヘッドとトークンの軸を入れ替えて返す
    Out = attention(query, key, value)

    # 第2戻り値（softmaxの結果）は推論で使わないためNoneを返す
    return Out.transpose(1, 2), None

if __name__ == "__main__":
    # 単体の突き合わせ: モデルと同じshapeの乱数でPyTorchのSDPAと比べる
    import torch.nn.functional as F
    from gpusensei.mini_infer import config

    # 何度実行しても同じ入力になるよう、乱数の種を固定する
    torch.manual_seed(0)

    # 確かめる (seq_len_q, seq_len_kv) の4組
    # - (17, 17): prefillでトークン数がタイル1枚（64）に満たない場合
    # - (128, 128): prefillでタイル（64）で割り切れる場合
    # - (4_097, 4_097): prefillで端のタイルがはみ出す場合
    #   （最後のタイルにトークンが1個だけ入る）
    # - (1, 4_097): decode（Qのトークンが1個）で端のタイルがはみ出す場合
    cases = [(17, 17), (128, 128), (4_097, 4_097), (1, 4_097)]
    for seq_len_q, seq_len_kv in cases:
        # 推論と同じ並びのQ・K・Vをconfig.pyの諸元で乱数生成する
        # - Q: prefillで軸を入れ替えた並びを再現するため、転置してから渡す
        # - K・V: 推論でも並びが詰まっているため、そのままの並びで作る
        Q = torch.randn(1, seq_len_q, config.NUM_Q_HEADS, config.HEAD_DIM,
                        device="cuda", dtype=torch.bfloat16)
        Q = Q.transpose(1, 2)
        K = torch.randn(1, config.NUM_KV_HEADS, seq_len_kv, config.HEAD_DIM,
                        device="cuda", dtype=torch.bfloat16)
        V = torch.randn(1, config.NUM_KV_HEADS, seq_len_kv, config.HEAD_DIM,
                        device="cuda", dtype=torch.bfloat16)

        # 因果マスクの有無を決める（prefillだけTrue、decodeはFalse）
        is_causal = seq_len_q > 1

        # PyTorchの既製のSDPAで参照用の出力を求める
        # enable_gqa=Trueにすると、K・VのヘッドをQのヘッド数まで複製せずに渡せる
        expected = F.scaled_dot_product_attention(
            Q, K, V, is_causal=is_causal, enable_gqa=True)

        # 自作のattentionの出力とSDPAの出力の差が許容誤差に収まるかを確かめる
        # 許容誤差は第12章と同じ値にする
        torch.testing.assert_close(attention(Q, K, V), expected,
                                   atol=3 * 2**-6, rtol=0)
        print(f"seq_len_q={seq_len_q:>4} seq_len_kv={seq_len_kv:>4}: "
              "PyTorchのSDPAと一致（許容誤差 atol=3 * 2**-6）")
```
:::

### 15.2.6 SDPAとの突き合わせ

推論に差し込む前に、全文の末尾の `if __name__ == "__main__":` で、端のタイルが配列をはみ出す長さも含めて、`attention` の出力をPyTorchのSDPAと比べます。

```bash
cd ~/gpu-sensei-cuTile/chapters/part4/15-flash-attention-impl/code
python cutile_fa2_attn.py
```

すべてのケースでSDPAとの差が許容誤差に収まると、エラーなく終わります。

## 15.3 DRAMへのリクエスト量と推論でのprefillの時間

### 15.3.1 カーネル単体のDRAMへのリクエスト量と時間

$S$ と $P$ の往復を無くしたことで、カーネル1回のDRAMへのリクエスト量と時間がどれだけ縮んだかを、第13章と同じ測り方で見ます。第13章でナイーブなAttentionを測ったNsight Compute（ncu）で、`fa2_kernel` を1回だけ呼び出すスクリプト `fa2_attention_once.py` を測ります。

第13章の `naive_attention_once.py` をコピーして、次の行を替えます。定数や入力の作成、カーネルの呼び出し方は第13章と同じです。

```python:chapters/part4/15-flash-attention-impl/code/fa2_attention_once.py
"""FlashAttention-2を1回呼び、ncuに時間とDRAMへのリクエスト量を測らせる。"""

# ……

# 本書の第15章で作ったFlashAttention-2のAttention
from gpusensei.ch15.cutile_fa2_attn import attention
# ……

# 15.3-1 入力を作り、ncuに測らせるAttentionを1回呼ぶ
```

`fa2_attention_once.py` の全文は次のとおりです。

:::details chapters/part4/15-flash-attention-impl/code/fa2_attention_once.py
```python:chapters/part4/15-flash-attention-impl/code/fa2_attention_once.py
"""FlashAttention-2を1回呼び、ncuに時間とDRAMへのリクエスト量を測らせる。"""

import torch

# 本書の第15章で作ったFlashAttention-2のAttention
from gpusensei.ch15.cutile_fa2_attn import attention
# LLM-jp-4.2 8Bのヘッド数とヘッド次元を定義したmini-inferの設定
from gpusensei.mini_infer import config

# 15.3-1 入力を作り、ncuに測らせるAttentionを1回呼ぶ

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
:::

時間とDRAMへのリクエスト量（メトリック `lts__t_bytes.sum`）の2つを測るセクションファイル `code/sections/BookValues.section` は第13章と同じもので、クロックを固定する設定ファイル `config.ncu-cfg` は第7章と同じものです。どちらも `code` ディレクトリにあり、ncuは実行したディレクトリの `config.ncu-cfg` を読み込みます。

```bash
cd ~/gpu-sensei-cuTile/chapters/part4/15-flash-attention-impl/code
ncu --section-folder sections --section BookValues python fa2_attention_once.py
```

出力の「時間」（ms）と「DRAMへのリクエスト量」（Gbyte）の行に、2つの値が表示されます。ncuはカーネル1回の実行時間を測るので、初回のコンパイルの時間は入りません。ナイーブな実装とFlashAttention-2のカーネルについて、時間とDRAMへのリクエスト量を比べます。どちらも系列長4,096トークンの1層分（$Q$ のヘッド32本）のAttentionで、ナイーブな実装の時間は第13章で測った4回のカーネル起動の合計、DRAMへのリクエスト量は第13章で4回のカーネル起動を測ったncuの出力のうちDRAMへのリクエスト量の指標を4回の起動で足した値です。

| 実装 | 時間 | DRAMへのリクエスト量 |
|---|---:|---:|
| ナイーブな実装 | 47 ms | 13 GB |
| FlashAttention-2 | 2.4 ms | 2.25 GB |

ナイーブな実装と比べると、DRAMへのリクエスト量は約6分の1、時間は約20分の1に縮みました。FlashAttention-2のリクエスト量は、第14章の式 (14.11) による見積もり2.2 GBに対して、実測は2.25 GBと同程度の値となりました。この結果から、FlashAttention-2に残るリクエスト量は式 (14.11) が数える $K$ と $V$ の読み直し、$Q$ の読み込み、出力の書き込みで説明でき、$S$ と $P$ の読み書きはSMの中の計算に置き換わって実測でも残っていないことが分かります。リクエスト量が減ったのは、この $S$ と $P$ の削減に加えて、$Q$ の読み直しも無くなり、残る $K$ と $V$ の読み直しも因果マスクで計算するタイルの割合 $(N_b + 1)/(2 N_b)$ である約半分に減るためです。

時間については、第13章の予測から、ナイーブな実装では $S$ と $P$ の読み書きだけで、4回のカーネル起動の時間の少なくとも約半分を占めると見積もれます。FlashAttention-2では、この読み書きに加えて、$Q$ の読み直しと、$K$ と $V$ の読み直しの約半分も無くなります。ナイーブな実装で時間を左右していたDRAMとの読み書きを減らすとAttentionの時間が大きく縮むことが、この実測で確かめられました。

### 15.3.2 推論でのprefillの時間

`cutile_fa2_attn` をmini-inferへ組み込み、LLM-jp-4.2 8Bでのprefillの時間を計測します。`mini-infer/engine.py` の対応表 `ATTN_MODULES` に、キー `"cutile_fa2_attn"` とモジュールパス `"gpusensei.ch15.cutile_fa2_attn"` の対応を追加します。

```python
ATTN_MODULES = {
    # --------------------------------------------------
    # 第12章からの変更点:
    # 前の行の末尾にカンマを足し、FlashAttention-2のモジュールを追加する
    "cutile_naive_attn": "gpusensei.ch12.cutile_naive_attn",
    "cutile_fa2_attn": "gpusensei.ch15.cutile_fa2_attn"
    # --------------------------------------------------
}
```

`mini-infer/config.py` の `ATTN_NAME` を `"cutile_fa2_attn"` に、プロンプトのトークン数を指定する `NUM_PROMPT_TOKENS` を `4096` に書き換えます。

```python
ATTN_NAME = "cutile_fa2_attn"
NUM_PROMPT_TOKENS = 4096
```

次のコマンドを実行します。

```bash
cd ~/gpu-sensei-cuTile
python mini-infer/bench_speed.py
```

出力の `Run 1`〜`Run 3` の行にprefillの時間が表示され、本書の計測環境では3回とも約1.1秒になります。表示されるprefillの時間は実行するマシンによって変わります。第12章で測ったナイーブな実装の4,096トークンのprefillは約2.5秒だったので、半分以下に縮みました。カーネル単体では約20分の1でしたが、ナイーブな実装のprefillでAttentionが占めていたのは約6割（第13章）で、線形層などの残りは変わらないため、prefill全体では半分以下にとどまります。既製の `sdpa`（第12章で約1.0秒）とも、ほぼ同じ水準に届いています。

### 15.3.3 prefillのカーネル時間の内訳

4,096トークンのprefill 1回のカーネル時間に占めるAttentionの割合を、第13章で使った `profile_step.py` で測ります。`mini-infer/config.py` の `NUM_PROMPT_TOKENS` は `4096` のままにし、Attentionのカーネルを絞り込む `PROFILED_ATTN_KERNELS` だけを次のように書き換えます。

```python
PROFILED_ATTN_KERNELS = ("fa2_kernel",)
```

続いて、引数 `prefill` を指定して `profile_step.py` を実行します。

```bash
python mini-infer/profile_step.py prefill
```

出力の表の `fa2_kernel` で始まる行の `# of Calls` の欄が、層の数と同じ32になります。図15.8は、プロンプトが4,096トークンのprefill 1回でのカーネル時間の内訳を、第13章のナイーブな実装とFlashAttention-2で比較したグラフです。なお、ncuはクロックを固定してカーネル1回を測るので、この図のAttentionの時間は15.3.1項の値の32倍とは一致しません。

![図15.8 ナイーブな実装とFlashAttention-2のprefill 1回のカーネル時間の内訳（4,096トークンのプロンプト）](images/15-flash-attention-impl/flash-attention-impl-prefill-breakdown.png)

ナイーブな実装ではAttentionが1,500 ms（60%）を占めていましたが、FlashAttention-2では67 ms（6.3%）まで減りました。Attentionはprefillのボトルネックではなくなり、残りの大半は線形層になりました。

## 参考文献

- [1] Tri Dao. "[FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)". arXiv:2307.08691, 2023（*ICLR*, 2024）.
