# 第12章 ナイーブなAttentionの実装

Attentionの数式をcuTile Pythonでナイーブに実装し、第11章のmini-inferに差し込みます。本章では以下のトピックを解説します。

- Attentionの処理の流れ
- 自作Attentionの差し込み口
- ナイーブなAttentionのカーネル
- 単体でのSDPAとの突き合わせ
- 推論での差し替えとカーネルの記録
- 既製のSDPAとの速さの比較

---

## 12.1 Attentionの処理の流れ

第11章のmini-inferでは、Attentionの計算を既製のSDPAに任せました。本章では、この計算をAttentionの数式どおりにcuTile Pythonのカーネルで書きます。

ナイーブな実装は、次のAttentionの数式を4つの計算に分け、4回のカーネル起動に1つずつ割り当てます。

$$ \mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d}}\right) V \tag{9.1} $$

4つの計算は次のとおりです。

1. QとKᵀの行列積: $S = QK^{\top}$
2. $1/\sqrt{d}$ の倍率と因果マスク（因果マスクはprefillのときだけ）: $S' = S / \sqrt{d} + M$
3. 行ごとのsoftmax: $P = \mathrm{softmax}(S')$
4. PとVの行列積: $\mathrm{Out} = PV$

$M$ は第9章で定めた因果マスクで、decodeでは足しません。$S'$ は第9章で定めた、倍率と因果マスクを掛けたあとのスコア行列であり、$S$ と同じ大きさで、$S$ と同じ配列に上書きします。

第10章のステップ2（$\sqrt{d}$ での除算・マスク・softmax）を、倍率と因果マスクのカーネルと第8章のsoftmaxのカーネルの2回に分けて起動します。

softmaxには第8章の `fused_softmax_kernel` をそのまま使えます。新しく書くカーネルは以下のとおりです。

- `scale_mask_kernel` : 行列積の結果 $S$ に $1/\sqrt{d}$ を掛け、因果マスクの位置を $-\infty$ にして $S'$ を書くカーネル
- `batch_matmul_kernel` : 第6章の `matmul_kernel` を、Transformersが渡すQ・K・Vの形（K/Vのヘッドごとの行列・bfloat16）に合わせて書き換えた行列積のカーネル

行列積では出力のタイル1枚ずつを独立に計算できますが、第8章のsoftmaxは行全体の最大値と総和を求めるため、対象の1行全体を読む必要があります。行列積とsoftmaxを別のカーネルで実行するため、前のカーネルがスコア行列Sと確率行列Pの全体をグローバルメモリへ書き出し、次のカーネルが読み戻します。4回のカーネル起動の読み書きを図12.1に示します。

![図12.1 ナイーブなAttentionの4回のカーネル起動と、グローバルメモリの読み書き](images/12-mini-infer-naive/mini-infer-naive-four-launches.png)

第9章の記号と変数名の対応関係は以下のとおりです。

- $H_q$ : `num_q_heads`
- $T_q$ : `seq_len_q`
- $T_k$ : `seq_len_kv`

SとPの要素数は `num_q_heads` $\times$ `seq_len_q` $\times$ `seq_len_kv` であり、prefillでは `seq_len_q` と `seq_len_kv` がどちらもプロンプト長になるため、SとPの大きさがプロンプトの長さの2乗で増えます。

## 12.2 自作Attentionの差し込み口

本章で使うAttentionの名前は `mini-infer/config.py` の `ATTN_NAME` に書きます。`mini-infer/engine.py` の `Engine.__init__`（11.2-3）がその名前を `from_pretrained` の引数 `attn_implementation` に渡します。TransformersのAttention層はその名前で登録された関数を呼んでAttentionを計算します。

実装のファイルは `chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py` で、本章のAttentionの名前はファイル名と同じ `"cutile_naive_attn"` です。`ATTN_NAME` が `"sdpa"`（既製のSDPA）でないときだけ、`Engine.__init__` が `load_attention` を呼んで登録します。

次の図12.2は、モデルの読み込み時に、本章のモジュールの `forward` がTransformersに登録されるまでの呼び出しを示します。

![図12.2 モデルの読み込み時の呼び出し（forwardの登録）](images/12-mini-infer-naive/mini-infer-naive-call-load.png)

次の図12.3は、prefillとdecodeそれぞれの推論時の呼び出しを示します。どちらでも、TransformersのAttention層（`LlamaAttention`）から呼ばれる関数が、既製の `sdpa` からモジュールの `forward`（12.2-2）に替わります。

![図12.3 推論の実行時の呼び出し（prefillとdecode）](images/12-mini-infer-naive/mini-infer-naive-call-infer.png)

`engine.py` の末尾にある対応表 `ATTN_MODULES` と `load_attention`（12.2-1）は次のとおりです。

```python:mini-infer/engine.py
# config.pyのATTN_NAMEに書く名前と、その実装を置いた本書のモジュールの対応表
ATTN_MODULES = {
    "cutile_naive_attn": "gpusensei.ch12.cutile_naive_attn"
}

def load_attention(attn_name):
    # 12.2-1 モジュールを読み込み、forwardをTransformersに登録する
    attn_module = importlib.import_module(ATTN_MODULES[attn_name])
    AttentionInterface.register(attn_name, attn_module.forward)
```

本章のモジュールの `forward`（12.2-2）は次のとおりです。

```python:chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py
def forward(module, query, key, value, attention_mask, **kwargs):
    """TransformersのAttention層から呼ばれるAttention関数。

    引数の並びはTransformersのAttention層が指定する。
    query: Q、shapeは [1, num_q_heads, seq_len_q, head_dim]
    key・value: KとV、shapeは [1, num_kv_heads, seq_len_kv, head_dim]
    attention_mask: カーネル側で因果マスクを掛けるため使わない
    module・**kwargs（dropout・scalingなど）: 使わない
    戻り値: (出力, None)。出力のshapeは [1, seq_len_q, num_q_heads, head_dim]
    """
    # 12.2-2 attentionを呼び、軸を入れ替えて返す
    Out = attention(query, key, value)

    # 第2戻り値（softmaxの結果）は推論で使わないためNoneを返す
    return Out.transpose(1, 2), None
```

TransformersのAttention層は最初の5つの引数（`module`・`query`・`key`・`value`・`attention_mask`）を位置で渡すので、`forward` は使わない `module`・`attention_mask`・`kwargs` も受け取ります。`forward` が呼ぶ `attention` は4回のカーネル起動でAttentionを計算する関数で、詳細は12.3節で解説します。

## 12.3 ナイーブなAttentionのカーネル

`forward` が呼ぶ `attention` と、それが起動するカーネルを、カーネル起動ごとに見ていきます。

### 12.3.1 カーネルに渡す配列の準備

`attention` が受け取るテンソルのshapeは以下のとおりです。

- Q : [1, num_q_heads, seq_len_q, head_dim]
- K・V : [1, num_kv_heads, seq_len_kv, head_dim]

上記のshapeの表示に現れる変数の詳細は以下のとおりです。

- `num_q_heads` : Qのヘッドの数
- `num_kv_heads` : K/Vのヘッドの数
- `head_dim` : ヘッド次元
- `seq_len_q` : この呼び出しで渡すQのトークン数
- `seq_len_kv` : K・Vのトークン数

これらの変数の値は次のとおりです。

- `seq_len_q` : prefillではプロンプト長、decodeのtステップ目では1
- `seq_len_kv` : prefillではプロンプト長、decodeのtステップ目ではプロンプト長 + t
- 以下はLLM-jp-4.2 8B固有の値
	- `num_q_heads` : 32
	- `num_kv_heads` : 8
	- `head_dim` : 128

戻り値 `Out` はQと同じ [1, num_q_heads, seq_len_q, head_dim] のshapeです。

実装は `chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py` の1つのファイルです。先頭のimportと定数の定義（12.3-1）は次のとおりです。

```python:chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py
# 12.3-1 モジュールとカーネルをimportし、定数の型を定義する
import math

import cuda.tile as ct
import torch

# 第8章の融合したsoftmaxのカーネル
from gpusensei.ch08.softmax_fused_tile import fused_softmax_kernel

# コンパイル時に決まる定数の型
ConstInt = ct.Constant[int]
ConstBool = ct.Constant[bool]

# Sを分割するタイルの行数（Sの行はQのトークン）
TILE_M = 64
# Sを分割するタイルの列数（Sの列はKのトークン）
TILE_N = 64
```

同じK・Vを共有する4本のQを縦に並べる配置を図12.4に示します。

![図12.4 同じK・Vを共有する4本のQを縦に並べる配置](images/12-mini-infer-naive/mini-infer-naive-grouped-views.png)

GQAでは、K/Vのヘッド1本を共有する複数のQのヘッドがどれも同じK・Vと掛けます。そこで、K/Vのヘッド1本を共有するQのヘッドの行列 `[seq_len_q, head_dim]` を縦に並べて1枚の行列として見れば、K・Vを複製せずにK/Vのヘッド1本につき1枚の行列積で済みます（LLM-jp-4.2 8Bでは4本のQのヘッドを縦に並べた `[4 × seq_len_q, head_dim]` の行列になります）。ただし、掛ける相手の $K^\top$（2つ目の行列積では $V$）はK/Vのヘッドごとに異なるため、K/Vのヘッドごとの行列を1枚の2次元行列にはまとめられません。そこで、行列の枚数の軸を足した行列積のカーネルを使い、K/Vのヘッド数分（LLM-jp-4.2 8Bでは8本分）の行列積を1回のカーネル起動でまとめて計算します。

Qのヘッドは共有するK/Vのヘッドごとにまとまって並んでいるので、ヘッドの順を並べ替えずにshapeを変えるだけで、K/Vのヘッドごとに縦に並んだ1枚の行列になります。S・P・Outの配列はヘッドごとの行列のまま確保し、行列積には同じメモリを縦に並べたshapeで見る `view` を渡します。

配列の確保とviewの準備（12.3-2）は次のとおりです。

```python:chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py
def attention(Q, K, V):
    """GQAのAttentionを計算してOutを返す。

    Q: shapeは [1, num_q_heads, seq_len_q, head_dim]
    K・V: shapeは [1, num_kv_heads, seq_len_kv, head_dim]
    軸は順に:
      0: バッチ（常に1）
      1: ヘッド（Qはnum_q_heads、K・Vはnum_kv_heads）
      2: トークン（Qはseq_len_q、K・Vはseq_len_kv）
      3: ヘッド次元（head_dim）
    戻り値: Out、shapeは [1, num_q_heads, seq_len_q, head_dim]
    """
    # 12.3-2 S・P・Outを確保し、Q・K・Vとともに行列積に渡すshapeにする

    _, num_q_heads, seq_len_q, head_dim = Q.shape
    _, num_kv_heads, seq_len_kv, _ = K.shape

    # 1/√dの倍率（dはヘッド次元 head_dim）
    qk_scale = 1.0 / math.sqrt(head_dim)

    # 因果マスクを掛けるかどうかのフラグ
    # - prefill（seq_len_q > 1）: Qより後ろのKに因果マスクを掛けるためTrue
    # - decode（seq_len_q == 1）: 最後の1トークンが過去の全Kを参照するためFalse
    is_causal = seq_len_q > 1

    # S（Q Kᵀの結果）とP（softmaxの結果）をbfloat16で確保する
    # バッチの軸を除いた3次元にする
    S = torch.empty((num_q_heads, seq_len_q, seq_len_kv),
                    dtype=Q.dtype, device="cuda")
    P = torch.empty((num_q_heads, seq_len_q, seq_len_kv),
                    dtype=Q.dtype, device="cuda")
    # 出力OutをQと同じshape・型で、並びが詰まった配列として確保する
    # torch.empty_likeを使うとprefillのQの並びを引き継ぎ、Out.viewがエラーになる
    Out = torch.empty(Q.shape, dtype=Q.dtype, device="cuda")

    # K/Vのヘッド1本を共有するQのヘッドの本数（LLM-jp-4.2 8Bでは32 ÷ 8 = 4本）
    query_group_size = num_q_heads // num_kv_heads
    # 共有するQのヘッドを縦に並べたときの行数
    num_grouped_rows = query_group_size * seq_len_q
    # 同じK・Vを共有するQのヘッドを縦に並べる
    # Q_grouped: [num_kv_heads, num_grouped_rows, head_dim]
    Q_grouped = Q.reshape(num_kv_heads, num_grouped_rows, head_dim)

    # Kからバッチの軸を除いた [num_kv_heads, seq_len_kv, head_dim] を作る
    K_heads = K.reshape(num_kv_heads, seq_len_kv, head_dim)
    # Kのトークンとヘッド次元の軸を入れ替えてKᵀを作る（コピーは起きない）
    K_transposed = K_heads.transpose(1, 2)
    # Vからバッチの軸を除いた [num_kv_heads, seq_len_kv, head_dim] を作る
    V_heads = V.reshape(num_kv_heads, seq_len_kv, head_dim)

    # S・P・Outと同じメモリを縦に並べたshapeで見るviewを作る（コピーしない）
    S_grouped = S.view(num_kv_heads, num_grouped_rows, seq_len_kv)
    P_grouped = P.view(num_kv_heads, num_grouped_rows, seq_len_kv)
    Out_grouped = Out.view(num_kv_heads, num_grouped_rows, head_dim)
```

12.3-2のうち、Qを縦に並べるのは次の `reshape` の行です。

```python:chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py
def attention(Q, K, V):
    # ……
    # 同じK・Vを共有するQのヘッドを縦に並べる
    # Q_grouped: [num_kv_heads, num_grouped_rows, head_dim]
    Q_grouped = Q.reshape(num_kv_heads, num_grouped_rows, head_dim)
```

TransformersのAttention層が渡すQは、prefillでは軸を入れ替えた並びで渡されるため `reshape` が詰め直したコピーを作り、decodeでは隙間なく並んだまま渡されるためコピーしません。

SとPは、バッチの大きさが常に1なのでその軸を除き、3次元 [num_q_heads, seq_len_q, seq_len_kv] で確保します。

SとPは、Qと同じbfloat16で確保します。入力がbfloat16でも、行列積の足し込みは第6章と同じくFP32で行います。第8章のsoftmaxの計算もFP32で行い、SとPへ書くときにbfloat16へ丸めます。

### 12.3.2 カーネル起動1（S = QKᵀ）

カーネル起動1（S = QKᵀ）に渡す配列は以下のとおりです。

- `Q_grouped` : 同じK・Vを共有するQのヘッドを縦に並べたもの（入力）
	- shape: [num_kv_heads, num_grouped_rows, head_dim]
- `K_transposed` : Kのトークンとヘッド次元の軸を入れ替えた $K^\top$（入力）
	- shape: [num_kv_heads, head_dim, seq_len_kv]
- `S_grouped` : スコア行列SをK/Vのヘッドごとに、Qのヘッドを縦に並べたshapeで見るview（出力）
	- shape: [num_kv_heads, num_grouped_rows, seq_len_kv]

次の図12.5は、12.3-2の `Q.reshape` で縦に並べた行列をカーネル起動1（12.3-3）のタイルサイズ（`TILE_M`・`TILE_N` はどちらも64）で分割した枚数を示しています。足し込む軸のヘッド次元（128）は分割せず、1枚のタイルにします。

![図12.5 縦に並べたQとKᵀのタイル割り](images/12-mini-infer-naive/mini-infer-naive-spec-tiles.png)

カーネル起動1（12.3-3）では、3次元グリッド `qk_matmul_grid` の各ブロックに `ct.bid(0)`・`ct.bid(1)`・`ct.bid(2)` の値が割り当たります。図12.6は、これらの値と、各ブロックが計算するSのタイルの対応を示しています。各ブロックは独立して実行されます。

![図12.6 カーネル起動1（S = QKᵀ）のグリッドとct.bid()の割り当て](images/12-mini-infer-naive/mini-infer-naive-bid-tiles.png)

図12.6の1つのブロックが読み書きする配列は次の図12.7のとおりです。

![図12.7 カーネル起動1（S = QKᵀ）のグリッドと、読む配列・書く配列](images/12-mini-infer-naive/mini-infer-naive-launch-1.png)

コードは次のとおりです。

```python:chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py
def attention(Q, K, V):
    # ……（12.3-2のコード）

    # 12.3-3 カーネル起動1: S = Q Kᵀ（batch_matmul_kernel）
    stream = torch.cuda.current_stream()
    # S_groupedの行（num_grouped_rows）をTILE_M行ずつに分割したタイルの数
    num_grouped_row_tiles = ct.cdiv(num_grouped_rows, TILE_M)
    # Sの列（seq_len_kv）をTILE_N列ずつに分割したタイルの数
    num_s_col_tiles = ct.cdiv(seq_len_kv, TILE_N)
    # グリッド: K/Vのヘッド数（行列の枚数） × 行タイル数 × 列タイル数
    qk_matmul_grid = (num_kv_heads, num_grouped_row_tiles, num_s_col_tiles)
    # batch_matmul_kernel()の引数
    # 足し込む軸はヘッド次元（head_dim）の全部なので、TILE_Kにhead_dimを渡す
    qk_matmul_args = (Q_grouped, K_transposed, S_grouped,
                      TILE_M, TILE_N, head_dim)
    ct.launch(stream, qk_matmul_grid, batch_matmul_kernel, qk_matmul_args)
```

タイルの枚数は切り上げなので、端のタイルがSからはみ出した分は `ct.store` で書き込まれません（カーネル起動2（倍率と因果マスク）・カーネル起動3（P = softmax($S'$)）・カーネル起動4（Out = PV）も同じです）。読むときに配列からはみ出した分は、`batch_matmul_kernel` が第6章の `matmul_kernel` と同じく0で埋めて読みます。

カーネル起動1とカーネル起動4（Out = PV）で呼ぶ `batch_matmul_kernel`（12.3-4）では、グリッドの軸の1つを行列の番号に使うことで、K/Vのヘッドの数（LLM-jp-4.2 8Bでは8枚）の行列のブロックが1回の起動で並列に実行されます。ヘッドごとに分けて起動すると、Pythonの側で起動をヘッドの数だけくり返すことになります。

ループの中で `ct.mma` を使って積を足し込む処理は第6章の `matmul_kernel` と同じで、`batch_matmul_kernel` で変えたのは次の2点です。

- 配列の先頭に行列の枚数の軸が1つ増えたので、`ct.bid(0)` で行列の番号を取り、読むときに枚数の軸を落として2次元にし、書くときに戻します
- 入力がbfloat16のため第6章にあったTF32への変換を行わず、FP32で累積した結果を出力配列の型へ変換して書き込みます

```python:chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py
@ct.kernel
def batch_matmul_kernel(
    A, B, C,
    TILE_M: ConstInt, TILE_N: ConstInt, TILE_K: ConstInt
):
    # 12.3-4 第6章のmatmul_kernelに、行列の枚数の軸を足した行列積

    # A: 入力行列、shapeは [枚数, M, K]
    # B: 入力行列、shapeは [枚数, K, N]
    # C: 出力行列、shapeは [枚数, M, N]

    # --------------------------------------------------
    # 第6章からの変更点:
    # 担当するK/Vのヘッドの行列番号と、Cのタイル位置を取る
    matrix_idx = ct.bid(0)
    c_row_tile_idx = ct.bid(1)
    c_col_tile_idx = ct.bid(2)
    # --------------------------------------------------

    # 積和を累積するFP32のタイルを0で用意する
    acc = ct.full((TILE_M, TILE_N), 0.0, dtype=ct.float32)

    # KをTILE_Kずつに分割したタイルの枚数（ループの回数）
    num_k_tiles = ct.cdiv(A.shape[-1], TILE_K)

    # K方向のループ: AとBのタイルを読み、積和する
    for k in range(num_k_tiles):
        # --------------------------------------------------
        # 第6章からの変更点:
        # ct.mmaに渡すため、AとBを3次元で読み、枚数の軸を落として2次元へ直す

        # 積和の結果を変えないよう、Kの端のはみ出しは0で埋めて読む
        # Aのタイル [1, TILE_M, TILE_K]
        a_tile = ct.load(
            A, index=(matrix_idx, c_row_tile_idx, k),
            shape=(1, TILE_M, TILE_K),
            padding_mode=ct.PaddingMode.ZERO
        )
        a_tile = a_tile.reshape((TILE_M, TILE_K))

        # Bのタイル [1, TILE_K, TILE_N]
        b_tile = ct.load(
            B, index=(matrix_idx, k, c_col_tile_idx),
            shape=(1, TILE_K, TILE_N),
            padding_mode=ct.PaddingMode.ZERO
        )
        b_tile = b_tile.reshape((TILE_K, TILE_N))
        # --------------------------------------------------

        # --------------------------------------------------
        # 第6章からの変更点:
        # bfloat16のままTensor Coreで掛けるため、第6章のTF32への変換を外す
        # --------------------------------------------------

        # a_tileとb_tileの積をaccへ足し込む（Tensor Coreの命令）
        acc = ct.mma(a_tile, b_tile, acc)

    # --------------------------------------------------
    # 第6章からの変更点:
    # 枚数の軸を3次元へ戻し、FP32のaccをCの型（bfloat16）へ変換して書く
    # Cの端からはみ出した要素はct.storeが捨てる
    ct.store(
        C, index=(matrix_idx, c_row_tile_idx, c_col_tile_idx),
        tile=acc.reshape((1, TILE_M, TILE_N)).astype(C.dtype)
    )
    # --------------------------------------------------
```

### 12.3.3 カーネル起動2（倍率と因果マスク）

カーネル起動2（倍率と因果マスク）に渡す配列は以下のとおりです。

- `S` : カーネル起動1が $QK^\top$ を書いた、Qのヘッドごとのスコア行列（入出力）
	- shape: [num_q_heads, seq_len_q, seq_len_kv]

SをQのヘッドごとに分けた形（Qのヘッドを縦に並べる前の形）のまま渡すのは、因果マスクを掛ける位置をQのトークンの番号で決めるためです。Qのヘッドを縦に並べた `S_grouped` では、行の番号がQのトークンの番号になりません。

カーネル起動2（12.3-5）のグリッドと、読み書きする配列は次の図12.8のとおりです。

![図12.8 カーネル起動2（倍率と因果マスク）のグリッドと、読む配列・書く配列](images/12-mini-infer-naive/mini-infer-naive-launch-2.png)

コードは次のとおりです。

```python:chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py
def attention(Q, K, V):
    # ……（12.3-3までのコード）

    # 12.3-5 カーネル起動2: Sに1/√dを掛けてマスクする

    # Sの行（seq_len_q）をTILE_M行ずつに分割したタイルの数
    num_s_row_tiles = ct.cdiv(seq_len_q, TILE_M)
    # グリッド: Qのヘッド数 × Sの行タイル数 × Sの列タイル数
    scale_mask_grid = (num_q_heads, num_s_row_tiles, num_s_col_tiles)
    # scale_mask_kernel()の引数
    scale_mask_args = (S, qk_scale, is_causal, TILE_M, TILE_N)
    ct.launch(stream, scale_mask_grid, scale_mask_kernel, scale_mask_args)
```

各ブロックは読んだタイルと同じ位置へだけ書き戻すため、ほかのブロックが読み書きする場所と重なりません。そのため、別の出力配列を用意せずに同じSへ $S'$ を上書きできます。

カーネル起動2で呼ばれる倍率とマスクのカーネル（12.3-6）では、prefillとdecodeで因果マスクの有無が分かれます。

prefillではKVキャッシュが空の状態からプロンプトのトークンを一度に渡すため、`seq_len_q` と `seq_len_kv` が等しく、Qの行の番号がそのまま文の中のトークンの番号になります。そのため、倍率とマスクのカーネルではグローバルメモリ上のマスク配列を別に読まなくても、Qのトークン番号とKのトークン番号を比べるだけで因果マスクの位置を決められます。

![図12.9 12.3-6のscale_mask_kernelのブロックが処理する端のタイル3枚（prefill）](images/12-mini-infer-naive/mini-infer-naive-scale-mask-prefill.png)

![図12.10 12.3-6のscale_mask_kernelで1つのブロックが処理するタイル（decode）](images/12-mini-infer-naive/mini-infer-naive-scale-mask-decode.png)

図12.9のprefillでは、`seq_len_q` と `seq_len_kv` が等しいSの中で、対角線より右上（Kのトークン番号が大きい位置）が因果マスクで $-\infty$ になります。一方、図12.10のdecodeではSの行が1行だけで、その行のSからはみ出していない要素はマスクせず、$1/\sqrt{d}$ を掛けた値を $S'$ としてそのまま書き戻します。

コードは次のとおりです。

```python:chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py
@ct.kernel
def scale_mask_kernel(S, qk_scale, CAUSAL: ConstBool,
                      TILE_M: ConstInt, TILE_N: ConstInt):
    # 12.3-6 Sのタイルに1/√dを掛け、因果マスクの位置を −∞ にする

    # S: shapeは [num_q_heads, seq_len_q, seq_len_kv]
    # qk_scale: Pythonのfloat
    # グリッドから、担当するQのヘッド・行タイル・列タイルの番号を取る
    head_idx = ct.bid(0)
    s_row_tile_idx = ct.bid(1)
    s_col_tile_idx = ct.bid(2)
    # Sは3次元のまま、1ヘッド分のタイル [1, TILE_M, TILE_N] を読む
    # 端のタイルがSからはみ出した分は0で埋めて読み、書き戻すときに捨てられる
    s = ct.load(
        S, index=(head_idx, s_row_tile_idx, s_col_tile_idx),
        shape=(1, TILE_M, TILE_N), padding_mode=ct.PaddingMode.ZERO
    )
    # 先頭のQのヘッドの軸（長さ1）を落とし、2次元 [TILE_M, TILE_N] にする
    s = s.reshape((TILE_M, TILE_N))
    # タイルsの各要素に1/√dの倍率を掛ける（結果はFP32になる）
    s = s * qk_scale

    # prefill（CAUSALが真）では、Qより後ろのKのトークンに因果マスクを掛ける
    if CAUSAL:
        # このタイルの先頭の行に対応するQのトークンの番号を求める
        q_token_start = s_row_tile_idx * TILE_M
        # 各行に対応するQのトークンの番号を1次元配列 [TILE_M] で作る
        q_token_idx = ct.arange(TILE_M, dtype=ct.int32, start=q_token_start)
        # Kの番号と要素ごとに比べるため、列の軸を加えて [TILE_M, 1] にする
        q_token_idx = ct.expand_dims(q_token_idx, 1)
        # 横にTILE_N列へ広げて、タイルのshape [TILE_M, TILE_N] にそろえる
        q_token_idx = ct.broadcast_to(q_token_idx, (TILE_M, TILE_N))

        # このタイルの先頭の列に対応するKのトークンの番号を求める
        k_token_start = s_col_tile_idx * TILE_N
        # 各列に対応するKのトークンの番号を1次元配列 [TILE_N] で作る
        k_token_idx = ct.arange(TILE_N, dtype=ct.int32, start=k_token_start)
        # Kの番号にも、Qの番号と比べるため行の軸を加えて [1, TILE_N] にする
        k_token_idx = ct.expand_dims(k_token_idx, 0)
        # 縦にTILE_M行へ広げて、Qと同じshape [TILE_M, TILE_N] にそろえる
        k_token_idx = ct.broadcast_to(k_token_idx, (TILE_M, TILE_N))

        # Qのトークン番号がKのトークン番号以上の位置を残すマスクを作る
        mask = q_token_idx >= k_token_idx
        # 因果マスクを掛ける位置に入れる −∞ のタイルを作る
        neg_inf = ct.full((TILE_M, TILE_N), -math.inf, dtype=s.dtype)
        # 残す位置はsの値、因果マスクの位置は −∞（softmaxで0になる）を選ぶ
        s = ct.where(mask, s, neg_inf)

    # Sと同じ3次元のshape [1, TILE_M, TILE_N] に戻す
    s = s.reshape((1, TILE_M, TILE_N))
    # FP32になった結果をSの型（bfloat16）へ戻し、Sの同じ位置へ書き戻す
    ct.store(S, index=(head_idx, s_row_tile_idx, s_col_tile_idx),
             tile=s.astype(S.dtype))
```

式 $S' = S / \sqrt{d} + M$ の $+M$ は、コードでは `ct.where` で因果マスクの位置を $-\infty$ にする処理にあたります。

`ConstBool` は真偽値をコンパイル時の定数として渡す型です。`CAUSAL` は2通りしかなく値ごとに1回コンパイルすれば済むため、`TILE_M`・`TILE_N` と同じくコンパイル時の定数にします。

PyTorchではbfloat16のテンソルにPythonの `float` を掛けてもbfloat16のままです。cuTile Pythonでは、カーネルの引数に渡したPythonの `float` は、カーネルの中でFP32のスカラーになります。そのため、bfloat16のタイルに掛けた結果のタイルはFP32になり、`.astype(S.dtype)` でSの型へ戻して書きます。

### 12.3.4 カーネル起動3（P = softmax(S′)）

カーネル起動3（P = softmax($S'$)）に渡す配列は以下のとおりです。

- `S_rows` : $S'$（配列は `S`）の行をQのヘッドの順に縦につないで2次元で見たもの（入力）
	- shape: [num_q_heads × seq_len_q, seq_len_kv]
- `P_rows` : 確率行列Pを同じ2次元で見たもの（出力）
	- shape: [num_q_heads × seq_len_q, seq_len_kv]

第8章の `fused_softmax_kernel` は2次元の配列を1行ずつ読むため、カーネル起動3には `S_rows` と `P_rows` を渡します。

カーネル起動3（12.3-7）のグリッドと、読み書きする配列は次の図12.11のとおりです。

![図12.11 カーネル起動3（P = softmax(S′)）のグリッドと、読む配列・書く配列](images/12-mini-infer-naive/mini-infer-naive-launch-3.png)

コードは次のとおりです。

```python:chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py
def attention(Q, K, V):
    # ……（12.3-5までのコード）

    # 12.3-7 カーネル起動3: P = softmax(S′)（配列はS。第8章のsoftmax）

    # 1行を1つのブロックで処理するため、Sの総行数をグリッドの大きさにする
    num_softmax_rows = num_q_heads * seq_len_q
    # タイルの幅は2のべき乗に限られるため、seq_len_kv以上の最小の2のべき乗を使う
    # 行の端からはみ出した分は、fused_softmax_kernelが −∞ で埋めて読む
    softmax_tile_n = 2 ** math.ceil(math.log2(seq_len_kv))
    # SとPを [num_q_heads × seq_len_q, seq_len_kv] の2次元に見せる（view）
    S_rows = S.view(-1, seq_len_kv)
    P_rows = P.view(-1, seq_len_kv)
    softmax_grid = (num_softmax_rows,)
    # fused_softmax_kernel()の引数
    softmax_args = (S_rows, P_rows, softmax_tile_n)
    ct.launch(stream, softmax_grid, fused_softmax_kernel, softmax_args)
```

### 12.3.5 カーネル起動4（Out = PV）

カーネル起動4（Out = PV）に渡す配列は以下のとおりです。

- `P_grouped` : 確率行列PをK/Vのヘッドごとに、Qのヘッドを縦に並べたshapeで見るview（入力）
	- shape: [num_kv_heads, num_grouped_rows, seq_len_kv]
- `V_heads` : Vからバッチの軸を除いた、K/VのヘッドごとのVの行列（入力）
	- shape: [num_kv_heads, seq_len_kv, head_dim]
- `Out_grouped` : `Out` をK/Vのヘッドごとに、Qのヘッドを縦に並べたshapeで見るview（出力）
	- shape: [num_kv_heads, num_grouped_rows, head_dim]

カーネル起動4（12.3-8）のグリッドと、読み書きする配列は次の図12.12のとおりです。

![図12.12 カーネル起動4（Out = PV）のグリッドと、読む配列・書く配列](images/12-mini-infer-naive/mini-infer-naive-launch-4.png)

コードは次のとおりです。

```python:chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py
def attention(Q, K, V):
    # ……（12.3-7までのコード）

    # 12.3-8 カーネル起動4: Out = P V（batch_matmul_kernel）

    # Out_groupedの列（head_dim）を1枚のタイルで処理するため、列タイルの数は1
    num_out_col_tiles = 1
    # グリッド: K/Vのヘッド数 × Out_groupedの行タイル数 × 列タイル数（1）
    pv_matmul_grid = (num_kv_heads, num_grouped_row_tiles, num_out_col_tiles)
    # batch_matmul_kernel()の引数
    # カーネルのTILE_K（足し込むKのトークン軸）にはTILE_Nを渡す
    # カーネルのTILE_N（出力の列軸）にはhead_dimを渡す
    pv_matmul_args = (P_grouped, V_heads, Out_grouped, TILE_M, head_dim, TILE_N)
    ct.launch(stream, pv_matmul_grid, batch_matmul_kernel, pv_matmul_args)
    return Out
```

カーネル起動4の `batch_matmul_kernel` では、足し込む軸（Kのトークン）を `TILE_N`（64）ずつ進めるため、`seq_len_kv` を64で割って切り上げた回数だけループします。

## 12.4 単体でのSDPAとの突き合わせ

推論に差し込む前に、本章のモジュールの `attention` が単体で正しく計算できているかを既製のSDPAと突き合わせて確かめます。入力には、LLM-jp-4.2 8Bと同じshapeで生成した乱数のQ・K・Vを使います。そのためのコード（12.4-1）は、モジュールの末尾の `if __name__ == "__main__":` のブロックに置きます。

```python:chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py
if __name__ == "__main__":
    # 12.4-1 単体の突き合わせ: モデルと同じshapeの乱数でSDPAと比べる
    import torch.nn.functional as F
    from gpusensei.mini_infer import config

    # 何度実行しても同じ入力になるよう、乱数の種を固定する
    torch.manual_seed(0)

    # 確かめる (seq_len_q, seq_len_kv) の4組
    # - (17, 17): prefillでトークン数がタイル1枚（64）に満たない場合
    # - (128, 128): prefillでタイル（64）で割り切れる場合
    # - (4_097, 4_097): prefillで端のタイルがはみ出す場合
    #   （softmaxが読む幅が8,192に切り上がり、約半分が −∞ の埋めになる）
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
        # enable_gqa=Trueにすると、K/VのヘッドをQのヘッド数まで複製せずに渡せる
        expected = F.scaled_dot_product_attention(
            Q, K, V, is_causal=is_causal, enable_gqa=True)

        # 自作のattentionの出力とSDPAの出力の差が許容誤差に収まるかを確かめる
        # 許容誤差はbfloat16の刻み（値が2〜4のとき2**-6）の3倍にする
        torch.testing.assert_close(attention(Q, K, V), expected,
                                   atol=3 * 2**-6, rtol=0)
        print(f"seq_len_q={seq_len_q:>4} seq_len_kv={seq_len_kv:>4}: "
              "PyTorchのSDPAと一致（許容誤差 atol=3 * 2**-6）")
```

この4通りの入力で、端のタイルのはみ出しとGQAのK/Vのヘッドの共有を確かめます。prefillで12.3-2の `reshape` がQのコピーを作る場合も、推論の前にこの突き合わせで確かめられます。

Attentionの出力は、正と負の値に重みを掛けて足した和なので、0に近い要素があります。既製の実装との差は要素の値の大きさに比例しないため、値に比例する `rtol` は使わず、`atol` だけで比べます。自作の実装は途中のSとPをbfloat16へ丸めるので、既製の実装との差は、bfloat16で表せる隣り合う2つの値の間隔（刻み）の2個分ほどになります。出力の絶対値は大きいもので2〜4程度で、この範囲の刻みは $2^{-6}$（約0.016）です。余裕を見て、許容誤差は刻みの3個分（`atol=3 * 2**-6`、約0.047）にしています。

`chapters/part3/12-mini-infer-naive/code` ディレクトリに移って以下を実行します。

```bash
cd ~/gpu-sensei-cuTile/chapters/part3/12-mini-infer-naive/code
python cutile_naive_attn.py
```

初めて実行するときは、カーネルのコンパイルが行われます。突き合わせがすべて合えば、1ケース1行で次の4行が表示されます。

```
seq_len_q=  17 seq_len_kv=  17: PyTorchのSDPAと一致（許容誤差 atol=3 * 2**-6）
seq_len_q= 128 seq_len_kv= 128: PyTorchのSDPAと一致（許容誤差 atol=3 * 2**-6）
seq_len_q=4097 seq_len_kv=4097: PyTorchのSDPAと一致（許容誤差 atol=3 * 2**-6）
seq_len_q=   1 seq_len_kv=4097: PyTorchのSDPAと一致（許容誤差 atol=3 * 2**-6）
```

モジュール `cutile_naive_attn.py` の全文は次のとおりです。

:::details chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py
```python:chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py
"""Transformersに登録して使う、ナイーブなAttentionのモジュール。

第6章の行列積に行列の枚数の軸を足したカーネルと、
第8章のsoftmaxを並べ、SとPをカーネル起動の境目でグローバルメモリに置く。
"""

# 12.3-1 モジュールとカーネルをimportし、定数の型を定義する
import math

import cuda.tile as ct
import torch

# 第8章の融合したsoftmaxのカーネル
from gpusensei.ch08.softmax_fused_tile import fused_softmax_kernel

# コンパイル時に決まる定数の型
ConstInt = ct.Constant[int]
ConstBool = ct.Constant[bool]

# Sを分割するタイルの行数（Sの行はQのトークン）
TILE_M = 64
# Sを分割するタイルの列数（Sの列はKのトークン）
TILE_N = 64

def attention(Q, K, V):
    """GQAのAttentionを計算してOutを返す。

    Q: shapeは [1, num_q_heads, seq_len_q, head_dim]
    K・V: shapeは [1, num_kv_heads, seq_len_kv, head_dim]
    軸は順に:
      0: バッチ（常に1）
      1: ヘッド（Qはnum_q_heads、K・Vはnum_kv_heads）
      2: トークン（Qはseq_len_q、K・Vはseq_len_kv）
      3: ヘッド次元（head_dim）
    戻り値: Out、shapeは [1, num_q_heads, seq_len_q, head_dim]
    """
    # 12.3-2 S・P・Outを確保し、Q・K・Vとともに行列積に渡すshapeにする

    _, num_q_heads, seq_len_q, head_dim = Q.shape
    _, num_kv_heads, seq_len_kv, _ = K.shape

    # 1/√dの倍率（dはヘッド次元 head_dim）
    qk_scale = 1.0 / math.sqrt(head_dim)

    # 因果マスクを掛けるかどうかのフラグ
    # - prefill（seq_len_q > 1）: Qより後ろのKに因果マスクを掛けるためTrue
    # - decode（seq_len_q == 1）: 最後の1トークンが過去の全Kを参照するためFalse
    is_causal = seq_len_q > 1

    # S（Q Kᵀの結果）とP（softmaxの結果）をbfloat16で確保する
    # バッチの軸を除いた3次元にする
    S = torch.empty((num_q_heads, seq_len_q, seq_len_kv),
                    dtype=Q.dtype, device="cuda")
    P = torch.empty((num_q_heads, seq_len_q, seq_len_kv),
                    dtype=Q.dtype, device="cuda")
    # 出力OutをQと同じshape・型で、並びが詰まった配列として確保する
    # torch.empty_likeを使うとprefillのQの並びを引き継ぎ、Out.viewがエラーになる
    Out = torch.empty(Q.shape, dtype=Q.dtype, device="cuda")

    # K/Vのヘッド1本を共有するQのヘッドの本数（LLM-jp-4.2 8Bでは32 ÷ 8 = 4本）
    query_group_size = num_q_heads // num_kv_heads
    # 共有するQのヘッドを縦に並べたときの行数
    num_grouped_rows = query_group_size * seq_len_q
    # 同じK・Vを共有するQのヘッドを縦に並べる
    # Q_grouped: [num_kv_heads, num_grouped_rows, head_dim]
    Q_grouped = Q.reshape(num_kv_heads, num_grouped_rows, head_dim)

    # Kからバッチの軸を除いた [num_kv_heads, seq_len_kv, head_dim] を作る
    K_heads = K.reshape(num_kv_heads, seq_len_kv, head_dim)
    # Kのトークンとヘッド次元の軸を入れ替えてKᵀを作る（コピーは起きない）
    K_transposed = K_heads.transpose(1, 2)
    # Vからバッチの軸を除いた [num_kv_heads, seq_len_kv, head_dim] を作る
    V_heads = V.reshape(num_kv_heads, seq_len_kv, head_dim)

    # S・P・Outと同じメモリを縦に並べたshapeで見るviewを作る（コピーしない）
    S_grouped = S.view(num_kv_heads, num_grouped_rows, seq_len_kv)
    P_grouped = P.view(num_kv_heads, num_grouped_rows, seq_len_kv)
    Out_grouped = Out.view(num_kv_heads, num_grouped_rows, head_dim)

    # 12.3-3 カーネル起動1: S = Q Kᵀ（batch_matmul_kernel）
    stream = torch.cuda.current_stream()
    # S_groupedの行（num_grouped_rows）をTILE_M行ずつに分割したタイルの数
    num_grouped_row_tiles = ct.cdiv(num_grouped_rows, TILE_M)
    # Sの列（seq_len_kv）をTILE_N列ずつに分割したタイルの数
    num_s_col_tiles = ct.cdiv(seq_len_kv, TILE_N)
    # グリッド: K/Vのヘッド数（行列の枚数） × 行タイル数 × 列タイル数
    qk_matmul_grid = (num_kv_heads, num_grouped_row_tiles, num_s_col_tiles)
    # batch_matmul_kernel()の引数
    # 足し込む軸はヘッド次元（head_dim）の全部なので、TILE_Kにhead_dimを渡す
    qk_matmul_args = (Q_grouped, K_transposed, S_grouped,
                      TILE_M, TILE_N, head_dim)
    ct.launch(stream, qk_matmul_grid, batch_matmul_kernel, qk_matmul_args)

    # 12.3-5 カーネル起動2: Sに1/√dを掛けてマスクする

    # Sの行（seq_len_q）をTILE_M行ずつに分割したタイルの数
    num_s_row_tiles = ct.cdiv(seq_len_q, TILE_M)
    # グリッド: Qのヘッド数 × Sの行タイル数 × Sの列タイル数
    scale_mask_grid = (num_q_heads, num_s_row_tiles, num_s_col_tiles)
    # scale_mask_kernel()の引数
    scale_mask_args = (S, qk_scale, is_causal, TILE_M, TILE_N)
    ct.launch(stream, scale_mask_grid, scale_mask_kernel, scale_mask_args)

    # 12.3-7 カーネル起動3: P = softmax(S′)（配列はS。第8章のsoftmax）

    # 1行を1つのブロックで処理するため、Sの総行数をグリッドの大きさにする
    num_softmax_rows = num_q_heads * seq_len_q
    # タイルの幅は2のべき乗に限られるため、seq_len_kv以上の最小の2のべき乗を使う
    # 行の端からはみ出した分は、fused_softmax_kernelが −∞ で埋めて読む
    softmax_tile_n = 2 ** math.ceil(math.log2(seq_len_kv))
    # SとPを [num_q_heads × seq_len_q, seq_len_kv] の2次元に見せる（view）
    S_rows = S.view(-1, seq_len_kv)
    P_rows = P.view(-1, seq_len_kv)
    softmax_grid = (num_softmax_rows,)
    # fused_softmax_kernel()の引数
    softmax_args = (S_rows, P_rows, softmax_tile_n)
    ct.launch(stream, softmax_grid, fused_softmax_kernel, softmax_args)

    # 12.3-8 カーネル起動4: Out = P V（batch_matmul_kernel）

    # Out_groupedの列（head_dim）を1枚のタイルで処理するため、列タイルの数は1
    num_out_col_tiles = 1
    # グリッド: K/Vのヘッド数 × Out_groupedの行タイル数 × 列タイル数（1）
    pv_matmul_grid = (num_kv_heads, num_grouped_row_tiles, num_out_col_tiles)
    # batch_matmul_kernel()の引数
    # カーネルのTILE_K（足し込むKのトークン軸）にはTILE_Nを渡す
    # カーネルのTILE_N（出力の列軸）にはhead_dimを渡す
    pv_matmul_args = (P_grouped, V_heads, Out_grouped, TILE_M, head_dim, TILE_N)
    ct.launch(stream, pv_matmul_grid, batch_matmul_kernel, pv_matmul_args)
    return Out

@ct.kernel
def scale_mask_kernel(S, qk_scale, CAUSAL: ConstBool,
                      TILE_M: ConstInt, TILE_N: ConstInt):
    # 12.3-6 Sのタイルに1/√dを掛け、因果マスクの位置を −∞ にする

    # S: shapeは [num_q_heads, seq_len_q, seq_len_kv]
    # qk_scale: Pythonのfloat
    # グリッドから、担当するQのヘッド・行タイル・列タイルの番号を取る
    head_idx = ct.bid(0)
    s_row_tile_idx = ct.bid(1)
    s_col_tile_idx = ct.bid(2)
    # Sは3次元のまま、1ヘッド分のタイル [1, TILE_M, TILE_N] を読む
    # 端のタイルがSからはみ出した分は0で埋めて読み、書き戻すときに捨てられる
    s = ct.load(
        S, index=(head_idx, s_row_tile_idx, s_col_tile_idx),
        shape=(1, TILE_M, TILE_N), padding_mode=ct.PaddingMode.ZERO
    )
    # 先頭のQのヘッドの軸（長さ1）を落とし、2次元 [TILE_M, TILE_N] にする
    s = s.reshape((TILE_M, TILE_N))
    # タイルsの各要素に1/√dの倍率を掛ける（結果はFP32になる）
    s = s * qk_scale

    # prefill（CAUSALが真）では、Qより後ろのKのトークンに因果マスクを掛ける
    if CAUSAL:
        # このタイルの先頭の行に対応するQのトークンの番号を求める
        q_token_start = s_row_tile_idx * TILE_M
        # 各行に対応するQのトークンの番号を1次元配列 [TILE_M] で作る
        q_token_idx = ct.arange(TILE_M, dtype=ct.int32, start=q_token_start)
        # Kの番号と要素ごとに比べるため、列の軸を加えて [TILE_M, 1] にする
        q_token_idx = ct.expand_dims(q_token_idx, 1)
        # 横にTILE_N列へ広げて、タイルのshape [TILE_M, TILE_N] にそろえる
        q_token_idx = ct.broadcast_to(q_token_idx, (TILE_M, TILE_N))

        # このタイルの先頭の列に対応するKのトークンの番号を求める
        k_token_start = s_col_tile_idx * TILE_N
        # 各列に対応するKのトークンの番号を1次元配列 [TILE_N] で作る
        k_token_idx = ct.arange(TILE_N, dtype=ct.int32, start=k_token_start)
        # Kの番号にも、Qの番号と比べるため行の軸を加えて [1, TILE_N] にする
        k_token_idx = ct.expand_dims(k_token_idx, 0)
        # 縦にTILE_M行へ広げて、Qと同じshape [TILE_M, TILE_N] にそろえる
        k_token_idx = ct.broadcast_to(k_token_idx, (TILE_M, TILE_N))

        # Qのトークン番号がKのトークン番号以上の位置を残すマスクを作る
        mask = q_token_idx >= k_token_idx
        # 因果マスクを掛ける位置に入れる −∞ のタイルを作る
        neg_inf = ct.full((TILE_M, TILE_N), -math.inf, dtype=s.dtype)
        # 残す位置はsの値、因果マスクの位置は −∞（softmaxで0になる）を選ぶ
        s = ct.where(mask, s, neg_inf)

    # Sと同じ3次元のshape [1, TILE_M, TILE_N] に戻す
    s = s.reshape((1, TILE_M, TILE_N))
    # FP32になった結果をSの型（bfloat16）へ戻し、Sの同じ位置へ書き戻す
    ct.store(S, index=(head_idx, s_row_tile_idx, s_col_tile_idx),
             tile=s.astype(S.dtype))

@ct.kernel
def batch_matmul_kernel(
    A, B, C,
    TILE_M: ConstInt, TILE_N: ConstInt, TILE_K: ConstInt
):
    # 12.3-4 第6章のmatmul_kernelに、行列の枚数の軸を足した行列積

    # A: 入力行列、shapeは [枚数, M, K]
    # B: 入力行列、shapeは [枚数, K, N]
    # C: 出力行列、shapeは [枚数, M, N]

    # --------------------------------------------------
    # 第6章からの変更点:
    # 担当するK/Vのヘッドの行列番号と、Cのタイル位置を取る
    matrix_idx = ct.bid(0)
    c_row_tile_idx = ct.bid(1)
    c_col_tile_idx = ct.bid(2)
    # --------------------------------------------------

    # 積和を累積するFP32のタイルを0で用意する
    acc = ct.full((TILE_M, TILE_N), 0.0, dtype=ct.float32)

    # KをTILE_Kずつに分割したタイルの枚数（ループの回数）
    num_k_tiles = ct.cdiv(A.shape[-1], TILE_K)

    # K方向のループ: AとBのタイルを読み、積和する
    for k in range(num_k_tiles):
        # --------------------------------------------------
        # 第6章からの変更点:
        # ct.mmaに渡すため、AとBを3次元で読み、枚数の軸を落として2次元へ直す

        # 積和の結果を変えないよう、Kの端のはみ出しは0で埋めて読む
        # Aのタイル [1, TILE_M, TILE_K]
        a_tile = ct.load(
            A, index=(matrix_idx, c_row_tile_idx, k),
            shape=(1, TILE_M, TILE_K),
            padding_mode=ct.PaddingMode.ZERO
        )
        a_tile = a_tile.reshape((TILE_M, TILE_K))

        # Bのタイル [1, TILE_K, TILE_N]
        b_tile = ct.load(
            B, index=(matrix_idx, k, c_col_tile_idx),
            shape=(1, TILE_K, TILE_N),
            padding_mode=ct.PaddingMode.ZERO
        )
        b_tile = b_tile.reshape((TILE_K, TILE_N))
        # --------------------------------------------------

        # --------------------------------------------------
        # 第6章からの変更点:
        # bfloat16のままTensor Coreで掛けるため、第6章のTF32への変換を外す
        # --------------------------------------------------

        # a_tileとb_tileの積をaccへ足し込む（Tensor Coreの命令）
        acc = ct.mma(a_tile, b_tile, acc)

    # --------------------------------------------------
    # 第6章からの変更点:
    # 枚数の軸を3次元へ戻し、FP32のaccをCの型（bfloat16）へ変換して書く
    # Cの端からはみ出した要素はct.storeが捨てる
    ct.store(
        C, index=(matrix_idx, c_row_tile_idx, c_col_tile_idx),
        tile=acc.reshape((1, TILE_M, TILE_N)).astype(C.dtype)
    )
    # --------------------------------------------------

def forward(module, query, key, value, attention_mask, **kwargs):
    """TransformersのAttention層から呼ばれるAttention関数。

    引数の並びはTransformersのAttention層が指定する。
    query: Q、shapeは [1, num_q_heads, seq_len_q, head_dim]
    key・value: KとV、shapeは [1, num_kv_heads, seq_len_kv, head_dim]
    attention_mask: カーネル側で因果マスクを掛けるため使わない
    module・**kwargs（dropout・scalingなど）: 使わない
    戻り値: (出力, None)。出力のshapeは [1, seq_len_q, num_q_heads, head_dim]
    """
    # 12.2-2 attentionを呼び、軸を入れ替えて返す
    Out = attention(query, key, value)

    # 第2戻り値（softmaxの結果）は推論で使わないためNoneを返す
    return Out.transpose(1, 2), None

if __name__ == "__main__":
    # 12.4-1 単体の突き合わせ: モデルと同じshapeの乱数でSDPAと比べる
    import torch.nn.functional as F
    from gpusensei.mini_infer import config

    # 何度実行しても同じ入力になるよう、乱数の種を固定する
    torch.manual_seed(0)

    # 確かめる (seq_len_q, seq_len_kv) の4組
    # - (17, 17): prefillでトークン数がタイル1枚（64）に満たない場合
    # - (128, 128): prefillでタイル（64）で割り切れる場合
    # - (4_097, 4_097): prefillで端のタイルがはみ出す場合
    #   （softmaxが読む幅が8,192に切り上がり、約半分が −∞ の埋めになる）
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
        # enable_gqa=Trueにすると、K/VのヘッドをQのヘッド数まで複製せずに渡せる
        expected = F.scaled_dot_product_attention(
            Q, K, V, is_causal=is_causal, enable_gqa=True)

        # 自作のattentionの出力とSDPAの出力の差が許容誤差に収まるかを確かめる
        # 許容誤差はbfloat16の刻み（値が2〜4のとき2**-6）の3倍にする
        torch.testing.assert_close(attention(Q, K, V), expected,
                                   atol=3 * 2**-6, rtol=0)
        print(f"seq_len_q={seq_len_q:>4} seq_len_kv={seq_len_kv:>4}: "
              "PyTorchのSDPAと一致（許容誤差 atol=3 * 2**-6）")
```
:::

## 12.5 差し替え後のカーネルの記録と速さ

差し込んだカーネルで推論を動かし、自作のカーネルが実際に呼ばれたかを実行記録で確かめてから、プロンプトの長さを変えて速さを `sdpa` と比べます。

`mini-infer/config.py` の `ATTN_NAME` を次のように書き換えます。

```python
ATTN_NAME = "cutile_naive_attn"
```

プロンプトの長さ `NUM_PROMPT_TOKENS` は既定の `None` のままにします。`None` のときのプロンプトは第11章の既定の文「駅を出ると、目の前に」で、6トークンです。リポジトリのルート（`~/gpu-sensei-cuTile`）で第11章と同じコマンドを実行します。

```bash
cd ~/gpu-sensei-cuTile
python mini-infer/bench_speed.py
```

本書の計測環境であるDGX Spark（GB10）で実行したときの出力は、次のとおりです（GPUの性能によって表示や値は変わりえます）。

```
Attention: cutile_naive_attn / prompt: 6 トークン
Run 1: prefill 0.0766 秒, decode 12.91 tokens/sec
Run 2: prefill 0.0768 秒, decode 12.88 tokens/sec
Run 3: prefill 0.0774 秒, decode 12.89 tokens/sec
広がるのは、

> **「未来」** と呼ばれる、まだ見ぬ世界への扉。
…
```

出力の1行目の `Attention:` では、選んだ実装へ切り替わったかを確かめます。

生成文（`Run 3` の行の下）の書き出しは第11章の `sdpa` の文と同じでも、第11章で述べたように、丸め方の違いなどで選ばれるトークンが変わると途中から分かれることがあります。第11章の `sdpa` の生成文と並べて読み、プロンプトの続きとして自然な文になっているかを見ます。

生成文がそれらしく読めても、自作カーネルが実際に動いた証拠にはなりません。`sdpa` のまま動いていても、それらしい文は出るためです。どのカーネルが実行されたかは、第11章の `profile_step.py` でGPUカーネルの実行記録を取ると確かめられます。`config.py` の `PROFILED_ATTN_KERNELS`（11.5-1）を本章の3つのカーネルの名前に書き換え、`profile_step.py` を実行します。

```python
PROFILED_ATTN_KERNELS = (
    "batch_matmul_kernel", "scale_mask_kernel", "fused_softmax_kernel"
)
```

```bash
python mini-infer/profile_step.py decode
```

本書の計測環境で実行したときの記録では、どのカーネルも1ステップあたりの呼び出し回数（`# of Calls`）が層の数と同じ32回です。`batch_matmul_kernel` は渡す配列の並びとタイルの大きさが $S = Q K^\top$ と $\text{Out} = P V$ で異なるため、記録の表では接尾辞の違う2行に分かれます。記録の表で次の4行がどれも32回なら、4回のカーネル起動が実行されています。

| カーネル起動 | 出力に出るカーネル名 |
|---|---|
| カーネル起動1（S = QKᵀ） | `batch_matmul_kernel_Kt1_A3bf16_3v8l0_...` |
| カーネル起動2（倍率と因果マスク） | `scale_mask_kernel_Kt2_A3bf16_1i16_2s1_...` |
| カーネル起動3（P = softmax($S'$)） | `fused_softmax_kernel_Kt1_A2bf16_1i16l0_...` |
| カーネル起動4（Out = PV） | `batch_matmul_kernel_Kt1_A3bf16_3l0_4t1_...` |

SとPの大きさはプロンプトの長さの2乗で増えるため、プロンプトを長くしながら速さを `sdpa` と比べます。6トークンの分はこの節の前半で測ったので、まず、本章の `cutile_naive_attn` を残りの2つの長さで測ります。

- 1,024トークンは、`mini-infer/config.py` を `ATTN_NAME = "cutile_naive_attn"`・`NUM_PROMPT_TOKENS = 1024` にして `python mini-infer/bench_speed.py` を実行します（`mini-infer/prompts/long.txt` の先頭から1,024トークンをプロンプトにします）
- 4,096トークンは、`NUM_PROMPT_TOKENS = 4096` に書き換えて同様に `python mini-infer/bench_speed.py` を実行します

次に、比べる相手の `sdpa` を3つの長さ（6・1,024・4,096トークン）で測ります。

- 6トークンは、`mini-infer/config.py` を `ATTN_NAME = "sdpa"`・`PROFILED_ATTN_KERNELS = ("flash_fwd",)`・`NUM_PROMPT_TOKENS = None` に戻して `python mini-infer/bench_speed.py` を実行します
- 1,024と4,096トークンは、`NUM_PROMPT_TOKENS` を `1024` と `4096` に順に書き換えて `python mini-infer/bench_speed.py` を実行します

プロンプトの長さを6・1,024・4,096の3水準に変え、既製の `sdpa` と本章の `cutile_naive_attn` を合わせた6つの条件について、本書の計測環境では1条件ごとに別プロセスで測り、6つの条件を1回ずつ測る組を10回くり返しました（手元で確かめるときは各条件を1回測れば足ります）。図12.13は、prefillの実行時間とdecodeの生成速度（10組の中央値）を長さごとに比べるグラフです。

![図12.13 3水準のプロンプト長でのprefillの実行時間とdecodeの生成速度（10組の中央値）](images/12-mini-infer-naive/mini-infer-naive-prefill-speed.png)

prefillは、6トークンでは `sdpa` と `cutile_naive_attn` で見分けられず、1,024トークンではナイーブな実装が `sdpa` の約1.4倍、4,096トークンでは約2.4倍の時間がかかり、プロンプトが長いほど差が開きます。一方、decodeの生成速度は、6と1,024トークンではほぼ同じで、4,096トークンでもナイーブな実装が2%ほど低いだけです。decodeの1ステップの時間の大半は、モデル全体の重みを転送する線形層が占めるためです。第10章では重みの転送の下限を見積もりました。第11章の6トークンの記録でも、線形層がdecodeの1ステップのカーネルの時間の大半を占めていました。
