# 第14章 FlashAttentionのアイデア

第13章では、プロンプトが4,096トークンのprefillで、ナイーブなAttentionの $S$ と $P$ の読み書きが、DRAMへのリクエスト量の約半分、4回のカーネル起動の合計時間の少なくとも約半分を占めると見積もりました。この $S$ と $P$ の往復がprefillのボトルネックなので、FlashAttentionを適用します。**FlashAttention**[1] は、$Q$・$K$・$V$ をタイルに分割して計算を進め、中間行列 $S$ と $P$ のDRAMへの読み書きを回避し、Attentionのボトルネックを解消する手法です。本章では以下のトピックを解説します。

- Attentionの分割処理
- オンラインSoftmax
- NumPyによる実装
- タイリングによる計算の流れ
- DRAMへのリクエスト量

---

## 14.1 Attentionの分割処理

ナイーブな実装では、まずスコア行列 $S$ 全体を計算し、softmaxで確率行列 $P$ を求め、最後に $P$ と $V$ を掛けて出力行列 $O$ を計算する3つのステップ（倍率と因果マスクは省く）で処理を進めます。$S$ と $P$ はどちらも行列1枚がSMの中に載りきらないため、グローバルメモリに置く必要がありました。そのため、ステップごとに大きな中間行列をグローバルメモリへ書き出しては読み直す処理が発生します。そこで、FlashAttentionでは巨大な $S$ と $P$ を分割して処理し、SMの中で計算を完結させることを目指します。

ここで、$S$ と $P$ を分けて処理する考え方を要素レベルの数式で追うために、インデックスの約束を次のように定めます。

- $i$: $Q$・$S$・$P$・$O$ の行
- $j$: $K$・$V$ の行、$S$・$P$ の列
- $k$: ヘッド次元（$Q$・$K$・$V$・$O$ の列）

この章の数式では、ヘッド次元 $d$ の平方根 $\sqrt{d}$ で割る係数と因果マスクを省いて書きます。スコア行列 $S$ の要素 $S_{ij}$ は、次の式で求めます。

$$S_{ij} = \sum_k Q_{ik} \left(K^\top\right)_{kj}$$

各行で $S_{ij}$ にsoftmaxを適用して確率行列 $P$ の要素 $P_{ij}$ を求めると、出力行列 $O$ の要素は式 (14.1) で計算されます。

$$O_{ik} = \sum_j P_{ij} V_{jk} \tag{14.1}$$

この計算を分割して進めるために、$K$ と $V$ の行（行インデックス $j$）を同じ行数のタイルに分割し、先頭から順に処理する $b$ 枚目のタイルをタイル $b$ と呼ぶことにします。タイル $b$ に含まれる行インデックス $j$ を $j \in b$ と表すと、式 (14.1) の和のうちタイル $b$ の分 $O^{(b)}_{ik}$ は式 (14.2) で表せます。

$$O^{(b)}_{ik} = \sum_{j \in b} P_{ij} V_{jk} \tag{14.2}$$

すべてのタイルについてこの計算を行い、全結果を足し合わせることで、式 (14.3) のとおり出力 $O_{ik}$ が得られます。

$$O_{ik} = \sum_b O^{(b)}_{ik} \tag{14.3}$$

式 (14.3) は、式 (14.1) の和をタイルごとに分けただけなのでそのまま成り立ちます。

そして、天下り的ですが、もしタイル $b$ に含まれる値だけで式 (14.2) の $P_{ij}$ を計算できるとすると、巨大な $S$ や $P$ をグローバルメモリへ書き出さずに式 (14.3) から出力 $O_{ik}$ を求められることになります。そこで、実際にタイル $b$ の中の値だけで $P_{ij}$ を計算できるかどうかを確かめます。

## 14.2 オンラインSoftmax

### 14.2.1 softmaxが行全体を必要とする理由

softmaxは次の3つの手順で行いますが、これらの手順をそのまま行うと、行 $i$ のすべての要素を3回読み込む必要があります。

1. 最大値 $m_i$ を求める: $m_i = \max_j S_{ij}$
2. 指数の総和 $\ell_i$ を求める: $\ell_i = \sum_j \exp(S_{ij} - m_i)$
3. 総和で割って正規化する: $P_{ij} = \exp(S_{ij} - m_i) / \ell_i$

手順1の最大値 $m_i$ と手順2の指数の総和 $\ell_i$ は、どちらも行 $i$ のすべての要素を読み込むまで値が確定しないため、ナイーブな実装では $P_{ij}$ を計算する前に行全体のスコアを保持しておく必要があります。softmaxの結果の $P$ も別のカーネル起動で $P V$ を計算するためにグローバルメモリへ書き出すため、$S$ と $P$ のDRAMへの読み書きが発生します。同じ理由から、$K$ と $V$ の行 $j$ の方向にタイルへ分割してしまうと、式 (14.2) の $P_{ij}$ もタイル $b$ の中の値だけでは求められないように見えます。

### 14.2.2 総和で割る前の値

行全体を処理し終えるまで指数の総和 $\ell_i$ は確定しないため、途中のタイルごとに $\ell_i$ で割ることはできません。そこで、$\ell_i$ による割り算はすべてのタイルを処理した最後に1回だけ行うことにして[2]、総和で割る前の仮の値 $\tilde{P}_{ij}$ と $\tilde{O}_{ik}$ を次のように置きます。

$$\tilde{P}_{ij} = \exp(S_{ij} - m_i) \tag{14.4}$$

$$\tilde{O}_{ik} = \sum_j \tilde{P}_{ij} V_{jk} \tag{14.5}$$

数式のチルダ（~）は正規化を省いた仮の値を表しており、式 (14.4) の $\tilde{P}_{ij}$ は最大値 $m_i$ を引いて指数を取っただけの値です。式 (14.4) のように、最大値を引いて指数を取り、総和では割らずにおく処理を、本書では**部分Softmax**と呼びます。これは説明のために本書が付けた名前で、一般に使われている用語ではありません。式 (14.5) の $\tilde{O}_{ik}$ はその $\tilde{P}_{ij}$ と $V_{jk}$ との積の和です。すべての要素を読み終えたあと $\tilde{O}_{ik}$ を $\ell_i$ で割ると、式 (14.1) の $O_{ik}$ になります。

ただし、タイルを先頭から順に読み進めると、最大値 $m_i$ も行全体の要素を読み終えるまで値が決まらず、後のタイルにそれまでの最大値より大きい要素が現れることがあります。

### 14.2.3 タイルごとの更新

そこで、最大値・指数の総和・総和で割る前の出力の3つの値を、タイルを1枚処理するたびに更新して持ち回ります。タイルの総数を $N_b$ とし、タイル $b$（$b = 1, 2, \dots, N_b$）まで処理したときの値を次のように書きます。

- 最大値: $m_i^{(b)}$
- 指数の総和: $\ell_i^{(b)}$
- 総和で割る前の出力: $\tilde{O}_{ik}^{(b)}$

上付きの $(b)$ は、式 (14.2) の $O^{(b)}_{ik}$ と違い、タイル $b$ までを処理した時点の値を表します。初期値とタイルごとの更新を次のように定めます。

- 初期値: $m_i^{(0)} = -\infty$、$\ell_i^{(0)} = 0$、$\tilde{O}_{ik}^{(0)} = 0$
- タイル $b$ の更新: $j \in b$ のスコア $S_{ij}$ を計算したあと、次の3つを順に実行する
  1. これまでの最大値 $m_i^{(b-1)}$ とタイル $b$ の中の最大値を比べて更新します
     $$m_i^{(b)} = \max\left(m_i^{(b-1)}, \max_{j \in b} S_{ij}\right) \tag{14.6}$$
  2. 過去の総和 $\ell_i^{(b-1)}$ に補正係数 $\alpha_i^{(b)} = \exp(m_i^{(b-1)} - m_i^{(b)})$ を掛けてからタイル $b$ の指数の和を足します
     $$\ell_i^{(b)} = \alpha_i^{(b)} \ell_i^{(b-1)} + \sum_{j \in b} \exp\left(S_{ij} - m_i^{(b)}\right) \tag{14.7}$$
  3. 過去の出力 $\tilde{O}_{ik}^{(b-1)}$ にも同じ補正係数を掛けてからタイル $b$ の寄与を足します
     $$\tilde{O}_{ik}^{(b)} = \alpha_i^{(b)} \tilde{O}_{ik}^{(b-1)} + \sum_{j \in b} \exp\left(S_{ij} - m_i^{(b)}\right) V_{jk} \tag{14.8}$$

すべてのタイル（$N_b$ 枚）を処理し終えたあと、最後に1回だけ指数の総和 $\ell_i^{(N_b)}$ で割ることで出力 $O_{ik}$ を求めます。

$$O_{ik} = \tilde{O}_{ik}^{(N_b)} / \ell_i^{(N_b)} \tag{14.9}$$

この更新式では、タイルをまたいで保持する値は行ごとの最大値 $m_i$、指数の総和 $\ell_i$、総和で割る前の出力 $\tilde{O}_{ik}$（$k$ について長さ $d$）の3つだけです。$S$ と $\tilde{P}$ は処理中のタイル1枚分だけを使って次のタイルで上書きできるため、DRAMへの書き出しを避けられます。

### 14.2.4 タイルに分けても結果が同じになる理由

式 (14.7) と式 (14.8) で補正係数 $\alpha_i^{(b)}$ を掛ければ、タイルに分けても分割しない場合と同じ結果になります。これを、指数の総和 $\ell_i^{(b)}$ で順に確かめます。

タイル $b-1$ まで処理した時点で、$\ell_i^{(b-1)}$ が、タイル1からタイル $b-1$ までのすべての要素について、その時点の最大値 $m_i^{(b-1)}$ を引いた指数の和になっているとします。

$$\ell_i^{(b-1)} = \sum_{b'=1}^{b-1} \sum_{j \in b'} \exp\left(S_{ij} - m_i^{(b-1)}\right)$$

ここで $b'$ はタイル1からタイル $b-1$ までの番号です。タイル $b$ を読むと最大値が $m_i^{(b)}$ に変わることがあるので、指数の中で引いている古い最大値 $m_i^{(b-1)}$ を新しい最大値 $m_i^{(b)}$ に差し替える必要があります。和の1つの項に補正係数 $\alpha_i^{(b)}$ を掛けると、指数法則により次のように差し替わります。

$$\begin{aligned} &\exp\left(S_{ij} - m_i^{(b-1)}\right) \exp\left(m_i^{(b-1)} - m_i^{(b)}\right) \\ &=\exp\left(S_{ij} - m_i^{(b-1)} + m_i^{(b-1)} - m_i^{(b)}\right) \\ &= \exp\left(S_{ij} - m_i^{(b)}\right) \end{aligned}$$

補正係数 $\alpha_i^{(b)}$ は $j$ によらないため、総和に1回掛ければ、すべての項が差し替わります。

$$\alpha_i^{(b)} \ell_i^{(b-1)} = \sum_{b'=1}^{b-1} \sum_{j \in b'} \exp\left(S_{ij} - m_i^{(b)}\right)$$

最大値が更新されなかった場合は $\alpha_i^{(b)} = 1$ となり、この式はそのまま成り立ちます。

式 (14.7) は、これにタイル $b$ の指数の和を足します。引く値がどちらも $m_i^{(b)}$ にそろっているため、タイル1からタイル $b$ までの1つの和にまとまります。

$$\begin{aligned} \ell_i^{(b)} &= \sum_{b'=1}^{b-1} \sum_{j \in b'} \exp\left(S_{ij} - m_i^{(b)}\right) + \sum_{j \in b} \exp\left(S_{ij} - m_i^{(b)}\right) \\ &= \sum_{b'=1}^{b} \sum_{j \in b'} \exp\left(S_{ij} - m_i^{(b)}\right) \end{aligned}$$

これは先ほどの $\ell_i^{(b-1)}$ の式で $b-1$ を $b$ に進めた形なので、次のタイルでも同じ計算を続けられます。最初のタイル（$b = 1$）では、補正係数が $\alpha_i^{(1)} = \exp(-\infty) = 0$ で初期値の0に掛かるだけなので、$\ell_i^{(1)}$ はタイル1の指数の和になり、この形から始まります。

すべてのタイルを処理し終えると、和は行 $i$ のすべての $j$ にわたり、$m_i^{(N_b)}$ は行全体の最大値 $m_i$ に等しくなります。したがって、$\ell_i^{(N_b)}$ は14.2.1項の手順2の $\ell_i$ と一致します。

$$\ell_i^{(N_b)} = \sum_j \exp\left(S_{ij} - m_i\right) = \ell_i$$

出力 $\tilde{O}_{ik}^{(b)}$ も、和の各項に $V_{jk}$ が掛かるだけで同じ計算が成り立ち、$\tilde{O}_{ik}^{(N_b)}$ は式 (14.5) の $\tilde{O}_{ik}$ と一致します。式 (14.9) で割ると式 (14.1) の出力になります。14.1節では天下り的に「タイル $b$ の中の値だけで計算できる」と仮定しましたが、実際には、タイル $b$ の中の値と、タイルをまたいで持ち回る3つの値だけで計算できると分かりました。

このように、要素を読み込むたびに最大値を更新し、それまでの値を補正しながらsoftmaxの処理を進める計算方法を**オンラインSoftmax（online softmax）** と呼びます[3]。FlashAttentionの改良版で、第15章で実装するFlashAttention-2は、$K$ と $V$ のタイルを1枚読むたびにこの計算を行います[2]。

## 14.3 NumPyによる実装

14.2節の更新式 (14.6)〜(14.9) は、タイルを1枚ずつ読むループとしてそのまま書けます。

スクリプト `online_softmax.py` は、乱数で生成したスコア行列の1行 `s` と行列 `V`（どちらもNumPyの既定の `float64` 型の配列）を使い、次の2通りの計算結果を比べます。計算にはNumPyだけを使い、GPUは使いません。

- `attention_row_three_steps` : softmaxの3つの手順で $P$ を求め、式 (14.1) で出力を計算する方法
- `online_softmax` : 式 (14.6)〜(14.9) のオンラインSoftmaxによるタイルごとの更新

```python:chapters/part4/14-flash-attention-idea/code/online_softmax.py
def attention_row_three_steps(s, V):
    """softmaxの3つの手順と式 (14.1) で出力を計算して返す。

    s: スコア行列の1行、shapeは [seq_len]
    V: 行列V、shapeは [seq_len, head_dim]
    戻り値: 出力O_i、shapeは [head_dim]
    """
    # 手順1: 行全体のスコアの最大値を求める
    m_row = np.max(s)
    # オーバーフローを防ぐため最大値を引いて指数を計算する（総和で割る前の値）
    p = np.exp(s - m_row)
    # 手順2: 指数の総和を求める
    l_row = np.sum(p)
    # 手順3・式 (14.1): 総和で割って確率を求め、行列Vと掛けて出力を返す
    return (p / l_row) @ V
```

`m_row` が行の最大値 $m_i$、`l_row` が指数の総和 $\ell_i$ にあたります。

```python:chapters/part4/14-flash-attention-idea/code/online_softmax.py
def online_softmax(s, V, tile_size):
    """sと行列Vをtile_size行ずつ処理し、オンラインSoftmaxで出力を計算する。

    s: スコア行列の1行、shapeは [seq_len]
    V: 行列V、shapeは [seq_len, head_dim]
    tile_size: タイルの行数
    戻り値: 出力O_i、shapeは [head_dim]
    """
    # 14.3-1 タイルごとに更新する変数を初期化する
    seq_len, head_dim = V.shape

    # 処理したタイルまでの最大値を保持する
    m_i = -np.inf
    # 処理したタイルまでの指数の総和を保持する
    l_i = 0.0
    # 総和で割る前の出力（長さhead_dimのベクトル）を保持する
    o_i = np.zeros(head_dim)
```

`online_softmax` の変数 `m_i`・`l_i`・`o_i` は、処理し終えたタイルまでの $m_i^{(b)}$・$\ell_i^{(b)}$・$\tilde{O}_{ik}^{(b)}$ を持ちます。

```python:chapters/part4/14-flash-attention-idea/code/online_softmax.py
def online_softmax(s, V, tile_size):
    # ……（14.3-1のコード）
    # 14.3-2 タイルごとに最大値・総和・出力を更新し、最後に総和で割る
    for tile_start in range(0, seq_len, tile_size):
        # 処理中のタイルbに対応するsと行列Vの行を切り出す
        tile_end = tile_start + tile_size
        s_tile = s[tile_start:tile_end]
        V_tile = V[tile_start:tile_end]

        # 式 (14.6): 処理中のタイルを含めた最大値m_newを求める
        m_new = max(m_i, np.max(s_tile))
        # 式 (14.7)・(14.8): 直前のタイルまでの値に掛ける補正係数alphaを求める
        alpha = np.exp(m_i - m_new)
        # 式 (14.7)・(14.8): 各要素の指数を計算する（shapeは [tile_size]）
        p_tile = np.exp(s_tile - m_new)

        # 式 (14.7): 指数の総和l_iにalphaを掛けてp_tileの和を足す
        l_i = l_i * alpha + np.sum(p_tile)
        # 式 (14.8): 出力o_iにalphaを掛けてp_tileとV_tileの積を足す
        o_i = o_i * alpha + p_tile @ V_tile
        # 次のタイルではm_newを直前の最大値として使う
        m_i = m_new

    # 式 (14.9): 総和で割る前の出力o_iを指数の総和l_iで1回だけ割る
    return o_i / l_i
```

ループの1回の反復が、タイル $b$ の1枚分の処理にあたります。ループの中の変数と式の対応は次のとおりです。

- `m_new`: $m_i^{(b)}$
- `m_i`（更新前）: $m_i^{(b-1)}$。ループの終わりで `m_i` に `m_new` を入れる
- `s_tile`: タイル $b$ に含まれるスコア $S_{ij}$（$j \in b$）を並べたshape `[tile_size]` のベクトル
- `V_tile`: タイル $b$ に含まれる行列 $V$ の行（要素 $V_{jk}$）を並べたshape `[tile_size, head_dim]` の行列
- `p_tile`: 総和で割る前の値 $\exp(S_{ij} - m_i^{(b)})$（$j \in b$）を並べたshape `[tile_size]` のベクトル

式 (14.8) の $\sum_{j \in b} \exp(S_{ij} - m_i^{(b)}) V_{jk}$ は、数式では行インデックス $j$ ごとの和ですが、コードではベクトル `p_tile` と行列 `V_tile` の積 `p_tile @ V_tile`（shapeは `[head_dim]`）として1行で計算します。

`main` は、4,096個の要素の行を64行のタイルで `online_softmax` に通し、3つの手順の出力とNumPyの既定の許容誤差で一致することを確かめます。全文は次のとおりです。

:::details chapters/part4/14-flash-attention-idea/code/online_softmax.py
```python:chapters/part4/14-flash-attention-idea/code/online_softmax.py
"""オンラインSoftmaxの出力がsoftmaxの3つの手順と一致するか確かめる。"""

import numpy as np

def attention_row_three_steps(s, V):
    """softmaxの3つの手順と式 (14.1) で出力を計算して返す。

    s: スコア行列の1行、shapeは [seq_len]
    V: 行列V、shapeは [seq_len, head_dim]
    戻り値: 出力O_i、shapeは [head_dim]
    """
    # 手順1: 行全体のスコアの最大値を求める
    m_row = np.max(s)
    # オーバーフローを防ぐため最大値を引いて指数を計算する（総和で割る前の値）
    p = np.exp(s - m_row)
    # 手順2: 指数の総和を求める
    l_row = np.sum(p)
    # 手順3・式 (14.1): 総和で割って確率を求め、行列Vと掛けて出力を返す
    return (p / l_row) @ V

def online_softmax(s, V, tile_size):
    """sと行列Vをtile_size行ずつ処理し、オンラインSoftmaxで出力を計算する。

    s: スコア行列の1行、shapeは [seq_len]
    V: 行列V、shapeは [seq_len, head_dim]
    tile_size: タイルの行数
    戻り値: 出力O_i、shapeは [head_dim]
    """
    # 14.3-1 タイルごとに更新する変数を初期化する
    seq_len, head_dim = V.shape

    # 処理したタイルまでの最大値を保持する
    m_i = -np.inf
    # 処理したタイルまでの指数の総和を保持する
    l_i = 0.0
    # 総和で割る前の出力（長さhead_dimのベクトル）を保持する
    o_i = np.zeros(head_dim)

    # 14.3-2 タイルごとに最大値・総和・出力を更新し、最後に総和で割る
    for tile_start in range(0, seq_len, tile_size):
        # 処理中のタイルbに対応するsと行列Vの行を切り出す
        tile_end = tile_start + tile_size
        s_tile = s[tile_start:tile_end]
        V_tile = V[tile_start:tile_end]

        # 式 (14.6): 処理中のタイルを含めた最大値m_newを求める
        m_new = max(m_i, np.max(s_tile))
        # 式 (14.7)・(14.8): 直前のタイルまでの値に掛ける補正係数alphaを求める
        alpha = np.exp(m_i - m_new)
        # 式 (14.7)・(14.8): 各要素の指数を計算する（shapeは [tile_size]）
        p_tile = np.exp(s_tile - m_new)

        # 式 (14.7): 指数の総和l_iにalphaを掛けてp_tileの和を足す
        l_i = l_i * alpha + np.sum(p_tile)
        # 式 (14.8): 出力o_iにalphaを掛けてp_tileとV_tileの積を足す
        o_i = o_i * alpha + p_tile @ V_tile
        # 次のタイルではm_newを直前の最大値として使う
        m_i = m_new

    # 式 (14.9): 総和で割る前の出力o_iを指数の総和l_iで1回だけ割る
    return o_i / l_i

def main():
    # スクリプトを実行するたびに同じ乱数になるよう、乱数の種を固定する
    np.random.seed(42)
    # sと行列Vの系列長（トークン数）を表す
    SEQ_LEN = 4_096
    # 行列Vのヘッド次元（列数）を表す
    HEAD_DIM = 128
    # タイルの行数を表す
    TILE_SIZE = 64

    # 補正の計算を確かめるため、sは標準偏差5の乱数にしてalphaを1から離す
    s = np.random.randn(SEQ_LEN) * 5.0
    # shapeが [SEQ_LEN, HEAD_DIM] の行列Vを生成する
    V = np.random.randn(SEQ_LEN, HEAD_DIM)

    # softmaxの3つの手順と式 (14.1) で計算した出力と比べる
    expected = attention_row_three_steps(s, V)
    actual = online_softmax(s, V, TILE_SIZE)
    # 許容誤差はNumPyの既定（rtol=1e-7）を使う
    np.testing.assert_allclose(actual, expected)
    print("オンラインSoftmaxの出力は、3つの手順の出力と一致しました。")

if __name__ == "__main__":
    main()
```
:::

次のコマンドを実行します。

```bash
cd ~/gpu-sensei-cuTile/chapters/part4/14-flash-attention-idea/code
python online_softmax.py
```

実行すると、「オンラインSoftmaxの出力は、3つの手順の出力と一致しました。」と表示されます。

## 14.4 タイリングによる計算の流れ

式 (14.6)〜(14.9) の更新をGPUの上で並列に実行するため、$Q$ も行の方向に同じ行数のタイルへ分けます。FlashAttention-2[2]が採用した形にならい、1つのブロックに $Q$ のタイル1枚を割り当て、$K$ と $V$ はそのブロックがタイルを1組ずつ順に読み込みます。理由は次の2つです。

- $Q$ を行の方向に分けて別のブロックへ割り当てられるのは、softmaxが行ごとに閉じていて、行 $i$ の出力がほかの行に依存しないためです
- $K$ と $V$ を別のブロックへ分けないのは、分けると式 (14.3) の和を複数のブロックが途中まで持つことになり、あとで足し合わせる処理が要るためです

タイルの行数は、ヘッド次元とGPUの共有メモリの大きさに合わせて選びます[2]。ヘッド次元が大きいほど、1枚のタイルに入る行数は少なくなります。FlashAttentionの公式の実装[4]は、ヘッド次元ごとに異なる行数のタイルを使います。ヘッド次元が256のときは共有メモリの大きさによってタイルの行数を切り替え、256を超えるヘッド次元には対応していません。NVIDIAの技術ブログ[5]も、モデルを設計する側に、GPUのタイルと転送の単位に合わせてヘッド次元を128か256にすることを勧めており、512以上ではGPUの中のメモリの容量の上限に近づくとしています。

4,096トークンのプロンプトを64行ずつのタイルに分けると、タイルは $4{,}096 / 64 = 64$ 枚になります。3枚目の $Q$ のタイルを割り当てたブロックの読み書きと計算の流れを、因果マスクを掛けない場合について図14.1に示します。

![図14.1 1つのブロックが読み書きするデータと計算の流れのイメージ（因果マスクなし）](images/14-flash-attention-idea/flash-attention-idea-tile-loop.png)

計算はSMの中で次の手順で進めます。手順2から4は、$K$ と $V$ のすべてのタイルについて繰り返します。

1. $Q$ のタイル1枚をグローバルメモリから1回だけ読み込む
2. $K$ と $V$ のタイル1組を先頭から順に読み込む
3. $Q$ のタイルと $K$ のタイルの積 $QK^\top$ で $S$ のタイルを求め、$\sqrt{d}$ で割る（因果マスクを掛ける場合は、未来のトークンの位置を $-\infty$ にする）
4. 式 (14.6)〜(14.8) で行ごとの最大値・指数の総和・出力のタイルを更新する
5. $K$ と $V$ のすべてのタイルを処理し終えたら、式 (14.9) で出力のタイルを指数の総和で1回だけ割る
6. 出力のタイルをグローバルメモリへ書き出す

この繰り返しのあいだに計算した $S$ と $\tilde{P}$ のタイルはグローバルメモリへ書き出さず、次のタイルの計算で上書きします。

### 14.4.1 タイルの数と大きさ

手順2から4を繰り返す回数とタイル1枚の大きさは、プロンプトの長さ、モデルの諸元、タイルの行数で決まります。モデルの諸元は第13章と同じく、$Q$ が32本、$K$ と $V$ が8本のヘッド（GQA）、ヘッド次元 $d = 128$ です。4,096トークンのprefillで、$Q$・$K$・$V$ を64行ずつのタイルに分割した場合、タイルの数と大きさは次のとおりです。

- ある特定のヘッドの $Q$（$4{,}096 \times 128$）は $4{,}096 / 64 = 64$ 枚のタイルに分かれます
- 1つのブロックに $Q$ のタイル1枚を割り当てるため、ブロックの数は1本のヘッドあたり64個、32本の合計で2,048個になります
- それぞれのブロックは、$K$ と $V$ を64行ずつ64枚のタイルに分けて読み込みます
- 64行の $Q$ のタイルと64行の $K$ のタイルから計算する $64 \times 64$ の $S$ のタイル1枚（float32、1要素4バイト）の大きさは、$64 \times 64 \times 4 = 16{,}384$ バイトです

ナイーブな実装はヘッド32本分の $S$（1層あたり約1.1 GB）をグローバルメモリに置きますが、FlashAttentionの1つのブロックがSMの中に置く $S$ は、タイル1枚（約16 KB）だけです。

### 14.4.2 因果マスクで計算を省けるタイル

因果マスクを掛けるprefillでは、各トークンは未来のトークンを参照しないため、未来のトークンに対応する範囲の $K$ と $V$ のタイルを読む必要がありません。計算するタイルと省けるタイルの配置を図14.2に示します。

![図14.2 因果マスクを掛けたときに計算するタイルと省けるタイルの配置](images/14-flash-attention-idea/flash-attention-idea-causal-skip.png)

対角線より右上のタイルはすべての要素が未来のトークンに対応するため、$K$ と $V$ を読み込まずに計算を省きます。対角線上のタイルには未来と過去の両方の要素が含まれるため、$K$ と $V$ を読み込んでから未来のトークンの位置を $-\infty$ にします。計算するタイルは、$Q$ のヘッド1本あたり $64 \times 65 / 2 = 2{,}080$ 枚です。これは、全体の $64 \times 64 = 4{,}096$ 枚の約半分にあたります。

## 14.5 DRAMへのリクエスト量

14.4節で、$S$ と $\tilde{P}$ のタイルがSMの中にとどまり、各ブロックが $Q$ のタイルを1回だけ読むことを見ました。これでDRAMへのリクエスト量がどれだけ減るかを、第13章の式と並べて比べます。

第13章と同じ次の記号を使います。

- $Q$ のヘッド数: $H_q$
- 系列長: $N$
- ヘッド次元: $d$
- 1要素のバイト数: $b_e$
- $Q$ のタイルの行数: $B_r$
- $K$ と $V$ のタイルの行数: $B_c$

配列1枚のバイト数は次のとおりです。$\mathrm{Out}$ は14.1節の出力行列 $O$ です。

- $S$: $|S| = H_q N^2 b_e$
- $Q$ と $\mathrm{Out}$: $|Q| = |\mathrm{Out}| = H_q N d\, b_e$

第13章の式 (13.1) では、出力の書き込み $|\mathrm{Out}|$ は $|S|$ に比べて小さいので省いていました。FlashAttentionでは残る量が小さくなるため、$|\mathrm{Out}|$ を省かずに足して比べます。ナイーブな実装のDRAMへのリクエスト量は次の式になります。

$$|S| \times \left(6 + \frac{2d}{B_r} + \frac{d}{B_c}\right) + |\mathrm{Out}|$$

FlashAttentionのDRAMへのリクエスト量は式 (14.10) です。

$$|S| \times \frac{2d}{B_r} + |Q| + |\mathrm{Out}| \tag{14.10}$$

ナイーブな実装の式と式 (14.10) を、項ごとに比べます。

- $S$ と $\tilde{P}$ のタイルはSMの中で上書きするため、$S$ と $P$ の読み書きを表す $6$ の項はなくなります
- 1つのブロックは $Q$ のタイル1枚を最初に1回だけ読むので、$Q$ の読み直しを表す $d/B_c$ の項もなくなり、$Q$ を1回読んで出力を1回書く $|Q| + |\mathrm{Out}|$ だけが残ります
- $K$ と $V$ の読み直しを表す $2d/B_r$ の項は、ブロックが $H_q N / B_r$ 個あり、それぞれがヘッド1本分の $K$ と $V$（$2 N d\, b_e$ バイト）を1回ずつ読むので、合計は $(H_q N / B_r) \times 2 N d\, b_e = |S| \times 2d/B_r$ となり、ナイーブな実装と変わりません

$B_r = B_c$ のとき、$Q$ のヘッド1本あたり、$Q$ は $N_b = N / B_c$ 枚（14.2節の $N_b$ と同じ）のタイルに、$K$ と $V$ は $N_b$ 組のタイルに分かれます。この組み合わせごとに $S$ のタイルが1枚できるので、$S$ のタイルは全部で $N_b^2$ 枚になります。因果マスクを掛ける場合に計算するのは、そのうちの $N_b(N_b + 1)/2$ 枚で、全体の $(N_b + 1)/(2 N_b)$ に減ります。$K$ と $V$ の読み直しも同じ割合に減るため、DRAMへのリクエスト量は式 (14.11) になります。

$$|S| \times \frac{2d}{B_r} \times \frac{N_b + 1}{2 N_b} + |Q| + |\mathrm{Out}| \tag{14.11}$$

4,096トークンのprefill（$B_r = B_c = 64$、$N_b = 64$）の条件を代入したときの、ナイーブな実装とFlashAttentionのDRAMへのリクエスト量の内訳を図14.3に示します。

![図14.3 ナイーブな実装とFlashAttentionのDRAMへのリクエスト量](images/14-flash-attention-idea/flash-attention-idea-l2-terms.png)

図14.3のとおり、FlashAttentionのDRAMへのリクエスト量は、因果マスクを掛けない場合でナイーブな実装の約3分の1、因果マスクを掛ける場合で約6分の1になります。因果マスクを掛けない場合に減る $8|S|$ のうち $6|S|$ は無くなった $S$ と $P$ の読み書きで、減った分の大半を占めています。FlashAttentionで残る $K$ と $V$ の読み直しも $|S|$ に比例するため、系列長 $N$ の2乗に比例して増えます。

## 参考文献

- [1] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. "[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)". *NeurIPS*, 2022.
- [2] Tri Dao. "[FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)". arXiv:2307.08691, 2023（*ICLR*, 2024）.
- [3] Maxim Milakov, Natalia Gimelshein. "[Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)". arXiv:1805.02867, 2018.
- [4] Tri Dao. "[flash-attention](https://github.com/Dao-AILab/flash-attention)". GitHub.
- [5] Nidhi Bhatia, Samkit Jain, Sai Kishan Pampana, Ritika Borkar, Bita Darvish Rouhani. "[Co-Designing AI Model Attention for Fast, Interactive Long-Context Inference](https://developer.nvidia.com/blog/co-designing-ai-model-attention-for-fast-interactive-long-context-inference/)". NVIDIA Technical Blog, 2026.
