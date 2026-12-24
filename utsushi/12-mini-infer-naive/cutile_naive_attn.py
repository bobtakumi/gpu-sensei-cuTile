# このファイルは写経用で、元のコードは chapters/part3/12-mini-infer-naive/code/cutile_naive_attn.py です。
# 「# ── 写経 12.3-1 モジュールとカーネルをimportし、定数の型を定義する ──」から「# ── 写経 12.3-1 ここまで ──」までが、本文の「# 12.3-1 モジュールとカーネルをimportし、定数の型を定義する」を持つ枠にあたります。
# 「pass  # 書いたらこの行を消す」の行を、枠の番号の行の次の行から枠の終わりまでの行で置き換えます。
# 印のあいだに最初から在る行(デコレータ・def の行・docstring・引数の閉じ括弧)と、印の外の行は書きません。
"""Transformersに登録して使う、ナイーブなAttentionのモジュール。

第6章の行列積に行列の枚数の軸を足したカーネルと、
第8章のsoftmaxを並べ、SとPをカーネル起動の境目でグローバルメモリに置く。
"""

# ── 写経 12.3-1 モジュールとカーネルをimportし、定数の型を定義する ──
pass  # 書いたらこの行を消す
# ── 写経 12.3-1 ここまで ──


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
    # ── 写経 12.3-2 S・P・Outを確保し、Q・K・Vとともに行列積に渡すshapeにする ──
    pass  # 書いたらこの行を消す
    # ── 写経 12.3-2 ここまで ──

    # ── 写経 12.3-3 カーネル起動1: S = Q Kᵀ（batch_matmul_kernel） ──
    pass  # 書いたらこの行を消す
    # ── 写経 12.3-3 ここまで ──

    # ── 写経 12.3-5 カーネル起動2: Sに1/√dを掛けてマスクする ──
    pass  # 書いたらこの行を消す
    # ── 写経 12.3-5 ここまで ──

    # ── 写経 12.3-7 カーネル起動3: P = softmax(S′)（配列はS。第8章のsoftmax） ──
    pass  # 書いたらこの行を消す
    # ── 写経 12.3-7 ここまで ──

    # ── 写経 12.3-8 カーネル起動4: Out = P V（batch_matmul_kernel） ──
    pass  # 書いたらこの行を消す
    # ── 写経 12.3-8 ここまで ──


@ct.kernel
def scale_mask_kernel(S, qk_scale, CAUSAL: ConstBool,
                      TILE_M: ConstInt, TILE_N: ConstInt):
    # ── 写経 12.3-6 Sのタイルに1/√dを掛け、因果マスクの位置を −∞ にする ──
    pass  # 書いたらこの行を消す
    # ── 写経 12.3-6 ここまで ──


@ct.kernel
def batch_matmul_kernel(
    A, B, C,
    TILE_M: ct.Constant[int], TILE_N: ct.Constant[int],
    TILE_K: ct.Constant[int]
):
    # ── 写経 12.3-4 第6章のmatmul_kernelに、行列の枚数の軸を足した行列積 ──
    pass  # 書いたらこの行を消す
    # ── 写経 12.3-4 ここまで ──


def forward(module, query, key, value, attention_mask, **kwargs):
    """TransformersのAttention層から呼ばれるAttention関数。

    引数の並びはTransformersのAttention層が指定する。
    query: Q、shapeは [1, num_q_heads, seq_len_q, head_dim]
    key・value: KとV、shapeは [1, num_kv_heads, seq_len_kv, head_dim]
    attention_mask: カーネル側で因果マスクを掛けるため使わない
    module・**kwargs（dropout・scalingなど）: 使わない
    戻り値: (出力, None)。出力のshapeは [1, seq_len_q, num_q_heads, head_dim]
    """
    # ── 写経 12.2-2 attentionを呼び、軸を入れ替えて返す ──
    pass  # 書いたらこの行を消す
    # ── 写経 12.2-2 ここまで ──


if __name__ == "__main__":
    # ── 写経 12.4-1 単体の突き合わせ: モデルと同じshapeの乱数でSDPAと比べる ──
    pass  # 書いたらこの行を消す
    # ── 写経 12.4-1 ここまで ──
