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
