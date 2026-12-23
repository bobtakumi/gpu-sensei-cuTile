# このファイルは写経用で、元のコードは chapters/part4/15-flash-attention-impl/code/cutile_fa2_attn.py です。
# 「# ── 写経 15.2-1 倍率と出力の配列と因果マスクの有無を用意し、fa2_kernelを起動する ──」から「# ── 写経 15.2-1 ここまで ──」までが、本文の「# 15.2-1 倍率と出力の配列と因果マスクの有無を用意し、fa2_kernelを起動する」を持つ枠にあたります。
# 「pass  # 書いたらこの行を消す」の行を、枠の番号の行の次の行から枠の終わりまでの行で置き換えます。引数の並びの中の枠には pass が無く、印と閉じ括弧のあいだに書きます。
# 印のあいだに最初から在る行(デコレータ・def の行・docstring・引数の閉じ括弧)と、印の外の行は書きません。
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
    # ── 写経 15.2-1 倍率と出力の配列と因果マスクの有無を用意し、fa2_kernelを起動する ──
    pass  # 書いたらこの行を消す
    # ── 写経 15.2-1 ここまで ──


@ct.kernel
def fa2_kernel(
    # ── 写経 15.2-2 カーネルの引数 ──
):
    pass  # 書いたらこの行を消す
    # ── 写経 15.2-2 ここまで ──

    # ── 写経 15.2-3 ループの前の準備 ──
    pass  # 書いたらこの行を消す
    # ── 写経 15.2-3 ここまで ──

    for kv_tile_idx in range(num_kv_tiles):
        # ── 写経 15.2-4 ループの先頭: Kのトークン番号の計算とK・Vタイルのロード ──
        pass  # 書いたらこの行を消す
        # ── 写経 15.2-4 ここまで ──

        # ── 写経 15.2-5 S = Q Kᵀとマスク ──
        pass  # 書いたらこの行を消す
        # ── 写経 15.2-5 ここまで ──

        # ── 写経 15.2-6 オンラインSoftmaxの更新 ──
        pass  # 書いたらこの行を消す
        # ── 写経 15.2-6 ここまで ──

    # ── 写経 15.2-7 出力の正規化と書き出し ──
    pass  # 書いたらこの行を消す
    # ── 写経 15.2-7 ここまで ──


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
