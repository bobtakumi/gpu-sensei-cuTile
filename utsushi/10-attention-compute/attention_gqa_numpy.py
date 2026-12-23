# このファイルは写経用で、元のコードは chapters/part3/10-attention-compute/code/attention_gqa_numpy.py です。
# 「# ── 写経 10.5-6 GQAでQのヘッドごとに読むK/Vのヘッドを選ぶ ──」から「# ── 写経 10.5-6 ここまで ──」までが、本文の「# 10.5-6 GQAでQのヘッドごとに読むK/Vのヘッドを選ぶ」を持つ枠にあたります。
# 「pass  # 書いたらこの行を消す」の行を、枠の番号の行の次の行から枠の終わりまでの行で置き換えます。
# 印のあいだに最初から在る行(デコレータ・def の行・docstring・引数の閉じ括弧)と、印の外の行は書きません。
"""NumPyで書いたGQAを、
PyTorchのSDPA（既製のAttentionの関数）と突き合わせる。"""

import numpy as np
import torch
import torch.nn.functional as F

from attention_numpy import attention_causal

# LLM-jp-4.1 8Bの諸元（10.1節）
NUM_Q_HEADS = 32
NUM_KV_HEADS = 8
HEAD_DIM = 128


def attention_gqa(Q, K, V):
    """GQAの出力を返す。

    Q: shapeは [Qのヘッド数, トークン, ヘッド次元]
    K・V: shapeは [K/Vのヘッド数, トークン, ヘッド次元]
    戻り値: Qと同じshape
    """
    # ── 写経 10.5-6 GQAでQのヘッドごとに読むK/Vのヘッドを選ぶ ──
    pass  # 書いたらこの行を消す
    # ── 写経 10.5-6 ここまで ──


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

    # ── 写経 10.5-7 GQAと、enable_gqa=TrueのSDPAを比べる ──
    pass  # 書いたらこの行を消す
    # ── 写経 10.5-7 ここまで ──


if __name__ == "__main__":
    main()
