# このファイルは写経用で、元のコードは chapters/part3/10-attention-compute/code/attention_numpy.py です。
# 「# ── 写経 10.5-1 行ごとにsoftmaxを取る ──」から「# ── 写経 10.5-1 ここまで ──」までが、本文の「# 10.5-1 行ごとにsoftmaxを取る」を持つ枠にあたります。
# 「pass  # 書いたらこの行を消す」の行を、枠の番号の行の次の行から枠の終わりまでの行で置き換えます。
# 印のあいだに最初から在る行(デコレータ・def の行・docstring・引数の閉じ括弧)と、印の外の行は書きません。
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
    # ── 写経 10.5-1 行ごとにsoftmaxを取る ──
    pass  # 書いたらこの行を消す
    # ── 写経 10.5-1 ここまで ──


def attention_token_by_token(Q, K, V):
    """QとKの行数が同じとき（prefill）のAttentionの出力を1トークンずつ計算して返す。

    Q・K・V: shapeは [トークン, ヘッド次元]
    戻り値: 出力配列、shapeは [トークン, ヘッド次元]
    """
    # ── 写経 10.5-2 1トークンずつの3つの計算をQの行の数だけ繰り返す ──
    pass  # 書いたらこの行を消す
    # ── 写経 10.5-2 ここまで ──


def attention_causal(Q, K, V):
    """QとKの行数が同じとき（prefill）のAttentionの出力を返す。

    Q・K・V: shapeは [トークン, ヘッド次元]
    戻り値: Qと同じshape
    """
    # ── 写経 10.5-3 複数トークンをまとめた行列の式に因果マスクを足す ──
    pass  # 書いたらこの行を消す
    # ── 写経 10.5-3 ここまで ──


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

    # ── 写経 10.5-4 1トークンずつの計算と行列の式を比べる ──
    pass  # 書いたらこの行を消す
    # ── 写経 10.5-4 ここまで ──

    # ── 写経 10.5-5 行列の式とPyTorchのSDPAを比べる ──
    pass  # 書いたらこの行を消す
    # ── 写経 10.5-5 ここまで ──


if __name__ == "__main__":
    main()
