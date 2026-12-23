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
    # 10.5-6 GQAでQのヘッドごとに読むK/Vのヘッドを選ぶ

    num_q_heads, _, _ = Q.shape
    num_kv_heads, _, _ = K.shape
    # 1本のK/Vのヘッドを共有するQのヘッドの数（LLM-jp-4.1 8Bでは4本）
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
