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
    # 10.5-1 行ごとにsoftmaxを取る

    # 行ごとの最大値
    m = np.max(s, axis=-1, keepdims=True)
    exp_s = np.exp(s - m)
    # 行ごとの分母（expの合計値）
    row_sum = np.sum(exp_s, axis=-1, keepdims=True)
    return exp_s / row_sum


def attention_token_by_token(Q, K, V):
    """QとKの行数が同じとき（prefill）のAttentionの出力を1トークンずつ計算して返す。

    Q・K・V: shapeは [トークン, ヘッド次元]
    戻り値: 出力配列、shapeは [トークン, ヘッド次元]
    """
    # 10.5-2 1トークンずつの3つの計算をQの行の数だけ繰り返す

    _, head_dim = Q.shape
    outputs = []
    # i番目のトークンのクエリ
    for i, q in enumerate(Q):
        # 自分自身とそれより前のトークンのk・vを取り出す
        K_past = K[: i + 1]
        V_past = V[: i + 1]
        # 1. qとKの内積でスコアを出す（√dで割る）
        scores = (q @ K_past.T) / np.sqrt(head_dim)
        # 2. スコアをsoftmaxで、合計すると1になる重みにする
        weights = softmax_rows(scores)
        # 3. vの重みつき和
        outputs.append(weights @ V_past)
    return np.array(outputs)


def attention_causal(Q, K, V):
    """QとKの行数が同じとき（prefill）のAttentionの出力を返す。

    Q・K・V: shapeは [トークン, ヘッド次元]
    戻り値: Qと同じshape
    """
    # 10.5-3 複数トークンをまとめた行列の式に因果マスクを足す

    seq_len, head_dim = Q.shape
    # スコア行列S（√dで割る前）
    S = Q @ K.T
    # 未来の位置（対角より右上）を -inf にするマスク
    mask = np.triu(np.full((seq_len, seq_len), -np.inf), k=1)
    # Sを√dで割って因果マスクを足し、行ごとのsoftmaxで確率行列Pにする
    P = softmax_rows(S / np.sqrt(head_dim) + mask)
    return P @ V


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

    # 10.5-4 1トークンずつの計算と行列の式を比べる
    expected = attention_causal(Q, K, V)
    actual = attention_token_by_token(Q, K, V)
    max_diff = np.max(np.abs(actual - expected))
    print(f"1トークンずつと行列の式: 最大絶対誤差 {max_diff:.2e}")
    np.testing.assert_allclose(actual, expected, atol=atol)

    # 10.5-5 行列の式とPyTorchのSDPAを比べる
    sdpa_output = F.scaled_dot_product_attention(
        torch.from_numpy(Q), torch.from_numpy(K), torch.from_numpy(V),
        is_causal=True, scale=1 / np.sqrt(HEAD_DIM)
    ).numpy()
    max_diff = np.max(np.abs(expected - sdpa_output))
    print(f"行列の式とPyTorch SDPA: 最大絶対誤差 {max_diff:.2e}")
    np.testing.assert_allclose(expected, sdpa_output, atol=atol)


if __name__ == "__main__":
    main()
