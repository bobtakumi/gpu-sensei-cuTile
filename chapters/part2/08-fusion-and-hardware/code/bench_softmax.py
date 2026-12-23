"""融合なしの実装と融合した実装のSoftmaxの結果をtorch.softmaxと突き合わせ、
所要時間を測る。"""

import statistics

import torch

# 本書の7.2節で作った計測の関数
from gpusensei.ch07.measure import measure_ms
# 本書の8.4節で作った融合なしの実装と融合した実装のSoftmax
from gpusensei.ch08.softmax_fused_tile import fused_softmax
from gpusensei.ch08.softmax_unfused_tile import unfused_softmax

# SoftmaxにかけるFP32の入力行列の行数と列数
# 行列1枚の大きさは0.537 GBになる
# GB10のL2キャッシュ（約25 MB）に収まらない大きさに設定する
NUM_ROWS = 32_768
NUM_COLS = 4_096


def main():
    X = torch.randn(NUM_ROWS, NUM_COLS, device="cuda")

    expected = torch.softmax(X, dim=-1)
    unfused_out = unfused_softmax(X)
    fused_out = fused_softmax(X)
    # 2つの実装とtorch.softmaxの差が許容誤差に収まるかを確かめる
    # 許容誤差はPyTorchのFP32の既定値（rtol=1.3e-6・atol=1e-5）を流用する
    # 収まらなければ、ずれた要素の数と最大の差を示す例外で止まる
    torch.testing.assert_close(unfused_out, expected)
    torch.testing.assert_close(fused_out, expected)
    print(
        f"入力 [{NUM_ROWS}x{NUM_COLS}]: "
        "融合なし・融合ありともtorch.softmaxと一致"
    )

    # 2つの実装の所要時間を測り、ウォームアップのあとに測った回の中央値を取る
    _, unfused_durations_ms = measure_ms(unfused_softmax, X)
    _, fused_durations_ms = measure_ms(fused_softmax, X)
    unfused_ms = statistics.median(unfused_durations_ms)
    fused_ms = statistics.median(fused_durations_ms)

    print(f"融合なし: {unfused_ms:.3f} ms")
    print(
        f"融合あり: {fused_ms:.3f} ms"
        f"（短縮比: {unfused_ms / fused_ms:.2f} 倍）"
    )


if __name__ == "__main__":
    main()
