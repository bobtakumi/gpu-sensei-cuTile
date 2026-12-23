"""第6章のベクトル加算と行列積の所要時間を、7.2節のmeasure_msで測る。"""

import statistics
import torch

# 本書の第6章で作ったベクトル加算と行列積を実行する関数
from gpusensei.ch06.vecadd_tile import vecadd
from gpusensei.ch06.matmul_tile import tile_matmul
# 本書の7.2節で作った計測の関数
from gpusensei.ch07.measure import measure_ms

# ベクトルの要素数。L2キャッシュに収まらないサイズに設定
NUM_ELEMENTS = 2 ** 26


def main():
    vector_a = torch.rand(NUM_ELEMENTS, device="cuda")
    vector_b = torch.rand(NUM_ELEMENTS, device="cuda")
    # 行列積の入力となるFP32行列（第6章と同じ4,096 × 4,096）
    # 1枚は約67 MBで、L2（約25 MB）を超える大きさ
    A = torch.randn(4_096, 4_096, device="cuda")
    B = torch.randn(4_096, 4_096, device="cuda")
    # 測るカーネルの並び（名前、実行する関数、引数）
    benchmarks = [
        ("ベクトル加算", vecadd, (vector_a, vector_b)),
        ("行列積", tile_matmul, (A, B))
    ]

    # 2つのカーネルをどちらもmeasure_msで測り、初回と定常の値を表示する
    for kernel_name, target_fn, fn_args in benchmarks:
        first_ms, durations_ms = measure_ms(target_fn, *fn_args)
        steady_median_ms = statistics.median(durations_ms)
        print(
            f"{kernel_name}: 初回 {first_ms:.3f} ms, "
            f"定常中央値 {steady_median_ms:.3f} ms"
        )


if __name__ == "__main__":
    main()
