"""同じ行列積をCPU（FP32）・GPU（FP32）・GPU（BF16）で計測し、
実行時間と倍率を表2枚で出す。
"""

import torch
from torch.utils.benchmark import Timer

# 正方行列のサイズN（N行N列）
# 2の10乗・12乗・14乗でNを4倍ずつ（要素の数は16倍ずつ）大きくする
# 最大の16,384はCPUの計測に数十秒かかる
SIZES = (1_024, 4_096, 16_384)


def bench(size, dtype, device):
    """size x sizeの行列積を計測し、1回あたりの時間（中央値）をミリ秒で返す。
    size: 正方行列の行数と列数
    dtype: 行列の型（torch.float32かtorch.bfloat16）
    device: 行列を置く場所（"cpu"か"cuda"）"""
    # 乱数で埋めた正方行列を2つ作る
    A = torch.randn(size, size, dtype=dtype, device=device)
    B = torch.randn(size, size, dtype=dtype, device=device)

    # 既製の計測器Timerで、行列積を繰り返し実行して時間を測る
    # 計測器は既定でCPUを1スレッドに絞るので、全コアで測るようスレッド数を渡す
    timer = Timer(stmt="A @ B", globals={"A": A, "B": B},
                  num_threads=torch.get_num_threads())
    # 行列積を繰り返し、合計が1秒以上になるまで測る
    # 繰り返しの中央値を、秒からミリ秒に直して返す
    return timer.blocked_autorange(min_run_time=1.0).median * 1e3


def main():
    # 表の行を格納するリスト
    # 表の1行に、サイズと、CPU FP32・GPU FP32・GPU BF16の計測値を入れる
    # 各条件の計測値は、行列積1回の時間（ミリ秒）
    rows = []
    for size in SIZES:
        cpu_fp32_ms = bench(size, torch.float32, "cpu")
        gpu_fp32_ms = bench(size, torch.float32, "cuda")
        gpu_bf16_ms = bench(size, torch.bfloat16, "cuda")
        rows.append((size, cpu_fp32_ms, gpu_fp32_ms, gpu_bf16_ms))

    # 表1: 同じFP32どうしのCPUとGPU
    print(
        "| 行列サイズN | CPU FP32 (ms) | GPU FP32 (ms) "
        "| CPU / GPU |\n|---:|---:|---:|---:|"
    )
    for size, cpu_fp32_ms, gpu_fp32_ms, _ in rows:
        print(
            f"| {size} | {cpu_fp32_ms:.3f} | {gpu_fp32_ms:.3f} "
            f"| {cpu_fp32_ms / gpu_fp32_ms:.1f} 倍 |"
        )

    # 表2: GPUのFP32とBF16
    print(
        "\n| 行列サイズN | GPU FP32 (ms) | GPU BF16 (ms) "
        "| FP32 / BF16 |\n|---:|---:|---:|---:|"
    )
    for size, _, gpu_fp32_ms, gpu_bf16_ms in rows:
        print(
            f"| {size} | {gpu_fp32_ms:.3f} | {gpu_bf16_ms:.3f} "
            f"| {gpu_fp32_ms / gpu_bf16_ms:.1f} 倍 |"
        )


if __name__ == "__main__":
    main()
