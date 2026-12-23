"""第6章の行列積を、Cのタイルの行数と列数を4通りに変えて測る。

結果をtorch.matmulの結果と突き合わせ、
所要時間をcuBLAS（NVIDIAの行列演算ライブラリ）と並べて表示する。"""

import statistics

import torch

# 本書の第6章で作った行列積を実行する関数
from gpusensei.ch06.matmul_tile import tile_matmul
# 本書の7.2節で作った計測の関数
from gpusensei.ch07.measure import measure_ms

# 行列の行数と列数（A・B・Cとも同じ。第6章の行列積に合わせた大きさ）
# 行列1枚は約67 MBで、GB10のL2キャッシュ（約25 MB）に収まらない
# 4,096は4通りのタイルの大きさ（32・64・128・256）で割り切れる
MAT_SIZE = 4_096


def main():
    # 入力の行列（FP32）
    A = torch.randn(MAT_SIZE, MAT_SIZE, device="cuda")
    B = torch.randn(MAT_SIZE, MAT_SIZE, device="cuda")

    # 以降のtorch.matmul（結果を突き合わせる参照と、比べるcuBLAS）に
    # TF32を使うことを許し、自作のカーネルと計算の精度を揃える
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    expected = torch.matmul(A, B)

    print(f"行列サイズ: {MAT_SIZE} x {MAT_SIZE} x {MAT_SIZE}")
    print("タイルごとの所要時間:")

    # Cのタイルの行数と列数（TILE_M = TILE_N）を4通りに変える
    for tile_size in (32, 64, 128, 256):
        # 自作の行列積
        actual = tile_matmul(A, B, tile_m=tile_size, tile_n=tile_size)
        # torch.matmulの結果との差が許容誤差に収まるかを確かめる
        # 許容誤差はPyTorchのFP32の既定値（rtol=1.3e-6・atol=1e-5）を流用する
        # 収まらなければ、ずれた要素の数と最大の差を示す例外で止まる
        torch.testing.assert_close(actual, expected)

        # 自作の行列積の所要時間を測り、ウォームアップのあとに
        # 測った回の中央値を表示する
        _, tile_durations_ms = measure_ms(
            tile_matmul, A, B, tile_m=tile_size, tile_n=tile_size
        )
        tile_median_ms = statistics.median(tile_durations_ms)
        print(
            f"  タイル {tile_size:3d} x {tile_size:3d}: "
            f"中央値 {tile_median_ms:.3f} ms"
        )

    # 比べる相手のcuBLAS（TF32）の所要時間を、
    # 自作の行列積と同じ計測関数（measure_ms）で測る
    _, cublas_durations_ms = measure_ms(torch.matmul, A, B)
    cublas_median_ms = statistics.median(cublas_durations_ms)
    print(f"  cuBLAS (TF32): 中央値 {cublas_median_ms:.3f} ms")
    # 4通りすべての照合を通ったあとで一致を表示する
    print("4通りのタイルともtorch.matmulと一致")


if __name__ == "__main__":
    main()
