"""行列積のカーネルと、グリッドを決めて起動する関数。"""

import cuda.tile as ct
import torch

# 行列A・B・Cの行数と列数
# 行列1枚は約67 MBで、GB10のL2キャッシュ（約25 MB）に収まらない
# 4,096はタイルの大きさ（64・32）で割り切れる
MAT_SIZE = 4_096

# tile_matmulが使うタイルのshapeの既定値（各次元は2のべき乗）
# MはCのタイルの行数、NはCのタイルの列数、KはAの列とBの行を分割する幅
DEFAULT_TILE_M = 64
DEFAULT_TILE_N = 64
DEFAULT_TILE_K = 32


@ct.kernel
def matmul_kernel(
    A, B, C,
    TILE_M: ct.Constant[int], TILE_N: ct.Constant[int],
    TILE_K: ct.Constant[int]
):
    # 6.3-1 行列積のカーネル: 計算するCのタイルの番号とaccの用意
    # A: FP32の入力行列、shapeは [M, K]
    # B: FP32の入力行列、shapeは [K, N]
    # C: FP32の出力行列、shapeは [M, N]

    # このブロックが計算するCのタイルの行の番号
    c_row_tile_idx = ct.bid(0)
    # このブロックが計算するCのタイルの列の番号
    c_col_tile_idx = ct.bid(1)

    # 積和を累積するFP32のタイル（アキュムレータ）を0で用意
    acc = ct.full((TILE_M, TILE_N), 0.0, dtype=ct.float32)

    # 6.3-2 K方向のループ: AとBのタイルを読み、積和する
    # KをTILE_Kずつに分割したタイルの枚数（ループの回数）
    num_k_tiles = ct.cdiv(A.shape[-1], TILE_K)

    for k in range(num_k_tiles):
        # Aから[TILE_M, TILE_K]のタイルを読み込む
        # 積和の結果を変えないよう、Kの端からはみ出した要素は0で埋めて読む
        a_tile = ct.load(
            A, index=(c_row_tile_idx, k), shape=(TILE_M, TILE_K),
            padding_mode=ct.PaddingMode.ZERO
        )

        # Bから[TILE_K, TILE_N]のタイルを読み込む
        b_tile = ct.load(
            B, index=(k, c_col_tile_idx), shape=(TILE_K, TILE_N),
            padding_mode=ct.PaddingMode.ZERO
        )

        # Tensor Coreで掛けるために、FP32のタイルをTF32へ変換する
        a_tf32 = a_tile.astype(ct.tfloat32)
        b_tf32 = b_tile.astype(ct.tfloat32)

        # a_tf32とb_tf32の積をaccへ足し込む（Tensor Coreの命令）
        acc = ct.mma(a_tf32, b_tf32, acc)

    # 6.3-3 積和の結果をCへ書き戻す
    # Cの端からはみ出した行・列の書き込みはct.storeが捨てる
    ct.store(C, index=(c_row_tile_idx, c_col_tile_idx), tile=acc)


def tile_matmul(A, B, tile_m=DEFAULT_TILE_M, tile_n=DEFAULT_TILE_N):
    """行列Aと行列Bの行列積を計算して返す。

    A: 2次元のFP32行列、shapeは [M, K]
    B: 2次元のFP32行列、shapeは [K, N]
    tile_m・tile_n: 出力Cを分割するタイルの行数・列数（2のべき乗）
    戻り値: 2次元のFP32行列、shapeは [M, N]
    """
    # 6.3-4 行列積の起動: グリッドを決めてカーネルを起動する
    M, _ = A.shape
    _, N = B.shape

    C = torch.empty((M, N), dtype=A.dtype, device="cuda")
    num_c_row_tiles = ct.cdiv(M, tile_m)
    num_c_col_tiles = ct.cdiv(N, tile_n)
    # グリッドの2軸の大きさ: Cの行のタイルの枚数・Cの列のタイルの枚数
    grid = (num_c_row_tiles, num_c_col_tiles)
    # matmul_kernel()の引数
    kernel_args = (A, B, C, tile_m, tile_n, DEFAULT_TILE_K)

    ct.launch(torch.cuda.current_stream(), grid, matmul_kernel, kernel_args)
    return C


def main():
    # 入力の行列の準備（FP32）
    A = torch.randn(MAT_SIZE, MAT_SIZE, device="cuda")
    B = torch.randn(MAT_SIZE, MAT_SIZE, device="cuda")

    # 自作のカーネルで行列積を実行
    actual = tile_matmul(A, B)

    # 参照側のtorch.matmulの計算精度をTF32に揃える
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    expected = torch.matmul(A, B)
    # torch.matmulの結果との差が、許容誤差に収まるかを確かめる
    # 許容誤差はPyTorchのFP32の既定値（rtol=1.3e-6・atol=1e-5）を流用する
    # 許容誤差に収まらなければ、ずれた要素の数と最大の差を示す例外で止まる
    torch.testing.assert_close(actual, expected)

    print(
        f"行列サイズ: ({MAT_SIZE}, {MAT_SIZE}, {MAT_SIZE}) | "
        f"タイル: ({DEFAULT_TILE_M}, {DEFAULT_TILE_N}, "
        f"{DEFAULT_TILE_K}) | "
        "PyTorchの行列積と一致"
    )


if __name__ == "__main__":
    main()
