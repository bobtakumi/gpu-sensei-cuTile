# このファイルは写経用で、元のコードは chapters/part2/06-cutile-first-step/code/matmul_tile.py です。
# 「# ── 写経 6.3-1 行列積のカーネル: 計算するCのタイルの番号とaccの用意 ──」から「# ── 写経 6.3-1 ここまで ──」までが、本文の「# 6.3-1 行列積のカーネル: 計算するCのタイルの番号とaccの用意」を持つ枠にあたります。
# 「pass  # 書いたらこの行を消す」の行を、枠の番号の行の次の行から枠の終わりまでの行で置き換えます。
# 印のあいだに最初から在る行(デコレータ・def の行・docstring・引数の閉じ括弧)と、印の外の行は書きません。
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
    # ── 写経 6.3-1 行列積のカーネル: 計算するCのタイルの番号とaccの用意 ──
    pass  # 書いたらこの行を消す
    # ── 写経 6.3-1 ここまで ──

    # ── 写経 6.3-2 K方向のループ: AとBのタイルを読み、積和する ──
    pass  # 書いたらこの行を消す
    # ── 写経 6.3-2 ここまで ──

    # ── 写経 6.3-3 積和の結果をCへ書き戻す ──
    pass  # 書いたらこの行を消す
    # ── 写経 6.3-3 ここまで ──


def tile_matmul(A, B, tile_m=DEFAULT_TILE_M, tile_n=DEFAULT_TILE_N):
    """行列Aと行列Bの行列積を計算して返す。

    A: 2次元のFP32行列、shapeは [M, K]
    B: 2次元のFP32行列、shapeは [K, N]
    tile_m・tile_n: 出力Cを分割するタイルの行数・列数（2のべき乗）
    戻り値: 2次元のFP32行列、shapeは [M, N]
    """
    # ── 写経 6.3-4 行列積の起動: グリッドを決めてカーネルを起動する ──
    pass  # 書いたらこの行を消す
    # ── 写経 6.3-4 ここまで ──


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
