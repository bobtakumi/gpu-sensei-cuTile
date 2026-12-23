"""入力配列を読み、出力配列へ書き出すカーネルで、実効帯域を測る。"""

import statistics

import cuda.tile as ct
import torch

# 本書の7.2節で作った計測の関数
from gpusensei.ch07.measure import measure_ms

# タイルの大きさの既定値（第6章と同じ。1タイルあたりの要素数）
# タイルの大きさは2のべき乗のみ
DEFAULT_TILE_SIZE = 256
# コピーする配列の要素数（7.2節と同じくL2キャッシュに収まらないサイズに設定）
NUM_ELEMENTS = 2 ** 26


@ct.kernel
def copy_kernel(copy_from, copy_to, TILE_SIZE: ct.Constant[int]):
    # 7.5-1 コピーのカーネル: copy_fromのタイルをcopy_toへ書き出す
    # copy_from: 1次元のFP32入力配列
    # copy_to: copy_fromと同じ長さのFP32出力配列
    # TILE_SIZE: 1タイルあたりの要素数（2のべき乗）
    tile_idx = ct.bid(0)
    tile = ct.load(copy_from, index=(tile_idx,), shape=(TILE_SIZE,))
    ct.store(copy_to, index=(tile_idx,), tile=tile)


def copy_tile(copy_from):
    """copy_fromの全要素を別の配列へコピーして返す。

    copy_from: 1次元のFP32配列
    戻り値: copy_fromと同じshape・dtypeの新しい配列
    """
    # 7.5-2 コピーの起動: グリッドを決めてカーネルを起動する
    copy_to = torch.empty_like(copy_from)
    # ブロックの数: 要素数をタイルの大きさで割って切り上げる
    num_tiles = ct.cdiv(copy_from.numel(), DEFAULT_TILE_SIZE)
    grid = (num_tiles,)
    # copy_kernel()の引数
    kernel_args = (copy_from, copy_to, DEFAULT_TILE_SIZE)
    ct.launch(torch.cuda.current_stream(), grid, copy_kernel, kernel_args)
    return copy_to


def main():
    copy_from = torch.rand(NUM_ELEMENTS, device="cuda")

    _, durations_ms = measure_ms(copy_tile, copy_from)
    steady_median_ms = statistics.median(durations_ms)
    # 1回のコピーで読み書きする2配列分の合計バイト数
    total_bytes = 2 * NUM_ELEMENTS * copy_from.element_size()
    # ミリ秒を秒に、バイトをGBに直して割る
    bandwidth_gbps = (total_bytes / (steady_median_ms * 1e-3)) / 1e9

    print(
        f"コピーカーネル（要素数 {NUM_ELEMENTS}）: "
        f"中央値 {steady_median_ms:.3f} ms | "
        f"実効帯域 {bandwidth_gbps:.2f} GB/s"
    )


if __name__ == "__main__":
    main()
