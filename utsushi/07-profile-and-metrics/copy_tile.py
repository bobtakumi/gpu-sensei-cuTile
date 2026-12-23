# このファイルは写経用で、元のコードは chapters/part2/07-profile-and-metrics/code/copy_tile.py です。
# 「# ── 写経 7.5-1 コピーのカーネル: copy_fromのタイルをcopy_toへ書き出す ──」から「# ── 写経 7.5-1 ここまで ──」までが、本文の「# 7.5-1 コピーのカーネル: copy_fromのタイルをcopy_toへ書き出す」を持つ枠にあたります。
# 「pass  # 書いたらこの行を消す」の行を、枠の番号の行の次の行から枠の終わりまでの行で置き換えます。
# 印のあいだに最初から在る行(デコレータ・def の行・docstring・引数の閉じ括弧)と、印の外の行は書きません。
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
    # ── 写経 7.5-1 コピーのカーネル: copy_fromのタイルをcopy_toへ書き出す ──
    pass  # 書いたらこの行を消す
    # ── 写経 7.5-1 ここまで ──


def copy_tile(copy_from):
    """copy_fromの全要素を別の配列へコピーして返す。

    copy_from: 1次元のFP32配列
    戻り値: copy_fromと同じshape・dtypeの新しい配列
    """
    # ── 写経 7.5-2 コピーの起動: グリッドを決めてカーネルを起動する ──
    pass  # 書いたらこの行を消す
    # ── 写経 7.5-2 ここまで ──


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
