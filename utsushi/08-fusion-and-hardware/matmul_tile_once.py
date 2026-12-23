# このファイルは写経用で、元のコードは chapters/part2/08-fusion-and-hardware/code/matmul_tile_once.py です。
# 「# ── 写経 8.7-1 ncuに測らせる行列積を、タイルの行数と列数を指定して1回起動する ──」から「# ── 写経 8.7-1 ここまで ──」までが、本文の「# 8.7-1 ncuに測らせる行列積を、タイルの行数と列数を指定して1回起動する」を持つ枠にあたります。
# 「pass  # 書いたらこの行を消す」の行を、枠の番号の行の次の行から枠の終わりまでの行で置き換えます。
# 印のあいだに最初から在る行(デコレータ・def の行・docstring・引数の閉じ括弧)と、印の外の行は書きません。
"""第6章の行列積を1回起動し、同じタイルの大きさのカーネルをcubinへ書き出す。"""

import sys

from cuda.tile.compilation import (
    CallingConvention, KernelSignature, export_kernel
)
import torch

# 本書の第6章で作った行列積のカーネルと実行する関数と、
# tile_matmulがカーネルに渡すK方向の幅
from gpusensei.ch06.matmul_tile import DEFAULT_TILE_K, matmul_kernel, tile_matmul

# ── 写経 8.7-1 ncuに測らせる行列積を、タイルの行数と列数を指定して1回起動する ──
pass  # 書いたらこの行を消す
# ── 写経 8.7-1 ここまで ──

# ── 写経 8.7-2 cuobjdumpで読むcubinを書き出す ──
pass  # 書いたらこの行を消す
# ── 写経 8.7-2 ここまで ──
