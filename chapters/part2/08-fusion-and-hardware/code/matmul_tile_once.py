"""第6章の行列積を1回起動し、同じタイルの大きさのカーネルをcubinへ書き出す。"""

import sys

from cuda.tile.compilation import (
    CallingConvention, KernelSignature, export_kernel
)
import torch

# 本書の第6章で作った行列積のカーネルと実行する関数と、
# tile_matmulがカーネルに渡すK方向の幅
from gpusensei.ch06.matmul_tile import DEFAULT_TILE_K, matmul_kernel, tile_matmul

# 8.7-1 ncuに測らせる行列積を、タイルの行数と列数を指定して1回起動する

# Cのタイルの行数と列数（TILE_M = TILE_N）
# python matmul_tile_once.py 128 の128のように、スクリプト名のあとの数で指定する
tile_size = int(sys.argv[1])

# 行列の行数と列数（A・B・Cとも同じ。第6章の行列積と同じ4,096）
# 行列1枚は約67 MBで、GB10のL2キャッシュ（約25 MB）に収まらない
# 4,096は指定するタイルの大きさで割り切れる
MAT_SIZE = 4_096

# FP32の入力行列
# 乱数を作るカーネルをncuの記録に混ぜないため、CPUで作ってGPUへ移す
A = torch.randn(MAT_SIZE, MAT_SIZE).cuda()
B = torch.randn(MAT_SIZE, MAT_SIZE).cuda()

C = tile_matmul(A, B, tile_m=tile_size, tile_n=tile_size)
# カーネルの起動は完了を待たずに戻るので、カーネルが終わるまで待つ
torch.cuda.synchronize()

# 8.7-2 cuobjdumpで読むcubinを書き出す

# matmul_kernel()の引数
kernel_args = (A, B, C, tile_size, tile_size, DEFAULT_TILE_K)
# tile_matmulのct.launchと同じ引数からシグネチャを作る
# 呼び出し規約は、cuTileのドキュメントが勧めるv2
signature = KernelSignature.from_kernel_args(
    matmul_kernel, kernel_args, CallingConvention.cutile_python_v2()
)
# gpu_codeはコンパイルする先のGPUの名前を指定する引数
# sm_121はGB10に対応するGPUの名前
# output_formatは書き出すファイルの形式で、ここではcubinを指定する
export_kernel(
    matmul_kernel, [signature], f"matmul_{tile_size}.cubin",
    gpu_code="sm_121", output_format="cubin"
)
