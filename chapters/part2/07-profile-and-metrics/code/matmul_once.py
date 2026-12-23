"""第6章の行列積を1回起動し、ncuの記録をこのカーネル1本に絞る。"""

import torch

# 本書の第6章で作った行列積を実行する関数
from gpusensei.ch06.matmul_tile import tile_matmul

# 7.5-4 ncuに測らせる行列積を1回起動する

# 第6章の行列積と同じFP32の入力行列（4,096 × 4,096）
# 1枚は約67 MBで、L2（約25 MB）を超える大きさ（7.2節と同じ）
# 乱数を作るカーネルをncuの記録に混ぜないため、入力はCPUで作ってGPUへ移す
A = torch.randn(4_096, 4_096).cuda()
B = torch.randn(4_096, 4_096).cuda()
tile_matmul(A, B)
# カーネルの起動は完了を待たずに戻るので、カーネルが終わるまで待つ
torch.cuda.synchronize()
