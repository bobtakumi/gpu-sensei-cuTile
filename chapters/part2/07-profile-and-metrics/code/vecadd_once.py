"""第6章のベクトル加算を1回起動し、ncuの記録をこのカーネル1本に絞る。"""

import torch

# 本書の第6章で作ったベクトル加算を実行する関数
from gpusensei.ch06.vecadd_tile import vecadd

# 7.5-3 ncuに測らせるベクトル加算を1回起動する

# 入力配列の要素数（7.2節と同じくL2キャッシュに収まらないサイズに設定）
NUM_ELEMENTS = 2 ** 26
# 乱数を作るカーネルをncuの記録に混ぜないため、入力はCPUで作ってGPUへ移す
vector_a = torch.rand(NUM_ELEMENTS).cuda()
vector_b = torch.rand(NUM_ELEMENTS).cuda()
vecadd(vector_a, vector_b)
# カーネルの起動は完了を待たずに戻るので、カーネルが終わるまで待つ
torch.cuda.synchronize()
