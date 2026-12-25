"""4回のカーネル起動ごとの所要時間とDRAMへのリクエスト量を
ncuで測るために、第12章のナイーブなAttentionを1回呼ぶ。
"""

import torch

# 第12章で作ったナイーブなAttention
from gpusensei.ch12.cutile_naive_attn import attention
# LLM-jp-4.2 8Bのヘッド数とヘッド次元を定義したmini-inferの設定
from gpusensei.mini_infer import config

# 13.2-1 ナイーブなAttentionの1回分の呼び出し

# 系列長（トークン数）
SEQ_LEN = 4_096
# 入力のQ・K・Vの型
DTYPE = torch.bfloat16
# Q・K・Vのshape（バッチ・ヘッド・トークン・ヘッド次元）
q_shape = (1, config.NUM_Q_HEADS, SEQ_LEN, config.HEAD_DIM)
kv_shape = (1, config.NUM_KV_HEADS, SEQ_LEN, config.HEAD_DIM)
# 乱数生成カーネルをncuの計測対象に含めないため、入力はCPUで作ってGPUへ移す
Q = torch.randn(q_shape, dtype=DTYPE).cuda()
K = torch.randn(kv_shape, dtype=DTYPE).cuda()
V = torch.randn(kv_shape, dtype=DTYPE).cuda()
# 測るのはカーネルの実行だけなので、attentionの戻り値は使わない
attention(Q, K, V)
# カーネルの起動は完了を待たずに戻るので、カーネルが終わるまで待つ
torch.cuda.synchronize()
