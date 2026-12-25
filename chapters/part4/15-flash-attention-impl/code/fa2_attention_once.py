"""FlashAttention-2を1回呼び、ncuに時間とDRAMへのリクエスト量を測らせる。"""

import torch

# 本書の第15章で作ったFlashAttention-2のAttention
from gpusensei.ch15.cutile_fa2_attn import attention
# LLM-jp-4.2 8Bのヘッド数とヘッド次元を定義したmini-inferの設定
from gpusensei.mini_infer import config

# 15.3-1 入力を作り、ncuに測らせるAttentionを1回呼ぶ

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
