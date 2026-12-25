# このファイルは写経用で、元のコードは chapters/part4/15-flash-attention-impl/code/fa2_attention_once.py です。
# 「# ── 写経 15.3-1 入力を作り、ncuに測らせるAttentionを1回呼ぶ ──」から「# ── 写経 15.3-1 ここまで ──」までが、本文の「# 15.3-1 入力を作り、ncuに測らせるAttentionを1回呼ぶ」を持つ枠にあたります。
# 「pass  # 書いたらこの行を消す」の行を、枠の番号の行の次の行から枠の終わりまでの行で置き換えます。
# 印のあいだに最初から在る行(デコレータ・def の行・docstring・引数の閉じ括弧)と、印の外の行は書きません。
"""FlashAttention-2を1回呼び、ncuに時間とDRAMへのリクエスト量を測らせる。"""

import torch

# 本書の第15章で作ったFlashAttention-2のAttention
from gpusensei.ch15.cutile_fa2_attn import attention
# LLM-jp-4.2 8Bのヘッド数とヘッド次元を定義したmini-inferの設定
from gpusensei.mini_infer import config

# ── 写経 15.3-1 入力を作り、ncuに測らせるAttentionを1回呼ぶ ──
# ── 写経 15.3-1 ここまで ──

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
