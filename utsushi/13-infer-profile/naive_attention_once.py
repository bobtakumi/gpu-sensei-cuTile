# このファイルは写経用で、元のコードは chapters/part4/13-infer-profile/code/naive_attention_once.py です。
# 「# ── 写経 13.2-1 ナイーブなAttentionの1回分の呼び出し ──」から「# ── 写経 13.2-1 ここまで ──」までが、本文の「# 13.2-1 ナイーブなAttentionの1回分の呼び出し」を持つ枠にあたります。
# 「pass  # 書いたらこの行を消す」の行を、枠の番号の行の次の行から枠の終わりまでの行で置き換えます。
# 印のあいだに最初から在る行(デコレータ・def の行・docstring・引数の閉じ括弧)と、印の外の行は書きません。
"""4回のカーネル起動ごとの所要時間とDRAMへのリクエスト量を
ncuで測るために、第12章のナイーブなAttentionを1回呼ぶ。
"""

import torch

# 第12章で作ったナイーブなAttention
from gpusensei.ch12.cutile_naive_attn import attention
# LLM-jp-4.2 8Bのヘッド数とヘッド次元を定義したmini-inferの設定
from gpusensei.mini_infer import config

# ── 写経 13.2-1 ナイーブなAttentionの1回分の呼び出し ──
pass  # 書いたらこの行を消す
# ── 写経 13.2-1 ここまで ──
