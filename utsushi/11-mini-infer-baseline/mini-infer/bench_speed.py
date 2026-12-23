# このファイルは写経用で、元のコードは mini-infer/bench_speed.py です。
# 「# ── 写経 11.4-1 prefillの時間（秒）とdecodeの速さ（tokens/sec）を測る ──」から「# ── 写経 11.4-1 ここまで ──」までが、本文の「# 11.4-1 prefillの時間（秒）とdecodeの速さ（tokens/sec）を測る」を持つ枠にあたります。
# 「pass  # 書いたらこの行を消す」の行を、枠の番号の行の次の行から枠の終わりまでの行で置き換えます。
# 印のあいだに最初から在る行(デコレータ・def の行・docstring・引数の閉じ括弧)と、印の外の行は書きません。
"""prefill（秒）とdecode（tokens/sec）を測り、生成文を出す。"""

import time

import torch

# 本書のmini-inferのモジュール
from gpusensei.mini_infer import config
from gpusensei.mini_infer.engine import Engine
from gpusensei.mini_infer.prompt import load_prompt


def measure(engine, prompt_ids):
    # ── 写経 11.4-1 prefillの時間（秒）とdecodeの速さ（tokens/sec）を測る ──
    pass  # 書いたらこの行を消す
    # ── 写経 11.4-1 ここまで ──


def main():
    # ── 写経 11.2-1 エンジンとpromptを用意し、NUM_REPEATS回測る ──
    pass  # 書いたらこの行を消す
    # ── 写経 11.2-1 ここまで ──


if __name__ == "__main__":
    main()
