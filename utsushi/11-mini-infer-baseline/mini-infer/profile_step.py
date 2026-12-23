# このファイルは写経用で、元のコードは mini-infer/profile_step.py です。
# 「# ── 写経 11.5-2 prefillかdecodeの1ステップだけをtorch.profilerで記録する ──」から「# ── 写経 11.5-2 ここまで ──」までが、本文の「# 11.5-2 prefillかdecodeの1ステップだけをtorch.profilerで記録する」を持つ枠にあたります。
# 「pass  # 書いたらこの行を消す」の行を、枠の番号の行の次の行から枠の終わりまでの行で置き換えます。
# 印のあいだに最初から在る行(デコレータ・def の行・docstring・引数の閉じ括弧)と、印の外の行は書きません。
"""prefillかdecodeの1ステップでGPUが実行したカーネルを記録し、
Attention・線形層・それ以外に分けた時間の内訳を表示する。
"""

import sys
from collections import Counter

import torch
# PyTorchのプロファイラ（ここではGPUで走ったカーネルと時間を記録する）
from torch.profiler import ProfilerActivity, profile, schedule

# 本書のmini-inferのモジュール
from gpusensei.mini_infer import config
from gpusensei.mini_infer.engine import Engine
from gpusensei.mini_infer.prompt import load_prompt

# 線形層の時間を合計するカーネルを、名前に含まれる文字列で指定する。
# gemvはBLASの行列ベクトル積の呼び名
# gemmはBLASの行列積の呼び名
# cutlassはNVIDIAの行列積のライブラリCUTLASSの名前
# nvjetは本書の環境の線形層のカーネルの名前に出る文字列
LINEAR_KERNELS = ("gemv", "gemm", "nvjet", "cutlass")

# 表に出すカーネルの数（時間の長い順）。
# 時間の短いAttentionのカーネルも表に入るよう、30行まで出す
NUM_TABLE_ROWS = 30


def kernel_category(kernel_name):
    """カーネルの名前から区分（"Attention"・"線形層"・"それ以外"）を返す。"""
    # 名前に線形層の文字列も含む場合があるため、Attentionを先に判定する
    if any(part in kernel_name for part in config.PROFILED_ATTN_KERNELS):
        return "Attention"
    if any(part in kernel_name for part in LINEAR_KERNELS):
        return "線形層"
    return "それ以外"


def main():
    engine = Engine(config.ATTN_NAME)
    prompt_ids = load_prompt(engine, config.NUM_PROMPT_TOKENS)
    # promptのトークン列のshapeは [1（バッチ）, トークン数]
    _, num_prompt_tokens = prompt_ids.shape

    # ── 写経 11.5-2 prefillかdecodeの1ステップだけをtorch.profilerで記録する ──
    pass  # 書いたらこの行を消す

    def keep_record(profiler):
        pass  # 書いたらこの行を消す
    # ── 写経 11.5-2 ここまで ──

    # ── 写経 11.5-3 記録したカーネルを名前で3つに分け、時間を合計する ──
    pass  # 書いたらこの行を消す
    # ── 写経 11.5-3 ここまで ──
