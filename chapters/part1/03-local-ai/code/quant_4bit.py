"""重みを4bitに量子化して読み込むための設定。"""

import torch
from transformers import BitsAndBytesConfig


def make_4bit_config():
    """重みを4bitに量子化して読み込む設定を返す。"""
    # 設定の各引数の意味は付録BのB.1節
    return BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
    )
