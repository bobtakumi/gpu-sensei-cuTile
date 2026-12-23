# このファイルは写経用で、元のコードは mini-infer/engine.py です。
# 「# ── 写経 11.2-3 名前で選んだAttentionで動くモデルをGPUに読み込む ──」から「# ── 写経 11.2-3 ここまで ──」までが、本文の「# 11.2-3 名前で選んだAttentionで動くモデルをGPUに読み込む」を持つ枠にあたります。
# 「pass  # 書いたらこの行を消す」の行を、枠の番号の行の次の行から枠の終わりまでの行で置き換えます。
# 印のあいだに最初から在る行(デコレータ・def の行・docstring・引数の閉じ括弧)と、印の外の行は書きません。
"""推論エンジンのクラスEngineと、自作のAttentionを登録する関数。"""

import importlib

import torch
from transformers import (
    AttentionInterface,
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache
)

# 本書のmini-inferのモジュール
from gpusensei.mini_infer import config


class Engine:
    """トークナイザ・モデル・KVキャッシュを持ち、
    prefillとdecodeでトークンを生成する推論エンジン。
    """

    def __init__(self, attn_name):
        # ── 写経 11.2-3 名前で選んだAttentionで動くモデルをGPUに読み込む ──
        pass  # 書いたらこの行を消す
        # ── 写経 11.2-3 ここまで ──

    def text_to_ids(self, text):
        # 文をトークン列 [1, トークン数] にしてGPUへ置く
        encoded = self.tokenizer(text, return_tensors="pt")
        return encoded.input_ids.cuda()

    def ids_to_text(self, token_ids):
        # バッチの0番目のトークン列を文に戻す。
        # 文の始まりや終わりを示す特別なトークンは除く
        return self.tokenizer.decode(token_ids[0], skip_special_tokens=True)

    def select_token(self, logits):
        # 最後の位置で最大ロジットのトークンを選ぶ（貪欲法）
        # 引数logitsは [1, 1, 語彙数]、戻り値は [1, 1]
        return logits[:, -1:].argmax(dim=-1)

    # 推論モードで実行する（勾配を計算するための情報を残さない）
    @torch.inference_mode()
    def prefill(self, prompt_ids):
        # ── 写経 11.4-2 prompt全体（prompt_ids）を1回で通し、最初のトークンを選ぶ ──
        pass  # 書いたらこの行を消す
        # ── 写経 11.4-2 ここまで ──

    def decode(self, first_token, num_steps):
        # ── 写経 11.4-3 prefillが選んだトークンに続けてdecode_stepをnum_steps回繰り返す ──
        pass  # 書いたらこの行を消す
        # ── 写経 11.4-3 ここまで ──

    @torch.inference_mode()
    def decode_step(self, prev_token):
        # ── 写経 11.4-4 直前のトークンとKVキャッシュから次のトークンを選ぶ ──
        pass  # 書いたらこの行を消す
        # ── 写経 11.4-4 ここまで ──


# config.pyのATTN_NAMEに書く名前と、その実装を置いた本書のモジュールの対応表
ATTN_MODULES = {
    "cutile_naive_attn": "gpusensei.ch12.cutile_naive_attn"
}


def load_attention(attn_name):
    # 12.2-1 モジュールを読み込み、forwardをTransformersに登録する
    attn_module = importlib.import_module(ATTN_MODULES[attn_name])
    AttentionInterface.register(attn_name, attn_module.forward)
