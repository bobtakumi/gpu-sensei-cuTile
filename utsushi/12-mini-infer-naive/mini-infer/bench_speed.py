"""prefill（秒）とdecode（tokens/sec）を測り、生成文を出す。"""

import time

import torch

# 本書のmini-inferのモジュール
from gpusensei.mini_infer import config
from gpusensei.mini_infer.engine import Engine
from gpusensei.mini_infer.prompt import load_prompt


def measure(engine, prompt_ids):
    # 11.4-1 prefillの時間（秒）とdecodeの速さ（tokens/sec）を測る
    # 引数prompt_idsは [1, トークン数]。
    # 戻り値はトークン列 [1, NUM_NEW_TOKENS]・prefillの秒・decodeのtokens/sec
    prefill_started_at = time.perf_counter()
    first_token = engine.prefill(prompt_ids)
    torch.cuda.synchronize()
    prefill_ended_at = time.perf_counter()

    # 1トークン目はprefillが選んだので、
    # 残りのNUM_NEW_TOKENS - 1トークンをdecodeで生成する
    num_decode_steps = config.NUM_NEW_TOKENS - 1
    new_ids = engine.decode(first_token, num_decode_steps)
    torch.cuda.synchronize()
    decode_ended_at = time.perf_counter()

    prefill_s = prefill_ended_at - prefill_started_at
    decode_s = decode_ended_at - prefill_ended_at
    decode_tokens_per_s = num_decode_steps / decode_s
    return new_ids, prefill_s, decode_tokens_per_s


def main():
    # 11.2-1 エンジンとpromptを用意し、NUM_REPEATS回測る
    engine = Engine(config.ATTN_NAME)
    prompt_ids = load_prompt(engine, config.NUM_PROMPT_TOKENS)
    # promptのトークン列のshapeは [1（バッチ）, トークン数]
    _, num_prompt_tokens = prompt_ids.shape
    print(
        f"Attention: {config.ATTN_NAME} / "
        f"prompt: {num_prompt_tokens} トークン"
    )

    # ウォームアップ。カーネルの初回の起動にかかる準備の時間を、計測に入れない
    measure(engine, prompt_ids)

    for run in range(1, config.NUM_REPEATS + 1):
        new_ids, prefill_s, decode_tokens_per_s = measure(engine, prompt_ids)
        print(
            f"Run {run}: prefill {prefill_s:.4f} 秒, "
            f"decode {decode_tokens_per_s:.2f} tokens/sec"
        )

    # 最後の回に生成した文を表示する
    print(engine.ids_to_text(new_ids))


if __name__ == "__main__":
    main()
