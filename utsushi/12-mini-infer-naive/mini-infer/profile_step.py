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

    # 11.5-2 prefillかdecodeの1ステップだけをtorch.profilerで記録する

    # コマンドの引数で記録するステップ（"prefill"か"decode"）を選ぶ
    phase = sys.argv[1]

    # activeのステップで記録したカーネルを受け取るリスト
    recorded_events = []

    def keep_record(profiler):
        # 記録したカーネルを、GPU時間の合計の長い順に表で表示する
        kernel_table = profiler.key_averages().table(
            sort_by="cuda_time_total", row_limit=NUM_TABLE_ROWS
        )
        print(kernel_table)
        recorded_events.extend(profiler.events())

    if phase == "prefill":
        # scheduleのwaitは何もしない回数（0）
        # warmupは結果を捨てる回数
        # activeは結果を残す回数
        with profile(
            activities=[ProfilerActivity.CUDA],
            schedule=schedule(wait=0, warmup=4, active=1),
            on_trace_ready=keep_record
        ) as profiler:
            # ウォームアップの4回と記録する1回の計5回を実行する
            for _ in range(5):
                engine.prefill(prompt_ids)
                # 次の回へ進む前に、起動したカーネルが終わるのを待つ
                torch.cuda.synchronize()
                profiler.step()
    else:
        # decodeが読むKVキャッシュと最初のトークンをprefillで作る
        prev_token = engine.prefill(prompt_ids)
        with profile(
            activities=[ProfilerActivity.CUDA],
            schedule=schedule(wait=0, warmup=4, active=1),
            on_trace_ready=keep_record
        ) as profiler:
            # ウォームアップの4回と記録する1回の計5回を実行する
            for _ in range(5):
                prev_token = engine.decode_step(prev_token)
                torch.cuda.synchronize()
                profiler.step()

    # 11.5-3 記録したカーネルを名前で3つに分け、時間を合計する

    # 「それ以外」は正規化・RoPE・要素ごとの演算など
    # Counterは、まだ無い区分を0から足し始める辞書
    time_micro_sec_by_category = Counter()
    for event in recorded_events:
        # event.device_timeはGPUでの実行時間（マイクロ秒）
        category = kernel_category(event.name)
        time_micro_sec_by_category[category] += event.device_time
    total_micro_sec = sum(time_micro_sec_by_category.values())

    # 合計はGPUのカーネルの時間の和（経過時間ではない）。
    # 1e3で割るのはマイクロ秒をミリ秒にするため
    print(
        f"{phase}の1ステップ: {config.ATTN_NAME} / "
        f"prompt {num_prompt_tokens} トークン / "
        f"カーネルの合計 {total_micro_sec / 1e3:.3f} ms"
    )
    # 区分の並びはAttention・線形層・それ以外（記録に無い区分は0）
    for category in ("Attention", "線形層", "それ以外"):
        category_micro_sec = time_micro_sec_by_category[category]
        print(
            f"  {category}: {category_micro_sec / 1e3:.3f} ms "
            f"({100 * category_micro_sec / total_micro_sec:.1f}%)"
        )


if __name__ == "__main__":
    main()
