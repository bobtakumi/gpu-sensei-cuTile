"""第6章以降のカーネルの所要時間を、初回と定常それぞれで測る。"""

import torch

# 時間を測る前にカーネルを実行しておく回数（初回の1回を含む）
NUM_WARMUP_RUNS = 3
# 時間を測る回数
NUM_REPEATS = 10


def measure_ms(target_fn, *args, **kwargs):
    """target_fn(*args, **kwargs) の初回と定常の所要時間をミリ秒で返す。

    target_fn: 計測対象の関数（*args, **kwargs をそのまま渡す）
    戻り値: 初回の時間と、ウォームアップ後のNUM_REPEATS回それぞれの時間のリスト
    """
    # 7.2-1 計測の関数

    # 計測区間の始まりと終わりに置くイベント
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    # 初回の実行を2つのマーカーで挟んで測る
    start_event.record()
    target_fn(*args, **kwargs)
    end_event.record()
    # end_eventが記録されるまで待ち、2つのマーカーのあいだの時間を読む
    torch.cuda.synchronize()
    first_ms = start_event.elapsed_time(end_event)

    # 残りのウォームアップを実行して定常状態にする
    for _ in range(NUM_WARMUP_RUNS - 1):
        target_fn(*args, **kwargs)
    # ウォームアップの実行が終わってから本番の計測に入る
    torch.cuda.synchronize()

    # 定常状態の実行を、NUM_REPEATS回それぞれ測る
    durations_ms = []
    for _ in range(NUM_REPEATS):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        target_fn(*args, **kwargs)
        end_event.record()

        # end_eventが記録されるまで待ち、2つのマーカーのあいだの時間を読む
        torch.cuda.synchronize()
        durations_ms.append(start_event.elapsed_time(end_event))
    return first_ms, durations_ms
