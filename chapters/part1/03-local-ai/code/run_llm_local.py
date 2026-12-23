"""手元のGPUでLLMに日本語で答えてもらう。"""

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 本書の4bit量子化の設定
from gpusensei.ch03.quant_4bit import make_4bit_config

MODEL_NAME = "llm-jp/llm-jp-4.1-8b-thinking"


def main():
    parser = argparse.ArgumentParser()
    # 重みを4bitに量子化して読み込む
    parser.add_argument("--4bit", dest="fourbit", action="store_true")
    # 質問文のテキストファイルのパス
    parser.add_argument("--prompt-file", required=True)
    # 生成するトークン数の上限。3.3.4項の例が収まる大きさ
    parser.add_argument("--max-new-tokens", type=int, default=1_024)
    args = parser.parse_args()

    prompt = Path(args.prompt_file).read_text()

    # --4bitを付けたときだけ設定を作り、付けなければNone
    quant_config = make_4bit_config() if args.fourbit else None

    # トークナイザ（文章とトークンの相互変換）を取得する
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # 重みの読み込みにかかった時間を、生成とは別に測る
    loading_started_at = time.perf_counter()
    # 重みを取得してGPUに載せる（初回はダウンロードする）
    # 載せる先は0番のGPUに固定する
    # "auto"だと載りきらない分がCPU側のメモリへ置かれる
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, quantization_config=quant_config,
        device_map={"": 0}
    )
    loading_s = time.perf_counter() - loading_started_at

    # 質問を、このモデルのチャットテンプレートに沿う会話の形式に整える
    # 整えた会話をトークンの列にしてGPUへ送る
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True, return_dict=True,
        return_tensors="pt"
    ).to(model.device)

    # 生成にかかった時間を測る
    # GPUの計算は完了を待たずに次の行へ進む
    # 生成の前後で完了を待ってから時刻を取る
    torch.cuda.synchronize()
    generation_started_at = time.perf_counter()
    # do_sample=Falseで、毎回もっとも確率の高いトークンを選ばせる
    # 乱数でトークンを選ばないので、打つたびに選び方が変わることは無い
    output_ids = model.generate(
        **inputs, max_new_tokens=args.max_new_tokens, do_sample=False
    )
    torch.cuda.synchronize()
    generation_s = time.perf_counter() - generation_started_at

    # 入力は(1, トークン数)の2次元で、最後の軸がトークン数
    num_input_tokens = inputs["input_ids"].shape[-1]
    # output_idsは(1, トークン数)の2次元なので[0]で1次元にする
    # 入力より後ろにある、生成されたトークンの列だけを残す
    generated_ids = output_ids[0][num_input_tokens:]

    # このモデルはharmony形式で、考える過程と回答の頭に<|message|>を出す
    # 回答は後に出るので、最後の<|message|>の位置を探す
    # <|message|>が無ければ、生成された全体を回答にする
    message_id = tokenizer.convert_tokens_to_ids("<|message|>")
    answer_start = 0
    for i, token_id in enumerate(generated_ids.tolist()):
        if token_id == message_id:
            answer_start = i + 1
    # 特殊トークンを除いて文字列に戻す
    answer = tokenizer.decode(
        generated_ids[answer_start:], skip_special_tokens=True
    ).strip()
    num_generated_tokens = len(generated_ids)
    # 1秒あたりに生成したトークン数
    tokens_per_s = num_generated_tokens / generation_s
    print(
        f"Q: {Path(args.prompt_file).name}"
        f"（入力 {num_input_tokens:,} トークン）\n\n"
        f"{answer}\n\n"
        f"[重みの読み込み：{loading_s:.1f} 秒]\n"
        f"[生成速度：{num_generated_tokens:,} トークンを "
        f"{generation_s:.1f} 秒で生成 = "
        f"毎秒 {tokens_per_s:.1f} トークン]"
    )


if __name__ == "__main__":
    main()
