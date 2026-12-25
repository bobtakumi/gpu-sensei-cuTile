"""mini-inferの設定。各スクリプトが config.<名前> で読む。"""

# --------------------------------------------------
# 章ごとに書き換える値
# --------------------------------------------------

# 11.2-2 使うAttentionとpromptの長さ

# 使うAttentionの名前（"sdpa" はPyTorchの既製のSDPA）
ATTN_NAME = "sdpa"

# promptのトークン数。Noneならshort.txtの文の全部を、
# 整数ならlong.txtの文の先頭からその個数のトークンを使う
NUM_PROMPT_TOKENS = None

# 11.5-1 Attentionのカーネルの名前

# Attentionの時間として合計するカーネルを、名前に含まれる文字列で指定する
PROFILED_ATTN_KERNELS = ("flash_fwd",)

# --------------------------------------------------
# どの章でも書き換えない値
# --------------------------------------------------

# 読み込むモデル（LLM-jp-4.2 8B）の名前
MODEL_NAME = "llm-jp/llm-jp-4.2-8b-thinking"

# 読み込むモデルの諸元（第10章）
# Qのヘッド数
NUM_Q_HEADS = 32
# K/Vのヘッド数
NUM_KV_HEADS = 8
# ヘッド次元
HEAD_DIM = 128

# 生成するトークン数（文の終わりを示すトークンEOSが出ても止めない）
NUM_NEW_TOKENS = 128

# 計測を繰り返す回数。本書は、表示された3回の中央値を結果として読む
NUM_REPEATS = 3
