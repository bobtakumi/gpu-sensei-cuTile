# 第11章 mini-infer

本章では、Attentionだけを自作の実装へ差し替えて測るための推論コードmini-inferを実装し、動かします。本章では以下のトピックを解説します。

- mini-inferと推論の速さの測り方
- mini-inferの構成と差し替えの位置
- 差し込むAttentionの要件
- 既製のSDPAで測るprefillとdecodeの速さ
- カーネルの時間の内訳

---

## 11.1 mini-inferと推論の速さの測り方

第10章では、Attentionの計算をNumPyで書き、既製のSDPAと結果を突き合わせました。cuTile Pythonで書くAttentionを実際のLLMの推論で動かして比べるには、Attentionだけを差し替えられる推論のコードと、比べる基準の速さが必要です。**mini-infer** は、Hugging Face TransformersでLLM-jp-4.2 8Bを動かし、各層のAttentionの計算だけを自作のカーネルへ差し替えられるようにした、本書での学習用の小さな推論コードです。

推論の速さは、プロンプトをまとめて処理するprefillの時間（秒）と、1トークンずつ生成するdecodeの速さ（tokens/sec）に分けて測ります。既製のSDPAで測った値を基準にして、自作のAttentionへ差し替えたときの結果と比べます。速さとあわせて生成文も確認します。mini-inferは、次のトークンを選ぶときに語彙ごとのロジットが最も大きいトークンを1つ選ぶ**貪欲法（greedy decoding）** で生成します。Attentionの実装を替えると、足し算の順序や途中の値を丸める位置の違いから計算の結果がわずかにずれます。2つの候補のロジットの大小が入れ替わると、そこから先の文が分かれることがあります。

基準の速さを測ったうえで、推論の1ステップの中でどのカーネルの実行時間が長いかを調べるために、カーネルごとの時間を **`torch.profiler`** で記録します。`torch.profiler` はPyTorchに付属するプロファイラで、実行中にCPUやGPUで動いた処理と所要時間を記録します。`bench_speed.py` が `time.perf_counter` で測る経過時間にはCPUの処理の時間も含まれます。一方、`torch.profiler` で記録した各カーネルのGPU時間（`CUDA total`）の合計は、GPUで実行されたカーネルの時間の和で、CPUの時間は含みません。

記録したカーネルの時間の和を分母にして、これから差し替えるAttention・線形層・それ以外の3つの区分が占める割合を求めます。Attentionの割合が分かると、Attentionを速くしたときにGPUのカーネルの時間が縮む上限を見積もれます。

## 11.2 mini-inferの構成と差し替えの位置

mini-inferの推論のうち、本書が自作するのは、次のAttentionの計算だけです。

$$ \mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d}}\right) V \tag{9.1} $$

トークナイズ、重みファイルの読み込み、位置埋め込み（RoPE）、KVキャッシュの管理については、既製のTransformersに任せます。トークンを1つずつ生成するループは、`engine.py` にある推論エンジンのクラス `Engine` のメソッドに書いてあります。

推論を動かす `mini-infer/` は、リポジトリ（`~/gpu-sensei-cuTile`）の中にあります。11.4節までは次の4本のPythonファイルを使います。

- `config.py` : どのAttentionを使うか・promptの長さ・計測時の回数などの設定
- `engine.py` : 文とトークン列の変換とprefill・decodeの生成を行う推論エンジンのクラス `Engine` を定義
- `prompt.py` : `mini-infer/prompts/` のプロンプトを読み、トークン列にする関数 `load_prompt` を定義
- `bench_speed.py` : 推論の速さを測るスクリプト

mini-inferが1回の生成で行う処理の全体を図11.1に示します。

![図11.1 mini-inferが1回の生成で行う処理の全体](images/11-mini-infer-baseline/mini-infer-baseline-generate-flow.png)

図11.1の矢印は次のとおりです。

- 実線の矢印は渡すもの、破線の矢印は返るものです
- 箱と区間の見出しに添えた番号は、コードブロックの頭のコメント（`# 11.4-2 …`）と同じ番号です（11.4-2なら11.4節の2つ目の番号つきのコードブロック）

図11.1の中の名前は次のとおりです。

- `LlamaForCausalLM` : このモデルの設定ファイルconfig.jsonで指定されている、Transformersのモデルのクラス
- `DynamicCache` : TransformersのKVキャッシュのクラス
- loopの `decode_step` : 直前の1トークンから次のトークンを1つ選ぶ `Engine` のメソッド

モデルを1回呼ぶたびに、Transformersの中では図11.2に示す層ごとの処理が行われます。図11.2のAttention層は `LlamaAttention` です。

```mermaid
%%{init: {"sequence": {"mirrorActors": false, "actorMargin": 10, "width": 100, "boxMargin": 8, "noteMargin": 6, "messageMargin": 18}}}%%
sequenceDiagram
    box transparent 既製のTransformers
        participant M as モデル全体
        participant A as Attention層
        participant C as KVキャッシュ
    end
    box rgb(255,226,226) 本書が差し替える関数
        participant S as 既製のSDPA
    end

    Note over M: トークンのIDを<br>埋め込みでベクトルに
    loop 32層
        Note over M: 正規化
        M->>+A: 正規化したベクトル<br>（prefillはN個・<br>decodeは1個）
        Note over A: 重みを掛けてQ・K・Vを作り<br>QとKに位置の情報を<br>加える(RoPE)
        A->>+C: この層の新しい<br>K・Vを足す
        C-->>-A: N個（decodeの<br>tステップ目はN+t個）<br>のトークンのK・V
        A->>+S: Qと、そのK・V
        S-->>-A: Attentionの出力
        Note over A: 出力の重みを<br>掛ける(o_proj)
        A-->>-M: Attentionを<br>通したベクトル
        Note over M: 残差を足す<br>→ 正規化 → FFN<br>→ 残差を足す
    end
    Note over M: 最後の正規化と<br>語彙への射影で<br>語彙ごとのロジット
```

図11.2 モデル1回の呼び出しで行われるTransformers内部の処理の流れ

`bench_speed.py` のimport文は次のとおりです。`gpusensei.mini_infer` は、リポジトリの `mini-infer` ディレクトリを指します。

```python:mini-infer/bench_speed.py
import time

import torch

# 本書のmini-inferのモジュール
from gpusensei.mini_infer import config
from gpusensei.mini_infer.engine import Engine
from gpusensei.mini_infer.prompt import load_prompt
```

次のコードブロックは、`bench_speed.py` を実行したときに最初に動く関数 `main` です。`main` が呼ぶ `measure` は `bench_speed.py` の関数で、次の3つを返します。

- `new_ids`: 生成したトークン列（プロンプトは含まない）
- `prefill_s`: prefillにかかった秒数
- `decode_tokens_per_s`: decodeで1秒あたりに生成したトークン数（tokens/sec）

```python:mini-infer/bench_speed.py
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
```

使う実装とプロンプトの長さは、`main` が読む `mini-infer/config.py` の値で選びます。`config.py` は、章ごとに書き換える値（`ATTN_NAME`・`NUM_PROMPT_TOKENS` と、11.5節で解説する `PROFILED_ATTN_KERNELS`）と、どの章でも書き換えない値の2つの区画に分かれています。どの章でも書き換えない値には、第10章で示したLLM-jp-4.2 8Bの諸元（Qのヘッド数・K/Vのヘッド数・ヘッド次元）も定義しています。

```python:mini-infer/config.py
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

# ……（11.5-1の PROFILED_ATTN_KERNELS）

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
```

`engine.py` のimport文は次のとおりです。

```python:mini-infer/engine.py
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
```

`Engine` の `__init__` は、`main` が `Engine(config.ATTN_NAME)` でインスタンスを作るときに呼ばれ、モデルを読み込みます。

```python:mini-infer/engine.py
class Engine:
    """トークナイザ・モデル・KVキャッシュを持ち、
    prefillとdecodeでトークンを生成する推論エンジン。
    """

    def __init__(self, attn_name):
        # 11.2-3 名前で選んだAttentionで動くモデルをGPUに読み込む

        # 自作のAttentionなら、そのモジュールをTransformersに登録する
        if attn_name != "sdpa":
            load_attention(attn_name)
        # モデルの重みをGPUに読み込む。
        # dtypeは重みと層の間を流れるテンソルの型。
        # attn_implementationは全層で使うAttentionの名前
        self.model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_NAME,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation=attn_name
        )
        self.tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
        # KVキャッシュはprefillで作る
        self.kv_cache = None
```

上のコードに出てくる名前は次のとおりです。

- `self.model`: `AutoModelForCausalLM.from_pretrained` が返すモデル（このモデルでは `LlamaForCausalLM`）で、`input_ids` を渡して呼ぶと出力のオブジェクトが返り、語彙ごとのロジットはその `.logits` に入ります
- `attn_implementation`: `from_pretrained` の引数で、渡した名前によって、図11.2の「既製のSDPA」にあたる関数が決まります
- `load_attention`: 自作のAttentionのときに呼ぶ、`engine.py` の末尾の関数です

`prompt.py` の `load_prompt` は、`NUM_PROMPT_TOKENS` に従って `mini-infer/prompts/` の `short.txt` か `long.txt` の文を選び、`Engine` の `text_to_ids` でトークン列にします。生成したトークン列を文に戻すのは `Engine` の `ids_to_text` です。

:::details mini-infer/prompt.py
```python:mini-infer/prompt.py
"""promptの文をトークン列にする。"""

from pathlib import Path

# promptの文のファイルを置くディレクトリ（このファイルの隣のprompts）
PROMPTS_DIR = Path(__file__).parent / "prompts"

def load_prompt(engine, num_tokens):
    """promptのトークン列 [1, トークン数] を返す。
    num_tokensがNoneならshort.txtの文の全部を、
    整数ならlong.txtの文の先頭からnum_tokens個のトークンを使う。
    """
    if num_tokens is None:
        short_path = PROMPTS_DIR / "short.txt"
        # ファイルの末尾の改行を除く（残すと改行が1トークン増える）
        text = short_path.read_text().strip()
        return engine.text_to_ids(text)
    long_path = PROMPTS_DIR / "long.txt"
    text = long_path.read_text()
    return engine.text_to_ids(text)[:, :num_tokens]
```
:::

`text_to_ids` と `ids_to_text` は、`Engine` の次の2つのメソッドです。

```python:mini-infer/engine.py
class Engine:
    # ……（11.2-3の __init__）

    def text_to_ids(self, text):
        # 文をトークン列 [1, トークン数] にしてGPUへ置く
        encoded = self.tokenizer(text, return_tensors="pt")
        return encoded.input_ids.cuda()

    def ids_to_text(self, token_ids):
        # バッチの0番目のトークン列を文に戻す。
        # 文の始まりや終わりを示す特別なトークンは除く
        return self.tokenizer.decode(token_ids[0], skip_special_tokens=True)
```

## 11.3 差し込むAttentionの要件

11.2節の図11.2で、本書が差し替えるのはAttention層から呼ばれる関数でした。差し込む関数は、Transformersが渡す引数をそのまま受け取ります。差し込むAttentionが受け取るQ・K・Vのshapeは、LLM-jp-4.2 8Bの諸元、およびTransformersライブラリのAPI仕様で決まります。32層のどの層から呼ばれても、受け取るshapeは同じです。諸元のうち、差し込むAttentionに関わるのは次の値です。

| 項目 | 値 |
|---|---|
| 層の数 | 32 |
| Qのヘッド数 | 32 |
| K/Vのヘッド数 | 8 |
| ヘッド次元 | 128 |
| 重みの型 | bfloat16 |

Q・K・Vの4つの軸は次の並びで、Transformersは各層のKVキャッシュのKとVもこの並びのテンソルで保持します[1]。

- バッチ: 同時に処理する入力の数（本書では1）
- ヘッド: Qは `num_q_heads`、K・Vは `num_kv_heads`
- 系列: Qは `seq_len_q`（prefillではプロンプトのトークン数 $N$、decodeでは1）、K・Vは `seq_len_kv`（KVキャッシュに入っているトークンの数で、prefillでは $N$、decodeの $t$ ステップ目では $N + t$）
- ヘッド次元: `head_dim`（Q・K・Vで同じ）

差し込むAttentionが満たす要件は次のとおりです。

- 差し込む関数は、モデルを1回通すたび（prefillの1回およびdecodeの1トークン）に32層それぞれから1回ずつ呼ばれる
- KとVは `num_kv_heads` 本のヘッドのまま渡され、差し込む関数がGQAに従ってK/Vのヘッド1本をQのヘッド4本に割り当てる
- Q・K・Vはbfloat16で渡され、差し込む関数は出力もbfloat16で返す
- 差し込む関数の入出力は以下のとおり
	- 入力 : Qを [1, num_q_heads, seq_len_q, head_dim]、KとVを [1, num_kv_heads, seq_len_kv, head_dim] で受け取る
	- 出力 : ヘッドと系列の軸を入れ替えた [1, seq_len_q, num_q_heads, head_dim] で返す
- 因果マスクは差し込む関数がかける（クエリが1個のdecodeでは必要ない）
- KVキャッシュはTransformersが管理し、差し込む関数は過去のトークンの分を含んだKとVを受け取って計算する

なお、出力でヘッドと系列の軸を入れ替えるのは、TransformersのAttention層（`LlamaAttention`）が出力をトークンごとの1本のベクトルにまとめて、出力の重み `o_proj` に掛けるためです。

Transformersの `transformers/models/llama/modeling_llama.py` にある `LlamaAttention.forward` で、戻り値を返す直前の2行は次のとおりです。

```python
attn_output = attn_output.reshape(*input_shape, -1).contiguous()
attn_output = self.o_proj(attn_output)
```

`input_shape` は [バッチ, 系列] で、`-1` が残りの2軸（ヘッドとヘッド次元）を1本にまとめます。

## 11.4 既製のSDPAによる基準の計測

既製のSDPAを使って、差し替え前と比べる基準の速さを測ります。`bench_speed.py` の `measure` は `Engine` の `prefill` と `decode` を呼び、それぞれの時刻を取って速さを計算します。

```python:mini-infer/bench_speed.py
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
```

`measure` が時刻を取る位置を、CPUとGPUの時間軸で図11.3に示します。図11.3の $G$ は生成するトークンの数（`NUM_NEW_TOKENS`）です。

![図11.3 11.4-1のmeasureが時刻を取る位置](images/11-mini-infer-baseline/mini-infer-baseline-timing.png)

`perf_counter` で取る時刻の差は経過時間なので、decodeの時間には、GPUのカーネルの時間のほかに、`decode` のループのようにCPUで動く処理の時間も入ります。

`prefill` は、`measure` が最初に呼ぶ `Engine` のメソッドで、プロンプト全体を処理して1トークン目を生成します。

```python:mini-infer/engine.py
class Engine:
    # ……（11.2-3の __init__ と、文とトークンを変換するメソッド）

    # 推論モードで実行する（勾配を計算するための情報を残さない）
    @torch.inference_mode()
    def prefill(self, prompt_ids):
        # 11.4-2 prompt全体（prompt_ids）を1回で通し、最初のトークンを選ぶ
        # 引数prompt_idsは [1, トークン数]、戻り値は [1, 1]

        # 空のKVキャッシュを作る
        self.kv_cache = DynamicCache()

        # 最後の位置のロジットだけ計算し、self.kv_cacheを更新する
        output = self.model(
            input_ids=prompt_ids, cache=self.kv_cache,
            logits_to_keep=1
        )
        return self.select_token(output.logits)
```

`prefill` に付けた `@torch.inference_mode()` はPyTorchのデコレータで、このデコレータを付けた関数の中では勾配を計算するための情報を残さず、その分のメモリと時間を省けます[2]。`self.model` の `cache` 引数には空の `self.kv_cache`（`DynamicCache`）を渡します。各層は受け取った `self.kv_cache` にプロンプトの $N$ 個のトークンのKとVを書き込んでAttentionを計算するため、戻り値からKVキャッシュを受け取り直す必要はありません。

`prefill` が最後に呼ぶ `select_token` は、次のメソッドです。

```python:mini-infer/engine.py
class Engine:
    # ……（11.2-3の __init__ と、文とトークンを変換するメソッド）

    def select_token(self, logits):
        # 最大ロジットのトークンを選ぶ（貪欲法）
        # 引数logitsは [1, 1, 語彙数]、戻り値は [1, 1]
        return logits.argmax(dim=-1)
```

`prefill` で `logits_to_keep=1` をTransformersのモデルに渡すと、最後の位置のロジットだけが計算されます。`decode_step` でも入力が1トークンなので同じshapeになり、`select_token` が引数 `logits` として受け取るテンソルのshapeは `[1, 1, 語彙数]` になります。

`decode` は、`measure` が2番目に呼ぶ `Engine` のメソッドで、2トークン目以降を順に生成してトークン列にまとめます。

```python:mini-infer/engine.py
class Engine:
    # ……（11.4-2までのメソッド）

    def decode(self, first_token, num_steps):
        # 11.4-3 prefillが選んだトークンに続けてdecode_stepをnum_steps回繰り返す
        # 引数first_tokenは [1, 1]、戻り値は [1, 1 + num_steps]
        generated_tokens = [first_token]
        prev_token = first_token
        for _ in range(num_steps):
            generated_token = self.decode_step(prev_token)
            generated_tokens.append(generated_token)
            prev_token = generated_token
        # トークン [1, 1] をトークンの軸（dim=1）でつなぎ、
        # [1, 1 + num_steps] にする
        return torch.cat(generated_tokens, dim=1)
```

`decode_step` は、`decode` が1ステップごとに呼ぶ `Engine` のメソッドで、直前のトークンから次の1トークンを生成します。

```python:mini-infer/engine.py
class Engine:
    # ……（11.4-3までのメソッド）

    @torch.inference_mode()
    def decode_step(self, prev_token):
        # 11.4-4 直前のトークンとKVキャッシュから次のトークンを選ぶ
        # 引数prev_tokenは [1, 1]、戻り値は [1, 1]

        # KVキャッシュの末尾に、prev_tokenのKとVを追加して計算する
        output = self.model(input_ids=prev_token, cache=self.kv_cache)
        return self.select_token(output.logits)
```

`decode_step` でも `cache` 引数に同じ `self.kv_cache` を渡すため、各層がKVキャッシュの末尾に `prev_token` のKとVを追加し、キャッシュが1トークン分伸びます。過去のトークンのKとVはキャッシュに残っているので、`decode_step` はモデルに直前のトークン1つだけを渡します。入力が1トークンなので `logits_to_keep` も付けません。

6トークンの既定のプロンプト（`mini-infer/prompts/short.txt` の文）について、`prefill` でモデルに渡るテンソルのshapeとKVキャッシュへの読み書きを図11.4に、`decode_step` の3ステップ目の様子を図11.5に示します。図のトークン番号は列の中の位置で、プロンプトの先頭を0とします。プロンプトが0〜5、生成した1つ目のトークンが6で、3ステップ目に入力する `prev_token` は番号8のトークンです。

![図11.4 prefillでモデルに渡るテンソルのshapeとKVキャッシュ（11.4-2）](images/11-mini-infer-baseline/mini-infer-baseline-prefill-shapes.png)

![図11.5 decode_stepの3ステップ目でモデルに渡るテンソルのshapeとKVキャッシュ（11.4-4）](images/11-mini-infer-baseline/mini-infer-baseline-decode-shapes.png)

図11.4と図11.5を比べると、モデルへの入力は `[1, 6]` から `[1, 1]` の1トークンになりますが、KVキャッシュのKとVは、prefillで6行になり、decodeの1ステップごとに1行ずつ伸びて、3ステップ目で8行から9行になります。

次の折りたたみにある `engine.py` の全文で、末尾の関数 `load_attention` に付いた番号 `12.2-1` は、第12章の番号です。

:::details mini-infer/engine.py
```python:mini-infer/engine.py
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
        # 11.2-3 名前で選んだAttentionで動くモデルをGPUに読み込む

        # 自作のAttentionなら、そのモジュールをTransformersに登録する
        if attn_name != "sdpa":
            load_attention(attn_name)
        # モデルの重みをGPUに読み込む。
        # dtypeは重みと層の間を流れるテンソルの型。
        # attn_implementationは全層で使うAttentionの名前
        self.model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_NAME,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation=attn_name
        )
        self.tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
        # KVキャッシュはprefillで作る
        self.kv_cache = None

    def text_to_ids(self, text):
        # 文をトークン列 [1, トークン数] にしてGPUへ置く
        encoded = self.tokenizer(text, return_tensors="pt")
        return encoded.input_ids.cuda()

    def ids_to_text(self, token_ids):
        # バッチの0番目のトークン列を文に戻す。
        # 文の始まりや終わりを示す特別なトークンは除く
        return self.tokenizer.decode(token_ids[0], skip_special_tokens=True)

    def select_token(self, logits):
        # 最大ロジットのトークンを選ぶ（貪欲法）
        # 引数logitsは [1, 1, 語彙数]、戻り値は [1, 1]
        return logits.argmax(dim=-1)

    # 推論モードで実行する（勾配を計算するための情報を残さない）
    @torch.inference_mode()
    def prefill(self, prompt_ids):
        # 11.4-2 prompt全体（prompt_ids）を1回で通し、最初のトークンを選ぶ
        # 引数prompt_idsは [1, トークン数]、戻り値は [1, 1]

        # 空のKVキャッシュを作る
        self.kv_cache = DynamicCache()

        # 最後の位置のロジットだけ計算し、self.kv_cacheを更新する
        output = self.model(
            input_ids=prompt_ids, cache=self.kv_cache,
            logits_to_keep=1
        )
        return self.select_token(output.logits)

    def decode(self, first_token, num_steps):
        # 11.4-3 prefillが選んだトークンに続けてdecode_stepをnum_steps回繰り返す
        # 引数first_tokenは [1, 1]、戻り値は [1, 1 + num_steps]
        generated_tokens = [first_token]
        prev_token = first_token
        for _ in range(num_steps):
            generated_token = self.decode_step(prev_token)
            generated_tokens.append(generated_token)
            prev_token = generated_token
        # トークン [1, 1] をトークンの軸（dim=1）でつなぎ、
        # [1, 1 + num_steps] にする
        return torch.cat(generated_tokens, dim=1)

    @torch.inference_mode()
    def decode_step(self, prev_token):
        # 11.4-4 直前のトークンとKVキャッシュから次のトークンを選ぶ
        # 引数prev_tokenは [1, 1]、戻り値は [1, 1]

        # KVキャッシュの末尾に、prev_tokenのKとVを追加して計算する
        output = self.model(input_ids=prev_token, cache=self.kv_cache)
        return self.select_token(output.logits)

# config.pyのATTN_NAMEに書く名前と、その実装を置いた本書のモジュールの対応表
ATTN_MODULES = {
    "cutile_naive_attn": "gpusensei.ch12.cutile_naive_attn"
}

def load_attention(attn_name):
    # 12.2-1 モジュールを読み込み、forwardをTransformersに登録する
    attn_module = importlib.import_module(ATTN_MODULES[attn_name])
    AttentionInterface.register(attn_name, attn_module.forward)
```
:::

:::details mini-infer/bench_speed.py
```python:mini-infer/bench_speed.py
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
```
:::

次の条件でコマンドを実行します。

- `mini-infer/config.py` は初期値のまま（`ATTN_NAME = "sdpa"`・`NUM_PROMPT_TOKENS = None`）にします
- 仮想環境 `.gpu-ai` を使います
- リポジトリのルート（`~/gpu-sensei-cuTile`）で実行します

メモリが16 GBのGPU（RTX 5060 Tiなど）で動かす場合は、付録BのB.1節のとおり `mini-infer/engine.py` を書き換え、重みを4bitに量子化して読み込みます。

```bash
cd ~/gpu-sensei-cuTile
python mini-infer/bench_speed.py
```

プロンプトは既定の文「駅を出ると、目の前に」（6トークン、`mini-infer/prompts/short.txt`）で、チャットテンプレートは通しません。`bench_speed.py` を実行すると、次の処理が行われます。

1. 重みのファイル（LLM-jp-4.2 8B、bfloat16で約17 GB）を読み込む
2. プロンプトの文の続きを生成させる

本書の計測環境であるDGX Spark（GB10）で実行すると、出力は次のようになります。モデル読み込みの進み具合の表示は省きました。

```
Attention: sdpa / prompt: 6 トークン
Run 1: prefill 0.0766 秒, decode 12.94 tokens/sec
Run 2: prefill 0.0822 秒, decode 12.92 tokens/sec
Run 3: prefill 0.0763 秒, decode 12.92 tokens/sec
広がるのは、

- 静かな湖と、
- 緑の木々が揺れる森、
…
```

出力の読み方は次のとおりです。

- `Run 1` から `Run 3` の3回の中央値を結果として使う
- `Run 3` の行の下の `広がるのは、` で始まる文は、最後の回に出力された生成文（プロンプトは含まない）
- 生成文は、プロンプトの続きとして自然な文になっているかを読んで確かめる
- `NUM_NEW_TOKENS = 128` で指定した128トークンをEOSが出ても止めずに生成するため、文の途中で終わる
- 画像では途中から先を「…」で省いた

decodeの約13 tokens/secは、第10章で重みの転送量から見積もった上限の約18 tokens/secの約7割にあたります。

表示の形、生成文、所要時間は、マシンによって変わりえます。

生成は貪欲法（`select_token` の `argmax`）で乱数を使いません。乱数を使わなくても、計算の結果がわずかにずれて2つの候補のロジットの大小が入れ替わると、そこから先の文は分かれます（11.1節）。

## 11.5 カーネルの記録と内訳

11.4節で測った速さだけでは、1ステップの中でAttentionがどれだけの時間を占めるかは分かりません。`mini-infer/profile_step.py` は、prefillかdecodeの1ステップでGPUで実行されたカーネルを `torch.profiler` で記録し、Attention・線形層・それ以外の3つの区分に分けて時間の合計と割合を求めるスクリプトです。

記録の中からAttentionのカーネルを見分けるのに、`config.py` の `PROFILED_ATTN_KERNELS` を使います。11.2-2と合わせて `config.py` の全行です。

```python:mini-infer/config.py
# 11.5-1 Attentionのカーネルの名前

# Attentionの時間として合計するカーネルを、名前に含まれる文字列で指定する
PROFILED_ATTN_KERNELS = ("flash_fwd",)
```

計測対象のAttentionのカーネルを漏れなく合計するため、複数の種類のカーネルに分けて起動する実装（第12章のナイーブな実装では3種類）では、全部の名前をタプルに並べます。初期値の `"flash_fwd"` は、第1章で触れたFlashAttentionのうち、PyTorchに組み込まれたカーネルの名前に含まれる文字列です。DGX Spark（GB10）と本書で使うPyTorchのバージョンでは、既製のSDPAがこのカーネルを起動します。

`profile_step.py` のimport文は次のとおりです。

```python:mini-infer/profile_step.py
import sys
from collections import Counter

import torch
# PyTorchのプロファイラ（ここではGPUで走ったカーネルと時間を記録する）
from torch.profiler import ProfilerActivity, profile, schedule

# 本書のmini-inferのモジュール
from gpusensei.mini_infer import config
from gpusensei.mini_infer.engine import Engine
from gpusensei.mini_infer.prompt import load_prompt
```

ファイル先頭の定数 `NUM_TABLE_ROWS` の定義は次のとおりです。

```python:mini-infer/profile_step.py
# 表に出すカーネルの数（時間の長い順）。
# 時間の短いAttentionのカーネルも表に入るよう、30行まで出す
NUM_TABLE_ROWS = 30
```

`main` のうち、記録する部分は次のとおりです。

```python:mini-infer/profile_step.py
def main():
    # ……（Engineとpromptを用意する）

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
```

`profiler.step()` は呼ぶたびに計測を次の回へ進めるメソッドで、prefillの1回かdecodeの1トークンごとに呼び出しています。

`active` の回が終わると、`on_trace_ready` に渡した関数 `keep_record` が呼ばれ、表を表示するとともに記録したカーネルを `recorded_events` に残します。

記録したカーネルのうち線形層に属するものは、ファイル先頭の次の `LINEAR_KERNELS` に並べた文字列で見分けます。

```python:mini-infer/profile_step.py
# 線形層の時間を合計するカーネルを、名前に含まれる文字列で指定する。
# gemvはBLASの行列ベクトル積の呼び名
# gemmはBLASの行列積の呼び名
# cutlassはNVIDIAの行列積のライブラリCUTLASSの名前
# nvjetは本書の環境の線形層のカーネルの名前に出る文字列
LINEAR_KERNELS = ("gemv", "gemm", "nvjet", "cutlass")
```

線形層のカーネルは、prefillでは行列積、decodeでは入力が1トークンなので行列ベクトル積になり、名前に含まれる文字列が違います。第7章の表でも、decodeの行列ベクトル積の名前は `gemvx` でした。`LINEAR_KERNELS` の文字列は、本書の環境で線形層のカーネルの名前に含まれていることを確認しました。

カーネルの名前から区分を判定するのが、次の関数 `kernel_category` です。

```python:mini-infer/profile_step.py
def kernel_category(kernel_name):
    """カーネルの名前から区分（"Attention"・"線形層"・"それ以外"）を返す。"""
    # 名前に線形層の文字列も含む場合があるため、Attentionを先に判定する
    if any(part in kernel_name for part in config.PROFILED_ATTN_KERNELS):
        return "Attention"
    if any(part in kernel_name for part in LINEAR_KERNELS):
        return "線形層"
    return "それ以外"
```

既製のSDPAのカーネル（`flash_fwd`）の名前にはテンプレートの引数の型 `cutlass::bfloat16_t` が入るため、prefillでもdecodeでも `cutlass` の文字列を含みます。そのため、Attentionを先に判定して線形層に入らないようにしています。

区分ごとにカーネルの時間を合計する処理（11.5-3）は、次の折りたたみの全文にあります。

:::details mini-infer/profile_step.py
```python:mini-infer/profile_step.py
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
```
:::

`config.py` は11.4節と同じ初期値のまま、リポジトリのルート（`~/gpu-sensei-cuTile`）で次のコマンドを実行します。

```bash
python mini-infer/profile_step.py decode
```

モデル読み込みの表示を省くと、出力の前半には同じ名前のカーネルを1行にまとめた `torch.profiler` の表が表示されます。以下に示す出力例の表は、時間の長い上位4行を取り出して `区分` の列を足し、元の出力の3列を並べたものです。

- `Name`: カーネルの名前
- `CUDA total`: この1ステップの中でそのカーネルにかかったGPU時間の合計
- `# of Calls`: カーネルが呼ばれた回数

カーネルの長い名前は途中で切られるため、表の `Name` では着目する部分だけを残して前後を「…」で中略しています。出力例は次のようになります。

| 区分        | Name（着目する部分）                         | CUDA total (ms) | # of Calls |
| --------- | ------------------------------------ | --------------: | ---------: |
| 線形層（FFNの3本とlm_head） | `…internal::gemvx…`                  |          57.744 |         97 |
| 線形層（Q・K・V・出力の射影） | `…internal::gemvx…`                  |          16.116 |        128 |
| それ以外      | `…elementwise_kernel<128, 4, …`      |           0.220 |        128 |
| Attention | `…pytorch_flash::flash_fwd_kernel<…` |           0.167 |         32 |

表のあとに続く出力の最後の4行は、カーネルの時間の和と、それを3つの区分に分けた内訳です。

```
decodeの1ステップ: sdpa / prompt 6 トークン / カーネルの合計 75.411 ms
  Attention: 0.167 ms (0.2%)
  線形層: 73.861 ms (97.9%)
  それ以外: 1.383 ms (1.8%)
```

プロンプトが6トークンのときの記録では、Attentionの区分に入るのは名前に `flash_fwd` を含む1種類のカーネル（`pytorch_flash::flash_fwd_kernel`）だけで、層の数と同じ32回呼ばれています。

線形層にあたるのは、名前に `gemv` を含む上の2行です。2行は途中で切られた名前の後ろの部分が違う別のカーネルで、97回の行は32層 × 3本（FFNの全結合層）に語彙への射影（`lm_head`）の1回を足した数、128回の行は32層 × 4本（Attention層のQ・K・V・出力の射影）と同じ回数です。表の区分の括弧は、この回数の対応から付けたものです。decodeの1ステップではこの線形層の2行がカーネルの時間の大半を占め、Attentionが占めるのは1%に届きません。この長さのプロンプトでは、Attentionを速くしてもdecodeの1ステップの時間はほとんど変わりません。

## 参考文献

- [1] Hugging Face. "[cache_utils.py (Transformers v5.27.1)](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/cache_utils.py)".
- [2] PyTorch. "[inference_mode](https://docs.pytorch.org/docs/2.14/generated/torch.autograd.grad_mode.inference_mode.html)". *PyTorch Documentation*.
