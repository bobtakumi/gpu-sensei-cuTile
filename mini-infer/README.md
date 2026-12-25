# mini-infer

本書 Part 3 の土台になる小さな推論コードです。Hugging Face Transformers で `llm-jp/llm-jp-4.2-8b-thinking` を bfloat16 で読み込み、各層の Attention の計算だけを、章ごとに書く cuTile Python のモジュールへ差し替えて推論します。トークナイズ・重みの読み込み・Q/K/V の射影・RoPE・KV キャッシュは Transformers に任せ、prefill と decode のループはこのコードが自分で回します。バッチ 1・パディングなしが前提です。

このコードは実運用向けではなく、章のモジュール(cuTile Python のカーネル)を写経して動かし、測るための土台です。読者は章のモジュールに加えて、このコードの働きのある部分(Attention のモジュールとモデルの読み込み・prefill の 1 回・decode の 1 ステップ・計測・走ったカーネルの記録と内訳)も写経します。import・設定の値・画面に出す行のような決まり文句は写経せず、写経ファイルに最初から在ります。写経の単位は、コードの中の `# 11.4-1` のような番号(章・節の番号と連番)で、本文の枠と写経ファイルの印に同じ番号が付いています。

## ファイル

| ファイル | 役割 |
|---|---|
| `config.py` | 設定。章ごとに書き換える値(`ATTN_NAME`・`NUM_PROMPT_TOKENS`・`PROFILED_ATTN_KERNELS`)と、どの章でも書き換えない値(`MODEL_NAME`・`NUM_Q_HEADS`・`NUM_KV_HEADS`・`HEAD_DIM`・`NUM_NEW_TOKENS`・`NUM_REPEATS`)の 2 つに分けて置く(第 11 章 11.2 節・11.5 節) |
| `prompt.py` | 実験の入力。どの文を何トークン渡すか(`load_prompt`) |
| `engine.py` | 推論エンジン(クラス `Engine`)。トークナイザ・モデル・KV キャッシュの 3 つの部品を持ち、文をトークンにし、prefill と decode(`decode_step` の繰り返し)でトークンを 1 つずつ選び、文に戻す。自作の Attention を名前で読み込んで Transformers に登録する関数 `load_attention`(第 12 章 12.2 節)もここに在る |
| `bench_speed.py` | 測る側。prefill の秒と decode の tokens/sec(`measure`・`main`) |
| `profile_step.py` | 測る側。1 ステップで走ったカーネルの記録と内訳(`main`) |
| `prompts/short.txt`・`prompts/long.txt` | 既定の短い prompt と、長い prompt を先頭から切り出す日本語の長文(4,096 トークンより長い) |

## 章のモジュールの形

各章の `code/` のモジュールは、cuTile Python の公式サンプルと同じ並び(カーネル → 起動する関数 → 参照と比べる `__main__`)に、Transformers の Attention 層から呼ばれる `forward` を足した形です。使うモジュールの名前と、profile_step.py が Attention の時間を拾うカーネルの名前は `config.py`(`ATTN_NAME`・`PROFILED_ATTN_KERNELS`)が持ちます。`ATTN_NAME` が `"sdpa"`(比較の基準の既製の SDPA)以外なら、`Engine` が `engine.py` の `load_attention` を呼び、対応表 `ATTN_MODULES` からその名前のモジュールを読み込んで、`ATTN_NAME` の名前で Transformers に登録します(`AttentionInterface.register`)。

```python
def attention(Q, K, V):                    # Q [1, num_q_heads, seq_len_q, head_dim]・K/V [1, num_kv_heads, seq_len_kv, head_dim] を受け取り [1, num_q_heads, seq_len_q, head_dim] を返す(先頭の 1 はバッチの軸)
    ...

def forward(module, query, key, value, attention_mask, **kwargs):   # Transformers の Attention 層が呼ぶ形
    return attention(query, key, value).transpose(1, 2), None
```

第 15 章のモジュールもこの形に揃えてあり、使うときは `mini-infer/engine.py` の対応表 `ATTN_MODULES` にその章の Attention の名前とモジュールの 1 行を足します。

`.gpu-ai/bin/python <モジュールのパス>` と打つと、モデルと同じ形の乱数で既製の SDPA と誤差を比べる単体の確かめが走ります(モデルは読み込みません。ヘッドの数などは `mini-infer/config.py` から読みます)。

## 使い方

`mini-infer/config.py` の `ATTN_NAME`・`PROFILED_ATTN_KERNELS` に、モジュールのファイルの名前(`"cutile_naive_attn"` など。`engine.py` の対応表 `ATTN_MODULES` が `gpusensei.ch12.cutile_naive_attn` などの章のモジュールへ結びます)を、カーネルの名前とあわせて書き(比較の基準の既製の SDPA なら初期値の `"sdpa"`・`("flash_fwd",)`)、リポジトリのルートで打ちます。コマンドライン引数は `profile_step.py` の `prefill` / `decode` だけです。`mini-infer` の中のモジュールは `gpusensei.mini_infer.<モジュール名>`(たとえば `from gpusensei.mini_infer import config`)で import し、章のモジュールは `gpusensei.chNN` の名前で import します。第 12 章のモジュールが import する章のモジュールは、第 8 章の softmax だけです。`gpusensei/` は `mini-infer` と各章の `code/` を指すシンボリックリンク(`gpusensei/mini_infer` など)を並べたディレクトリで、リポジトリのルートは `bash container/run.sh` が import の探索先に加えます。

```bash
.gpu-ai/bin/python mini-infer/bench_speed.py
.gpu-ai/bin/python mini-infer/profile_step.py decode
```

仮想環境は第 3 章の `.gpu-ai` に `cuda-tile` を足したものです(第 6 章 6.1 節)。重みは bfloat16 で約 17 GB あり、初回に HuggingFace からダウンロードされます。メモリが 16 GB の GPU で動かす差分は付録「RTX 50系で動かすときの差分」にあります。

`PROFILED_ATTN_KERNELS` の名前は環境と GPU で変わりえます(既製の SDPA が選ぶカーネルは GPU で変わる)。`profile_step.py` の表に Attention の行が出ているのに内訳の Attention が 0 なら、`config.py` の `PROFILED_ATTN_KERNELS` をその名前に直します。
