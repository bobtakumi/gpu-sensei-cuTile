# 付録B RTX 50系で動かすときの差分

GeForce RTX 50系のGPUで本書のコードを動かすときに、本文から変える箇所を示します。本付録では以下のトピックを解説します。

- メモリが16 GBのGPUでのmini-infer
- メモリが8 GBのGPUで実行する場合の注意点
- パフォーマンスカウンタの権限設定

## B.1 メモリが16 GBのGPUでのmini-infer

LLM-jp-4.2 8Bの重みはbfloat16のままでは16 GBのVRAMに載りきらないので、16 GBのGPUでは、重みを4bitに量子化して本書のコマンドを実行します。第3章と第7章のコマンドには `--4bit` を付けます（手順は第3章）。

第3章の `run_llm_local.py` が `--4bit` で使う設定は、`quant_4bit.py` の次の関数で作ります。

```python:chapters/part1/03-local-ai/code/quant_4bit.py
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
```

- `bnb_4bit_quant_type="nf4"` : 4bitの16通りの値を、重みが多く集まる0の付近に密に置く量子化の方式
- `bnb_4bit_use_double_quant=True` : 量子化に使う32ビットの倍率も8ビットに量子化し、メモリをさらに減らす指定
- `bnb_4bit_compute_dtype=torch.bfloat16` : 計算のときに重みを戻す型

Part 3のmini-inferは、次の差分を適用して4bitで読み込みます。WindowsのWSL2では、bfloat16のまま実行してもメモリ不足のエラーにはなりません。しかし、実行に時間がかかるため、WSL2でもこの差分を適用します。

変えるのは `mini-infer/engine.py` の3か所です。

1. 先頭のimportに `BitsAndBytesConfig` を足す
2. `Engine` の `__init__` で量子化の設定を作る
3. この設定を `from_pretrained` の引数に追加する

```python
from transformers import (
    AttentionInterface,
    AutoModelForCausalLM,
    AutoTokenizer,
    # 足す行
    BitsAndBytesConfig,
    DynamicCache
)
```

```python
class Engine:
    # ……（省いた中身）
    def __init__(self, attn_name):
        # ……（省いた中身）
        # 足す行（quant_configの6行）
        # 重みを4bitに量子化して読み込む（変換はbitsandbytesが行う）
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        # モデルの重みをGPUに読み込む。
        # dtypeは層の間を流れるテンソルの型。
        # attn_implementationは全層で使うAttentionの名前
        self.model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_NAME,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation=attn_name,
            # 足す行
            quantization_config=quant_config
        )
```

4bitの読み込みに使う `bitsandbytes` を入れていない場合は、リポジトリのルートで `uv pip install bitsandbytes` を実行します。GPUの機種が本書のGB10と異なり、重みの精度も4bitであるため、速さも生成文も本文の値や出力例とは一致しません。

4bitで読み込んだ状態で本書のコマンドを実行し、RTX 5060 Tiで `nvidia-smi` を使って測ったGPUのメモリ使用量は、ナイーブな実装を除くと8,192トークンでも最大約9.5 GB、第12・13章のナイーブな実装では4,096トークンで約11 GBです。どちらも16 GBに収まります。

第7章でnsysの記録をとるときに `--4bit` を付けると、行列ベクトル積のカーネルの名前が `gemm_4bit_simt` になり、第7章の分け方では行列積に入ります。RTX 5060 Tiで記録すると、`gemm_4bit_simt` を行列ベクトル積の区分に入れても、4,096トークン以上では行列積（`cutlass`）の割合のほうが大きくなります。

## B.2 メモリが8 GBのGPUで実行する場合の注意点

メモリが8 GBのGPUでも、B.1節と同じく重みを4bitに量子化して読み込みます。第3章と第7章のコマンドには `--4bit` を付け、Part 3のmini-inferにはB.1節の差分を適用したうえで、メモリ不足を防ぐため、入力のプロンプトを1,024トークンまでに絞ります。4bitで読み込んだmini-inferをRTX 5060 Ti（16 GB）で動かしたときのGPUのメモリ使用量の最大を、入力のトークン数ごとに図B.1に示します。

![図B.1 入力のトークン数とGPUのメモリ使用量の最大](images/B-app-two-memory/app-two-memory-vram-by-tokens.png)

図B.1のとおり、重みを読み込んだmini-inferは入力が6トークンでも約7.3 GBを使い、4,096トークンでは `sdpa` と第15章の実装でも容量（10進で約8.6 GB）のすぐ下まで増え、ナイーブな実装はその容量を超えます。なお、図B.1の値は画面をつないでいないRTX 5060 Ti（16 GB）で `nvidia-smi` を使って測った最大値であり、8 GBのGPUそのものでは確かめていません。

第7章では、`--prompt-file` に渡すファイルを `prompts/prompt_1024.txt` だけにします。1,024トークンを超える入力を扱うほかの章では、`mini-infer/config.py` の `NUM_PROMPT_TOKENS` を `4096` にする箇所を `1024` に替えます。同じ設定を `1024` で既に実行していれば、その実行を省きます。各章で使う長さは次の表のとおりです。

| 章 | 本文で使う長さ | 8 GBのGPUで使う長さ |
|---|---|---|
| 第7章 | 1,024・4,096・8,192 | 1,024 |
| 第12章 | 6・1,024・4,096 | 6・1,024 |
| 第13章 | 1,024・4,096 | 1,024 |
| 第15章 | 4,096 | 1,024 |

第3章の推論のコマンドは入力が短いため、`--4bit` を付ければそのまま実行できます。モデルを読み込まないコマンド（各章のカーネルの確認・`ncu` で実行するスクリプト・ベンチマーク）も、測った範囲ではメモリ使用量が最大約4.6 GBであるため、そのまま実行できます。

1,024トークンを超える長さで見る比較（時間の内訳・実装ごとの差）は手元では再現できないため、その部分は本文の値を読みます。

## B.3 パフォーマンスカウンタの権限設定

パフォーマンスカウンタを一般ユーザーに使わせない設定のLinuxマシンでは、`ncu` が `ERR_NVGPUCTRPERM` で止まります。このエラーで止まったときは、コンテナを終了して手元のマシンで、一般ユーザーにパフォーマンスカウンタを使わせる設定をドライバの設定ファイルに1回書き、マシンを再起動します。WSL2で動かしている場合は、この節の最後の手順で設定します。

```bash
# 一般ユーザーにもパフォーマンスカウンタを使わせる設定を書く
echo "options nvidia NVreg_RestrictProfilingToAdminUsers=0" |
    sudo tee /etc/modprobe.d/nvidia-profiling.conf
# 起動時に読むファイル（initramfs）に設定を入れ直す
sudo update-initramfs -u -k all
# 再起動する
sudo reboot
```

再起動のあとは、第7・8・13・15章の `ncu` のコマンドを本文のまま実行できます。RTX 50系のGPUでは、`ncu` の出力にDRAMの指標（`DRAM Throughput`）も表示されます。第7章のDRAMとの実転送量はこの指標を使わずに求めているので、同じ手順で読めます。

WSL2のUbuntuで動かしている場合は、上の設定の代わりに、Windowsで次の手順をとります。

1. NVIDIAコントロールパネルを開き、「デスクトップ」メニューの「開発者設定を有効にする」にチェックを入れる
2. 「開発者」の「GPU パフォーマンス カウンターの管理」で、すべてのユーザーにアクセスを許可する項目を選んで適用する
3. 止まった `ncu` のコマンドを実行し直す
