# 第3章 手元のGPUでAIワークロードを動かす

本章では、AIワークロードを手元のGPUで動かし、GPUのポテンシャルを手軽に体験します。本章では以下のトピックを解説します。

- コンテナと仮想環境の準備
- Compute Capabilityの読み方
- 行列積で見るCPUとGPUの速度差
- BF16とTensor Core
- 手元のGPUで動かす日本語LLM
- LLMの生成の速さ

---

## 3.1 環境構築

GPUプログラミングの環境構築では、ドライバとライブラリのバージョンが整合する必要があります。CUDAのバージョンごとに、必要なドライバのバージョンの下限が決まっているためです。コンテナは、決まったソフトウェア一式を手元のマシンの環境から切り離して動かす仕組みです。本書のコンテナはCUDA・Python・各ライブラリのバージョンを、計測したときと同じものに固定し、そのような苦労を極力回避できるようにしています。ただし、GPUドライバだけは手元のマシンのものを使いますので、以下の手順を確認するようにしてください。

### 3.1.1 前提条件の確認

前提は以下の3つです。

- NVIDIAのGPU（DGX Spark、またはGeForce RTX 30シリーズ以後）が載ったLinuxマシン
- GPUドライバ（CUDA 13系のパッケージには580以上が必要）
- DockerとNVIDIA Container Toolkit

ドライバのバージョンは、`nvidia-smi`（ドライバに付属する、GPUの状態を表示するコマンド）を実行して確かめます。出力のDriver Versionの欄が580を下回るときは、先に[Ubuntuの公式の手順](https://ubuntu.com/server/docs/how-to/graphics/install-nvidia-drivers/)でドライバを更新してください。NVIDIA Container Toolkitは、コンテナの中からGPUを使えるようにするNVIDIAのソフトウェアです。DockerとNVIDIA Container Toolkitが未導入の場合は、付録Aの手順で導入してください。

なおWindows環境では、WSL2を用いることでUbuntu 24.04を動作させることが可能です。WSL2の導入の手順は付録Aに載せています。GPUドライバはWindowsに入れたものが使われるので、WSL2の中にLinux用のドライバは入れず、ドライバの更新もWindowsで行います。パフォーマンスの観点では、WindowsのWSL2よりもUbuntuをインストールして実行するのが好ましいです。なお、学習目的ではWSL2でも問題ありません。WSL2で動かすときに本文と異なる点は、付録Bにまとめています。

ドライバとDocker・NVIDIA Container Toolkitの準備ができたら、次のコマンドで、コンテナの中から `nvidia-smi` の表が表示されることを確かめます。

```bash
docker run --rm --gpus all ubuntu:24.04 nvidia-smi
```

以降の手順と出力例はDGX Sparkのものです。GeForce RTX 50系を搭載したマシンでもコマンドは同じです。なお、異なる点は該当箇所で補足します（付録Bにもまとめています）。

### 3.1.2 コンテナと仮想環境の準備

前提がそろったら、バージョンを固定したコンテナを用意します。手元のマシンで次の5行を打ち、ホームディレクトリに掲載コードをcloneしてイメージを作り、コンテナを起動します。

```bash
cd ~
git clone https://github.com/bobtakumi/gpu-sensei-cuTile.git
cd gpu-sensei-cuTile
docker build -t gpu-sensei container
bash container/run.sh
```

`bash container/run.sh` を打つと、コンテナが起動し、その中のリポジトリのルート `~/gpu-sensei-cuTile` でシェルが開きます。以降のコマンドはすべてコンテナの中で打ち、終了するコマンドは `exit` です。新しいターミナルを開いたときは、手元のマシンのリポジトリのルートで `bash container/run.sh` を打ってコンテナを起動します。コンテナからは手元のマシンのリポジトリと、ホームディレクトリにある `.cache` を使うので、コンテナの中で作った仮想環境やダウンロードしたモデルは、コンテナを終了しても残ります。

掲載コードを自分で書き写して（写経して）確かめたい読者のために、リポジトリの `utsushi/` に、章ごとのフォルダ（例: `utsushi/06-cutile-first-step/`）に分けて写経用のファイルを置いています。対象は第6・7・8・10〜15章で、掲載コードのうち本文が番号つきのコードブロックで示す部分を空けてあります。使い方はリポジトリの `README.md` に書いてあります。

このリポジトリには、コーディングエージェントを本書のチューターとして動かす指示書を同梱しています。手元のマシンのリポジトリのルートで、ふだん使っているコーディングエージェントを起動し、「第6章を読んでいます」のように話しかけてください。本文や掲載コードの質問、写経したコードの確認に使えます。

このリポジトリの掲載コードはMITライセンスで、自由に使えます。

リポジトリの `container/Dockerfile` は、NVIDIA公式の [`nvidia/cuda`](https://hub.docker.com/r/nvidia/cuda) イメージのうち、CUDA 13.5.1・Ubuntu 24.04の開発用（`devel`）を土台にし、次の点を変えています。

| 変更点 | 内容 | 理由 |
|---|---|---|
| nsysを追加 | nsys 2026.5.2 | 実行を記録して調べるプロファイラのうち、ncu 2026.4.1は公式のイメージに入っているが、nsysは入っていないため |
| 前方互換のドライバを削除 | 公式のイメージに入っている、CUDA 13.5用のドライバ | 残すと、手元のマシンのドライバの代わりにこちらが使われるため |
| 起動できるドライバの条件を変更 | CUDA 13.5に対応したドライバ → CUDA 13.0に対応したドライバ（580以上） | 本書が求める580以上のドライバで起動できるようにするため |
| uvとPythonを追加 | uv 0.14.0・Python 3.14.11 | パッケージ管理ツールのuvを使い、仮想環境を本文の手順で作るため |
| ライブラリのバージョンを固定 | uvの環境変数 `UV_CONSTRAINT` に `container/versions.txt` の一覧（PyTorch 2.16.0・cuTile Python 1.9.0など）を指定し、コンテナの中の `uv pip install` でバージョンを指定しなくても一覧のバージョンが入るようにする | 本書で計測したときと同じバージョンにするため |
| ホームディレクトリを追加 | `/home/reader` | `run.sh` が手元のマシンの利用者でコンテナを起動しても、ファイルを書けるようにするため |
| 環境変数を設定 | `USE_HUB_KERNELS=NO`・`TRITON_DEFAULT_FP_FUSION=1` | `USE_HUB_KERNELS=NO` は、Transformersがモデルの一部の計算をHugging Face Hubで配られているカーネルに差し替えるのを止め、本書の生成文と計測結果が本文と変わるのを防ぐため。`TRITON_DEFAULT_FP_FUSION=1` は、既定と同じ値で計算を変えずに、PyTorchが実行のたびに出す警告を止めるため |

本章で利用する仮想環境は `.gpu-ai`（PyTorchとTransformers）です。この仮想環境は、本書を通して使います。コンテナに入っているパッケージ管理ツールuvを使い、次の2行で仮想環境 `.gpu-ai` を作り、PyTorchを入れます。

```bash
uv venv --python 3.14 .gpu-ai
uv pip install torch --index-url https://download.pytorch.org/whl/cu135
```

2行目の `--index-url` は、PyTorchの配布元のうち、CUDA 13.5向けにビルドされたPyTorchの一覧を指定しています。バージョンを指定していませんが、コンテナの `UV_CONSTRAINT` により `container/versions.txt` のバージョンが入ります。

コンテナの定義（`container/Dockerfile`）が、環境変数 `VIRTUAL_ENV` と `PATH` で仮想環境 `.gpu-ai` を作る場所を先に指しているため、仮想環境を作った直後から有効になり、有効にするコマンド（`uv venv` の出力に表示される `Activate with:` の案内）を実行せずに `uv pip` も `python` も使えます。

### 3.1.3 行列積によるGPUの動作確認

入れたPyTorchがGPUを認識しているかどうかを、掲載コード `check_gpu.py` で確かめます。`chapters/part1/03-local-ai/code` ディレクトリで以下を実行します。

```bash
cd chapters/part1/03-local-ai/code
python check_gpu.py
```

```python:chapters/part1/03-local-ai/code/check_gpu.py
def main():
    # PyTorchからGPUが使えるかを表示する
    # Falseなら、手元のマシンのドライバのバージョンを確かめる
    # それでも直らなければ、run.shとNVIDIA Container Toolkitの設定を疑う
    print(f"CUDA available : {torch.cuda.is_available()}")
    # GPUの名前とCompute Capabilityを取得して表示する
    cc_major, cc_minor = torch.cuda.get_device_capability()
    # ……（GPUの名前・Compute Capability・PyTorchのバージョンを表示）
    # 動作確認用の小さな行列（1,024 × 1,024の乱数）をGPUのメモリに作る
    matrix = torch.randn(1_024, 1_024, device="cuda")
    # GPUで行列積を計算する
    product = matrix @ matrix
    # GPUの計算は完了を待たずに次の行へ進む
    # 行列積が最後まで走ったのを待ってからOKと表示する
    torch.cuda.synchronize()
```

:::details chapters/part1/03-local-ai/code/check_gpu.py
```python:chapters/part1/03-local-ai/code/check_gpu.py
"""環境構築の動作確認。
PyTorchがGPUを認識しているか、GPUで行列積を計算できるかを確かめる。
"""

import torch

def main():
    # PyTorchからGPUが使えるかを表示する
    # Falseなら、手元のマシンのドライバのバージョンを確かめる
    # それでも直らなければ、run.shとNVIDIA Container Toolkitの設定を疑う
    print(f"CUDA available : {torch.cuda.is_available()}")
    # GPUの名前とCompute Capabilityを取得して表示する
    cc_major, cc_minor = torch.cuda.get_device_capability()
    print(f"device         : {torch.cuda.get_device_name()}")
    print(
        f"compute cap    : {cc_major}.{cc_minor} "
        f"(sm_{cc_major}{cc_minor})"
    )
    print(f"torch          : {torch.__version__}")

    # 動作確認用の小さな行列（1,024 × 1,024の乱数）をGPUのメモリに作る
    matrix = torch.randn(1_024, 1_024, device="cuda")
    # GPUで行列積を計算する
    product = matrix @ matrix
    # GPUの計算は完了を待たずに次の行へ進む
    # 行列積が最後まで走ったのを待ってからOKと表示する
    torch.cuda.synchronize()
    print(f"matmul on GPU  : OK (result {tuple(product.shape)})")

if __name__ == "__main__":
    main()
```
:::

`torch.cuda.synchronize()` は、GPUの計算が終わるまでCPUを待たせる関数です。

DGX Sparkでは次のように出力されます。

```
CUDA available : True
device         : NVIDIA GB10
compute cap    : 12.1 (sm_121)
torch          : 2.16.0+cu135
matmul on GPU  : OK (result (1024, 1024))
```

RTX 50系で動かす場合は表示が変わります。例えばRTX 5060 Tiでは以下のように表示されます。

```
CUDA available : True
device         : NVIDIA GeForce RTX 5060 Ti
compute cap    : 12.0 (sm_120)
torch          : 2.16.0+cu135
matmul on GPU  : OK (result (1024, 1024))
```

`matmul on GPU  : OK` が出れば、GPU上で行列積が正常に完了し、計算結果が得られています。`compute cap` の行は、Compute Capability（CC）です。メジャー番号12は、Blackwell世代のうちGeForce RTX 50系とDGX SparkのGB10が属する系統で、出力の `sm_121` のように表記され、系統全体はSM12xと書き表します。SM（Streaming Multiprocessor）はGPUの演算区画で、詳しくは第4章で解説します。cuTile Pythonの公式の[動作要件](https://docs.nvidia.com/cuda/cutile-python/quickstart.html)では、CCが8.xから12.xのGPUが対象です。

## 3.2 行列積でCPUとGPUの速度差を測る

動作確認で計算した行列積で、CPUとGPUの速さを比べます。行列積は、GPUが画面の描画のためにブラッシュアップしてきた計算で（第2章参照）、今日ではニューラルネットワークの中心的な処理となっています。

### 3.2.1 行列積の測定関数

CPUとGPUで同じ行列積の時間を測るための関数を用意します。実行するスクリプト `bench_matmul_cpu_gpu.py` のうち、行列積を計測する関数 `bench` の抜粋を示します。

```python:chapters/part1/03-local-ai/code/bench_matmul_cpu_gpu.py
def bench(size, dtype, device):
    # 乱数で埋めた正方行列を2つ作る
    A = torch.randn(size, size, dtype=dtype, device=device)
    B = torch.randn(size, size, dtype=dtype, device=device)

    # 既製の計測器Timerで、行列積を繰り返し実行して時間を測る
    # 計測器は既定でCPUを1スレッドに絞るので、全コアで測るようスレッド数を渡す
    timer = Timer(stmt="A @ B", globals={"A": A, "B": B},
                  num_threads=torch.get_num_threads())
    # 行列積を繰り返し、合計が1秒以上になるまで測る
    # 繰り返しの中央値を、秒からミリ秒に直して返す
    return timer.blocked_autorange(min_run_time=1.0).median * 1e3
```

- `Timer` はGPUの計算の完了を待ってから時刻を取ります
- `Timer` は、1回の計測で繰り返す回数を決めるために、計測の前に行列積を実行します。この実行は結果に入らず、最初の数回の遅れを計測から外すウォームアップになります

:::details chapters/part1/03-local-ai/code/bench_matmul_cpu_gpu.py
```python:chapters/part1/03-local-ai/code/bench_matmul_cpu_gpu.py
"""同じ行列積をCPU（FP32）・GPU（FP32）・GPU（BF16）で計測し、
実行時間と倍率を表2枚で出す。
"""

import torch
from torch.utils.benchmark import Timer

# 正方行列のサイズN（N行N列）
# 2の10乗・12乗・14乗でNを4倍ずつ（要素の数は16倍ずつ）大きくする
# 最大の16,384はCPUの計測に数十秒かかる
SIZES = (1_024, 4_096, 16_384)

def bench(size, dtype, device):
    """size x sizeの行列積を計測し、1回あたりの時間（中央値）をミリ秒で返す。
    size: 正方行列の行数と列数
    dtype: 行列の型（torch.float32かtorch.bfloat16）
    device: 行列を置く場所（"cpu"か"cuda"）"""
    # 乱数で埋めた正方行列を2つ作る
    A = torch.randn(size, size, dtype=dtype, device=device)
    B = torch.randn(size, size, dtype=dtype, device=device)

    # 既製の計測器Timerで、行列積を繰り返し実行して時間を測る
    # 計測器は既定でCPUを1スレッドに絞るので、全コアで測るようスレッド数を渡す
    timer = Timer(stmt="A @ B", globals={"A": A, "B": B},
                  num_threads=torch.get_num_threads())
    # 行列積を繰り返し、合計が1秒以上になるまで測る
    # 繰り返しの中央値を、秒からミリ秒に直して返す
    return timer.blocked_autorange(min_run_time=1.0).median * 1e3

def main():
    # 表の行を格納するリスト
    # 表の1行に、サイズと、CPU FP32・GPU FP32・GPU BF16の計測値を入れる
    # 各条件の計測値は、行列積1回の時間（ミリ秒）
    rows = []
    for size in SIZES:
        cpu_fp32_ms = bench(size, torch.float32, "cpu")
        gpu_fp32_ms = bench(size, torch.float32, "cuda")
        gpu_bf16_ms = bench(size, torch.bfloat16, "cuda")
        rows.append((size, cpu_fp32_ms, gpu_fp32_ms, gpu_bf16_ms))

    # 表1: 同じFP32どうしのCPUとGPU
    print(
        "| 行列サイズN | CPU FP32 (ms) | GPU FP32 (ms) "
        "| CPU / GPU |\n|---:|---:|---:|---:|"
    )
    for size, cpu_fp32_ms, gpu_fp32_ms, _ in rows:
        print(
            f"| {size} | {cpu_fp32_ms:.3f} | {gpu_fp32_ms:.3f} "
            f"| {cpu_fp32_ms / gpu_fp32_ms:.1f} 倍 |"
        )

    # 表2: GPUのFP32とBF16
    print(
        "\n| 行列サイズN | GPU FP32 (ms) | GPU BF16 (ms) "
        "| FP32 / BF16 |\n|---:|---:|---:|---:|"
    )
    for size, _, gpu_fp32_ms, gpu_bf16_ms in rows:
        print(
            f"| {size} | {gpu_fp32_ms:.3f} | {gpu_bf16_ms:.3f} "
            f"| {gpu_fp32_ms / gpu_bf16_ms:.1f} 倍 |"
        )

if __name__ == "__main__":
    main()
```
:::

### 3.2.2 測定スクリプトの実行

この関数を使って、CPUのFP32（32ビット浮動小数点数）・GPUのFP32・GPUのBF16について、$N \times N$行列のサイズ $N$ を1,024・4,096・16,384としたケースを順に計測するスクリプトを実行してみましょう。最大サイズのCPUの計測に時間がかかるため、DGX Sparkでは全体で40秒ほどかかります。動作確認と同じディレクトリで以下を実行します。

```bash
python bench_matmul_cpu_gpu.py
```

計測する型のうち、**BF16（bfloat16）** は16ビットの浮動小数点数型です。表せる値の範囲はFP32とほぼ同じで、精度と引き換えにデータ量はFP32の半分になります。また、PyTorchは、FP32の行列積では既定で使わない **Tensor Core**（行列の積和演算に特化した回路）を、BF16の行列積では使います。

### 3.2.3 実測結果と読み取り

図3.1はDGX Spark（GB10チップ）で計測した結果です。まず、CPUとGPUを同一のFP32で比較します。

![図3.1 行列積1回の時間](images/03-local-ai/local-ai-matmul-speed.png)

同じ計算を、GPUはCPUの約20分の1の時間で終えます。行列積はGPUが元々得意とする演算です。それでも、実際に自分の環境で数値として確認すると驚異的ですね。

次に、同じGPUで型をFP32からBF16に変えた結果（図3.1の下の段）を見ます。

型をBF16に変えると、行列積1回の時間が約4〜6分の1になります。速くなる主な理由は、PyTorchがBF16の行列積でTensor Coreを使うためです。行列サイズが4,096以上では、GPUのBF16はCPUのFP32の100倍を超える速さになります。

## 3.3 手元のGPUで動かす日本語LLM

行列演算を多数組み合わせたワークロードの典型例として、手元のGPUでLLMの推論を動かします。

### 3.3.1 ライブラリの追加

LLMを読み込んで動かすために、リポジトリのルート `~/gpu-sensei-cuTile` に戻り、必要なライブラリを追加します。TransformersはHugging Faceが開発するライブラリで、公開されている学習済みのモデルを読み込み、推論や学習に使えるようにします。Accelerateも同社のライブラリで、PyTorchのモデルをGPUなどのデバイスへ配置して動かします。ここでも、コンテナの `UV_CONSTRAINT` により `container/versions.txt` のバージョンが入ります。

```bash
cd ~/gpu-sensei-cuTile
uv pip install transformers accelerate
```

### 3.3.2 モデルの選定と実行の準備

本書では [`llm-jp/llm-jp-4.2-8b-thinking`](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking)（以下LLM-jp-4.2 8B）を使用します。LLM-jpシリーズは国立情報学研究所（NII）が開発した国産のLLMであり、規約への事前同意やHugging Faceのアクセストークン発行が不要で、ライセンスはApache-2.0です。

モデル名の8Bは、重みのパラメータが80億台（約86億個）であることを表します。BF16では1個が2バイトなので、合計で約17 GBになります。この重みは、初回の推論実行時にダウンロードされます。保存先は仮想環境の外、すなわちHugging Faceのキャッシュディレクトリです。そのため、モデルの重みは仮想環境を削除しても残るので注意してください。本書で使う128 GB構成のDGX Sparkでは、CPUとGPUが共有するメモリに重みが収まるため、BF16のまま動かします。多くのGPUでは、重みはGPUに搭載された専用のメモリである **VRAM** に載せます。

VRAMが8 GBや16 GBのカードなど、その容量が重みと計算用のメモリを足した合計に届かないGPUで動かすときは、重みを量子化して読み込みます。量子化は、重みの1個ずつをより低いビット数で近似し、容量を圧縮する処理です。あらかじめリポジトリのルートで次のコマンドを実行し、重みを4bitへ変換するパッケージ `bitsandbytes` を追加します。VRAMが16 GBと8 GBのGPUで本書のコマンドを動かすときに変える箇所は、付録Bにまとめています。

```bash
cd ~/gpu-sensei-cuTile
uv pip install bitsandbytes
```

4bitで読み込むと、重みが占めるメモリは大きく減ります。DGX Sparkでは、生成の速さもBF16の2倍以上になります。ただし、重みを近似するため、答えの質が下がることがあります。3.3.4項で `--4bit` を付けて実行し、日本語の文章と生成の速さの行が末尾に表示されれば、4bitで読み込んだモデルで生成できています。

### 3.3.3 LLM推論スクリプトの実装

準備したモデルを、掲載コード `run_llm_local.py` で動かします。このスクリプトは、GPU上でサンプルのプロンプトに基づき、その続きのトークンを生成します。モデルの読み込み・会話形式への整形・生成は、いずれもTransformersの関数に任せています。次の抜粋は、スクリプトの `main` 関数のうち、モデルの読み込みから生成までの部分です。

```python:chapters/part1/03-local-ai/code/run_llm_local.py
def main():
    # ……（引数の読み取りと、4bitで読み込むときの設定）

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
    output_ids = model.generate(
        **inputs, max_new_tokens=args.max_new_tokens, do_sample=False
    )
    torch.cuda.synchronize()
    generation_s = time.perf_counter() - generation_started_at
```

Transformersの使い方は次のとおりです。

- `AutoModelForCausalLM` : 前のトークンから次のトークンを予測して文章を作る種類のモデルを読み込むクラス
- `quantization_config` : 4bit量子化の設定を渡す引数（設定の中身は付録BのB.1節）
- `device_map={"": 0}` : 載せる先の指定（キーの空文字はモデル全体を指す）
- `apply_chat_template` の `add_generation_prompt=True` : 応答の書き出しを示すトークンを末尾に足す指定
- `max_new_tokens` : 生成するトークン数の上限（モデルが終わりを示すEOSトークンを出力すれば、生成はそこで止まる）

`--4bit` を付けないときは `quant_config` が `None` になり、重みはモデルに保存されている型（このモデルではBF16）のまま読み込まれます。

折りたたんだ全文では、4bit量子化の設定を作る関数を `gpusensei.ch03.quant_4bit` からimportしています。`gpusensei` は、本書で作るモジュールを既製のものと識別するために、リポジトリの中のパッケージ名としてつけています。`gpusensei.ch03` は第3章の `code` ディレクトリを指し、ほかの章も同じ形です。

:::details chapters/part1/03-local-ai/code/run_llm_local.py
```python:chapters/part1/03-local-ai/code/run_llm_local.py
"""手元のGPUでLLMに日本語で答えてもらう。"""

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 本書の4bit量子化の設定
from gpusensei.ch03.quant_4bit import make_4bit_config

MODEL_NAME = "llm-jp/llm-jp-4.2-8b-thinking"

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
```
:::

### 3.3.4 実行と出力

スクリプトを実行して、文章を生成させてみましょう。`chapters/part1/03-local-ai/code` に戻り、掲載コードと同じディレクトリにある質問文のファイル `prompt.txt` を渡して実行します。`prompt.txt` の中身は以下の1行です。

```
GPU が CPU より速いのはなぜですか。3 文で説明してください。
```

実行のコマンドは以下のとおりです。

```bash
cd chapters/part1/03-local-ai/code
python run_llm_local.py --prompt-file prompt.txt
```

重みを4bitに量子化して読み込むとき（3.3.2項）は、末尾に `--4bit` を付けます。

```bash
python run_llm_local.py --prompt-file prompt.txt --4bit
```

DGX Sparkで `--4bit` を付けずに実行すると、次のように出力されます。なお、出力される文章は環境等により変わり得ます。

```
Q: prompt.txt（入力 101 トークン）

GPUは多数のシンプルな演算ユニット（コア）を持ち、同時に大量のデータを並列処理できるため、特定の計算タスクではCPUより高速に動作します。CPUは少数の高性能な汎用コアで制御や分岐が多いタスクを得意とし、汎用性は高いものの並列度は限定的です。そのため、画像・映像処理や機械学習など大量の独立した演算が必要な場面ではGPUが優位になります。

[重みの読み込み：120.2 秒]
[生成速度：237 トークンを 18.8 秒で生成 = 毎秒 12.6 トークン]
```

出力の末尾の2行のうち「重みの読み込み」は `from_pretrained` が約17 GBの重みを読み込んでGPUに載せるのにかかった時間です。コマンドを打ってから答えが出るまでの待ち時間の大半はこれにあたります。なお、重みの読み込みはスクリプトの起動時に1回だけ行う処理です。2行目は生成だけの時間と速さで、トークン数には、回答の前に出す考える過程も含まれます。
