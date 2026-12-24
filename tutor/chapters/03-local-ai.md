# 第 3 章 手元の GPU で AI ワークロードを動かす

- 本文: `book/03-local-ai.md`（Web: https://zenn.dev/bobtk/books/gpu-sensei-cutile-python/viewer/local-ai ）

## 節

- 3.1 環境構築
	- 3.1.1 前提条件の確認
	- 3.1.2 コンテナと仮想環境の準備
	- 3.1.3 行列積によるGPUの動作確認
- 3.2 行列積でCPUとGPUの速度差を測る
	- 3.2.1 行列積の測定関数
	- 3.2.2 測定スクリプトの実行
	- 3.2.3 実測結果と読み取り
- 3.3 手元のGPUで動かす日本語LLM
	- 3.3.1 ライブラリの追加
	- 3.3.2 モデルの選定と実行の準備
	- 3.3.3 LLM推論スクリプトの実装
	- 3.3.4 実行と出力

## この章で説明する用語

- BF16（bfloat16）（3.2.2 測定スクリプトの実行）
- Tensor Core（3.2.2 測定スクリプトの実行）
- VRAM（Video RAM）（3.3.2 モデルの選定と実行の準備）

## 図

- 図3.1 行列積1回の時間（3.2.3 実測結果と読み取り）

## コマンドと出力例

出力例はDGX Sparkのものです。時間や速さの値は環境で変わります。

### 3.1.1 前提条件の確認

```bash
docker run --rm --gpus all ubuntu:24.04 nvidia-smi
```

### 3.1.2 コンテナと仮想環境の準備

```bash
cd ~
git clone https://github.com/bobtakumi/gpu-sensei-cuTile.git
cd gpu-sensei-cuTile
docker build -t gpu-sensei container
bash container/run.sh
```

### 3.1.2 コンテナと仮想環境の準備

```bash
uv venv --python 3.14 .gpu-ai
uv pip install torch --index-url https://download.pytorch.org/whl/cu135
```

### 3.1.3 行列積によるGPUの動作確認

```bash
cd chapters/part1/03-local-ai/code
python check_gpu.py
```

```
CUDA available : True
device         : NVIDIA GB10
compute cap    : 12.1 (sm_121)
torch          : 2.16.0+cu135
matmul on GPU  : OK (result (1024, 1024))
```

### 3.2.2 測定スクリプトの実行

```bash
python bench_matmul_cpu_gpu.py
```

### 3.3.1 ライブラリの追加

```bash
cd ~/gpu-sensei-cuTile
uv pip install transformers accelerate
```

### 3.3.2 モデルの選定と実行の準備

```bash
cd ~/gpu-sensei-cuTile
uv pip install bitsandbytes
```

```
GPU が CPU より速いのはなぜですか。3 文で説明してください。
```

### 3.3.4 実行と出力

```bash
cd chapters/part1/03-local-ai/code
python run_llm_local.py --prompt-file prompt.txt
```

### 3.3.4 実行と出力

```bash
python run_llm_local.py --prompt-file prompt.txt --4bit
```

```
Q: prompt.txt（入力 101 トークン）

GPUは多数のコアを持ち、同時に多くの演算を並列処理できるため、特に大量のデータや同じ計算を繰り返すタスクで高いスループットを実現します。CPUは少数の高性能コアで汎用的な制御や分岐処理に強く設計されており、個々の命令は高速ですが並列度は限定的です。そのため、GPUは大量の独立した計算を短時間で終えることができ、CPUよりも特定のワークロードで速くなるのです。

[重みの読み込み：115.2 秒]
[生成速度：143 トークンを 11.4 秒で生成 = 毎秒 12.5 トークン]
```
