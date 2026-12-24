# 第 7 章 測定とプロファイリング

- 本文: `book/07-profile-and-metrics.md`（Web: https://zenn.dev/bobtk/books/gpu-sensei-cutile-python/viewer/profile-and-metrics ）

## 節

- 7.1 性能の上限と演算強度
- 7.2 実行時間の計測
- 7.3 nsysとncu
- 7.4 nsysでどこに時間がかかっているかを見る
- 7.5 ncuで1つのカーネルの中を見る
	- 7.5.1 コピーカーネルの実効帯域
	- 7.5.2 ベクトル加算をncuで測る
	- 7.5.3 行列積をncuで測る
	- 7.5.4 演算器の稼働率と占有率
- 7.6 メモリ律速か計算律速か
- 参考文献

## この章で説明する用語

- FLOPS（floating-point operations per second）（7.1 性能の上限と演算強度）
- FLOP（floating-point operation）（7.1 性能の上限と演算強度）
- メモリ律速（memory-bound）（7.1 性能の上限と演算強度）
- 計算律速（compute-bound）（7.1 性能の上限と演算強度）
- 演算強度（Arithmetic Intensity）（7.1 性能の上限と演算強度）
- Rooflineモデル（7.1 性能の上限と演算強度）
- 公称のメモリ帯域（7.1 性能の上限と演算強度）
- ウォームアップ（7.2 実行時間の計測）
- 定常状態（7.2 実行時間の計測）
- CUDA Event（7.2 実行時間の計測）
- NVIDIA Nsight Systems（nsys）（7.3 nsysとncu）
- NVIDIA Nsight Compute（ncu）（7.3 nsysとncu）
- パフォーマンスカウンタ（7.3 nsysとncu）
- NVTX（7.4 nsysでどこに時間がかかっているかを見る）
- 実効帯域（7.5.1 コピーカーネルの実効帯域）
- コピーカーネル（7.5.1 コピーカーネルの実効帯域）
- 演算器の稼働率（7.5.2 ベクトル加算をncuで測る）
- DRAMへのリクエスト量（7.5.2 ベクトル加算をncuで測る）
- DRAMとの実転送量（7.5.2 ベクトル加算をncuで測る）
- キャッシュヒット（7.5.2 ベクトル加算をncuで測る）
- キャッシュミス（7.5.2 ベクトル加算をncuで測る）
- セクタ（7.5.2 ベクトル加算をncuで測る）
- Tensorパイプの使用率（7.5.3 行列積をncuで測る）
- 占有率（Occupancy）（7.5.4 演算器の稼働率と占有率）
- 理論占有率（Theoretical Occupancy）（7.5.4 演算器の稼働率と占有率）
- 達成占有率（Achieved Occupancy）（7.5.4 演算器の稼働率と占有率）

## 図

- 図7.1 Rooflineモデルの2本の上限の線と、メモリ律速・計算律速の領域のイメージ（7.1 性能の上限と演算強度）
- 図7.3 8,192トークンの記録の全体のタイムライン（7.4 nsysでどこに時間がかかっているかを見る）
- 図7.4 推論の区間（104〜114秒）のタイムライン（7.4 nsysでどこに時間がかかっているかを見る）
- 図7.5 入力の長さごとのカーネル時間の内訳（AttentionはPyTorchのFlashAttention）（7.4 nsysでどこに時間がかかっているかを見る）
- 図7.6 GB10のRooflineの図と2つのカーネルの実測の点（7.6 メモリ律速か計算律速か）

## 番号つきの枠

| 枠 | 見出し | 掲載コード |
|---|---|---|
| 7.2-1 | 計測の関数 | `chapters/part2/07-profile-and-metrics/code/measure.py` |
| 7.5-1 | コピーのカーネル: copy_fromのタイルをcopy_toへ書き出す | `chapters/part2/07-profile-and-metrics/code/copy_tile.py` |
| 7.5-2 | コピーの起動: グリッドを決めてカーネルを起動する | `chapters/part2/07-profile-and-metrics/code/copy_tile.py` |
| 7.5-3 | ncuに測らせるベクトル加算を1回起動する | `chapters/part2/07-profile-and-metrics/code/vecadd_once.py` |
| 7.5-4 | ncuに測らせる行列積を1回起動する | `chapters/part2/07-profile-and-metrics/code/matmul_once.py` |

## コマンドと出力例

出力例はDGX Sparkのものです。時間や速さの値は環境で変わります。

### 7.2 実行時間の計測

```bash
cd ~/gpu-sensei-cuTile/chapters/part2/07-profile-and-metrics/code
python bench_kernels.py
```

```
ベクトル加算: 初回 169.209 ms, 定常中央値 3.564 ms
行列積: 初回 215.588 ms, 定常中央値 20.392 ms
```

### 7.4 nsysでどこに時間がかかっているかを見る

```bash
nsys profile \
  --trace=cuda-sw,nvtx --stats=true \
  python ~/gpu-sensei-cuTile/chapters/part1/03-local-ai/code/run_llm_local.py \
  --prompt-file prompts/prompt_8192.txt --max-new-tokens 64
```

```
[6/7] Executing 'cuda_gpu_mem_time_sum' stats report

Time (%)  Total Time (ns)  Operation
--------  ---------------  ------------------------------
   100.0     100700198261  [CUDA memcpy Host-to-Device]
     0.0           276129  [CUDA memcpy Device-to-Device]
     0.0           117184  [CUDA memcpy Device-to-Host]
     0.0            25344  [CUDA memset]
```

### 7.5.1 コピーカーネルの実効帯域

```bash
python copy_tile.py
```

```
コピーカーネル（要素数 67108864）: 中央値 2.411 ms | 実効帯域 222.68 GB/s
```

### 7.5.2 ベクトル加算をncuで測る

```bash
ncu --set full python vecadd_once.py
```

```
[Launch-and-attach]
--clock-control = base
```

### 7.5.2 ベクトル加算をncuで測る

```bash
ncu --section-folder sections --section BookValues python vecadd_once.py
```

### 7.5.3 行列積をncuで測る

```bash
ncu --set full python matmul_once.py
```

### 7.5.3 行列積をncuで測る

```bash
ncu --section-folder sections --section BookValues python matmul_once.py
```

```
Section: 本文で確かめる値
--------------------------- ----------- ------------
Metric Name                 Metric Unit Metric Value
--------------------------- ----------- ------------
L2のミスのセクタ                 sector    140571219
Tensorパイプの使用率                  %        12.67
--------------------------- ----------- ------------
```

### 7.6 メモリ律速か計算律速か

```bash
ncu --section SpeedOfLight_HierarchicalTensorRooflineChart \
  --print-details all python matmul_once.py
```

```
L2 Cache Roofline (Op:hmma Src:tf32 Dst:fp32 Sparsity:off)
Peak Work
----------------------------- ----------- ------------
Metric Name                   Metric Unit Metric Value
----------------------------- ----------- ------------
SM Frequency                          Ghz         2.14
Theoretical Tensor Operations                    24576
----------------------------- ----------- ------------
…
L2 Cache Achieved Value (Op:hmma Src:tf32 Dst:fp32 Sparsity:off)
Achieved Work
--------------------------- ----------- ------------
Metric Name                 Metric Unit Metric Value
--------------------------- ----------- ------------
SM Frequency                        Ghz         2.14
Tensor Operations Per Cycle                  3160.12
--------------------------- ----------- ------------
```
