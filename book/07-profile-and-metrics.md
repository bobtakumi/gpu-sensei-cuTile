# 第7章 測定とプロファイリング
GPUプログラミングの真髄はパフォーマンスの追求にある、と言っても過言ではありません。パフォーマンスが必要でないのであれば、そもそも面倒な並列プログラミングやGPUは不要で、ナイーブにCPUで直列に処理すれば事足ります。

パフォーマンス追求においては「推察するな、計測せよ」という格言があります。

推察で当てずっぽうな改善を実施してもボトルネックへの対処はできず、ヘタをするとパフォーマンスを悪化させてしまう可能性すらあります。本章ではその計測の実践方法を見てみましょう。第6章のベクトル加算と行列積、第3章のLLMの推論を題材に、ボトルネックを特定し、対処手段を検討する手順を実践します。本章では以下のトピックを解説します。

- 性能の上限と演算強度
- 実行時間の測り方
- nsysとncuという二つのプロファイリングツール
- nsysでどこに時間がかかっているかを見る方法
- ncuで1つのカーネルの中を見る方法
- メモリ律速か計算律速かの見分け方

---

## 7.1 性能の上限と演算強度

章冒頭の「推察するな、計測せよ」に沿って計測をしても、測った値が速いのか遅いのかは、比べる上限がなければ判断できません。カーネルの性能の上限は、演算の性能の上限とメモリ帯域（第2章）の上限の2つがあり、低いほうで決まります[2]。演算の性能は1秒あたりの浮動小数点演算の回数で表し、単位は **FLOPS（floating-point operations per second）** で、この章ではTFLOPS（1秒あたり1兆回）を使います。積和1回は掛け算と足し算の2 **FLOP（floating-point operation）** として扱います。性能がメモリ帯域で制限される状態を**メモリ律速（memory-bound）**、演算の性能で制限される状態を**計算律速（compute-bound）** と呼びます[2]。

性能が2つの上限のどちらで決まるかは、カーネルがメモリと1バイト読み書きするごとに何回の浮動小数点演算を行うかによります。この値を**演算強度（Arithmetic Intensity）** と呼びます（単位はFLOP/Byte）。演算強度の記号を $I$ として数式で書くと次のとおりです。

$$I = \frac{W}{D}$$

記号の意味は次のとおりです。

- $I$: 演算強度（FLOP/Byte）
- $W$: 演算の回数（FLOP）
- $D$: メモリと読み書きしたデータの量（Byte）

第6章のベクトル加算の演算強度をコードから見積もります。FP32のベクトル加算は、要素1つにつきFP32の `vector_a` と `vector_b` から2要素（8バイト）を読み込み、加算を1回行い、結果のFP32の1要素（4バイト）を書き戻します。12バイトの転送に対して1回の演算なので、演算強度は次のとおりです。

$$I_{\text{vecadd}} = \frac{1 \text{ FLOP}}{12 \text{ Byte}} \approx 0.083 \text{ FLOP/Byte}$$

2つの上限のどちらで性能が決まっているかを見分けるために、横軸に演算強度、縦軸に性能を取り、ハードウェアの性能の上限を2本の線で描く図を使います。この図を**Rooflineモデル**と呼びます。Rooflineモデルを図7.1に示します。

![図7.1 Rooflineモデルの2本の上限の線と、メモリ律速・計算律速の領域のイメージ](images/07-profile-and-metrics/profile-and-metrics-roofline-lines.png)

Rooflineモデルの図は、何桁も違う演算強度と性能を1枚に並べるため、両軸とも対数の目盛りで描くことが多く[6]、図7.1もそう描きます。2本の上限の線は、次の式で表せます[2][6]。

$$P_{\text{max}} = \min(P_{\text{peak}},\ B \times I)$$

記号の意味は次のとおりです。

- $P_{\text{max}}$: カーネルが出せる性能の上限（FLOPS）
- $P_{\text{peak}}$: ハードウェアが出せる演算の性能の上限（FLOPS）
- $B$: メモリ帯域の上限（Byte/s）
- $I$: 演算強度（FLOP/Byte）

水平の線は $P_{\text{max}} = P_{\text{peak}}$ で決まります。左下から右上へ上がる斜めの線は $P_{\text{max}} = B \times I$ で、両軸を対数の目盛りにすると $\log P_{\text{max}} = \log B + \log I$ となるため、傾き1の直線になります。本章では、$B$ にメーカーが仕様として示す**公称のメモリ帯域**（GB10では273 GB/s）を使います。図7.1で2本の線が交わる折れ曲がりの黒丸は、メモリ律速と計算律速の境になる演算強度を表し、この点より左ではカーネルはメモリ律速、右では計算律速になります。

Rooflineモデルの図には、カーネルを1つの点として打ちます。点の横軸はカーネルの演算強度、縦軸がそのカーネルが実際に出した性能です。カーネルはハードウェアの上限より高い性能を出せないため、点は2本の線の下に来ます[2]。斜めの線で上限が決まる点（メモリ律速）の性能を上げる方法は、演算強度を上げて点を右へ動かすことです[2]。演算強度を上げるには、同じ演算に対するメモリとの読み書きの量を減らします。

## 7.2 実行時間の計測

7.1節のRooflineモデルの図に点を打つには、FLOPS（演算の回数 ÷ 実行時間）の実測が必要です。そのためにまず、実行時間を正しく測ります。

cuTile Pythonでは、最初の `ct.launch` の呼び出し時にJITコンパイルが走り、2回目からはコンパイル済みのものを使います[3]。そのため、本番の計測の前にカーネルを数回**ウォームアップ**して、定常状態にしておくのが適切な場合が多いです。**定常状態**は、JITコンパイルが済み、毎回の実行時間がそろった状態です。この章では、初回の時間と定常状態の時間を分けて測ります。

また、`ct.launch` はカーネルの完了を待たずにCPUへ応答を返すため、CPUの時計で前後の時刻の差を取ると、カーネルが終わる前の時刻を終わった時刻として扱い、実際より短い時間を測ってしまいます。そのため、計測区間をCUDA Eventで挟んでGPU側で計時します。**CUDA Event**は、GPUへ送った処理の流れの中に記録するマーカーで、2つのマーカーのあいだの時間をGPU側で測れます。

さらに、OSのほかの処理やGPUのクロックの変動などで計測値が長く出る回があるため、ばらつきや外れ値に引っぱられないよう、複数回測った値の中央値を用いると、実態を表す安定的な計測ができます。本書では、10回測った中央値を採用することにします。

ウォームアップとCUDA Eventによる計時を1つの関数にまとめて、`measure.py` に書きます。ファイルの先頭のimportと定数は次のとおりです。

```python:chapters/part2/07-profile-and-metrics/code/measure.py
"""第6章以降のカーネルの所要時間を、初回と定常それぞれで測る。"""

import torch

# 時間を測る前にカーネルを実行しておく回数（初回の1回を含む）
NUM_WARMUP_RUNS = 3
# 時間を測る回数
NUM_REPEATS = 10
```

計測の関数は次のとおりです。

```python:chapters/part2/07-profile-and-metrics/code/measure.py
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
```

この関数で、第6章のベクトル加算と行列積の実行時間を測ります。ベクトル加算は $2^{26}$ 要素を扱います。行列積はサイズ4,096の正方行列どうしの行列積を扱い、タイルは既定の64 × 64 × 32です。

2つのカーネルを測るスクリプト `bench_kernels.py` の全文を次に示します。

:::details chapters/part2/07-profile-and-metrics/code/bench_kernels.py
```python:chapters/part2/07-profile-and-metrics/code/bench_kernels.py
"""第6章のベクトル加算と行列積の所要時間を、7.2節のmeasure_msで測る。"""

import statistics
import torch

# 本書の第6章で作ったベクトル加算と行列積を実行する関数
from gpusensei.ch06.vecadd_tile import vecadd
from gpusensei.ch06.matmul_tile import tile_matmul
# 本書の7.2節で作った計測の関数
from gpusensei.ch07.measure import measure_ms

# ベクトルの要素数。L2キャッシュに収まらないサイズに設定
NUM_ELEMENTS = 2 ** 26

def main():
    vector_a = torch.rand(NUM_ELEMENTS, device="cuda")
    vector_b = torch.rand(NUM_ELEMENTS, device="cuda")
    # 行列積の入力となるFP32行列（第6章と同じ4,096 × 4,096）
    # 1枚は約67 MBで、L2（約25 MB）を超える大きさ
    A = torch.randn(4_096, 4_096, device="cuda")
    B = torch.randn(4_096, 4_096, device="cuda")
    # 測るカーネルの並び（名前、実行する関数、引数）
    benchmarks = [
        ("ベクトル加算", vecadd, (vector_a, vector_b)),
        ("行列積", tile_matmul, (A, B))
    ]

    # 2つのカーネルをどちらもmeasure_msで測り、初回と定常の値を表示する
    for kernel_name, target_fn, fn_args in benchmarks:
        first_ms, durations_ms = measure_ms(target_fn, *fn_args)
        steady_median_ms = statistics.median(durations_ms)
        print(
            f"{kernel_name}: 初回 {first_ms:.3f} ms, "
            f"定常中央値 {steady_median_ms:.3f} ms"
        )

if __name__ == "__main__":
    main()
```
:::

この章の `code` ディレクトリで次を実行します。

```bash
cd ~/gpu-sensei-cuTile/chapters/part2/07-profile-and-metrics/code
python bench_kernels.py
```

GB10で1回実行した出力は次のとおりです。初回の計測値と、ウォームアップ後の10回計測の中央値が、カーネルごとに出ます。

```
ベクトル加算: 初回 169.209 ms, 定常中央値 3.564 ms
行列積: 初回 215.588 ms, 定常中央値 20.392 ms
```

初回の1回にはJITコンパイルの時間が入るため、定常の中央値よりずっと長くかかります。以降の節では、定常中央値を使います。

## 7.3 nsysとncu

7.2節のCUDA Eventで分かるのは、コード上で指定した区間の時間だけで、プログラムのどこに時間がかかっているかも、カーネルの実行にその時間がかかる理由も分かりません。NVIDIAは、この2つを別々のツールで見られるようにしています。

**NVIDIA Nsight Systems（nsys）** は、CPU側でのCUDA APIの呼び出しやメモリのコピー、GPUでのカーネルの実行を含めたプログラム全体の処理を、1本の時間軸の上に記録するプロファイラです[4]。**NVIDIA Nsight Compute（ncu）** は、カーネルの1回の起動を対象に、GPUの**パフォーマンスカウンタ**の値を集めて出力するプロファイラです[1]。パフォーマンスカウンタは、実行した命令の数や、キャッシュで目的のデータが見つからなかった回数のような、ハードウェアの中で起きた出来事の回数を数える仕組みです[1]。

2つのツールの特徴を比較すると、次のとおりです。

| | nsys（Nsight Systems） | ncu（Nsight Compute） |
|---|---|---|
| 何を見るか | プログラム全体で、どこに時間がかかっているか | 1つのカーネルの中で、GPUのどこがどれだけ動いているか |
| 対象 | プロセス全体（CUDA APIの呼び出し・メモリのコピー・カーネル） | カーネルの1回の起動 |
| 記録の仕方 | 処理の始まりと終わりを、1回の実行の中で時間軸に記録する | パフォーマンスカウンタを読み、足りない分はカーネルを実行し直す |
| 実行への影響 | カーネルをプログラムのとおりに走らせる・クロックを固定しない | カーネルを1本ずつ走らせる・カーネルを実行し直すたびにキャッシュを空にする・SMのクロックを固定する |
| 出力 | 時間軸の図（タイムライン）と、カーネルやコピーの時間の集計の表 | 指標の表（GPUの各部がどれだけ動いたか、キャッシュでデータが見つかったかなど） |
| 向いていないこと | 1つのカーネルの中を詳しく見ること | CPU側の処理を見ること |

NVIDIAは、最初にnsysでプログラム全体を見て、時間のかかっているカーネルを見つけてから、そのカーネルにncuを使う順を案内しています[4][5]。この順を図7.2に示します。

```mermaid
flowchart TB
    subgraph NSYS["nsys　プログラム全体"]
        direction LR
        A["プログラムを1回実行し<br>CUDA APIの呼び出し・<br>コピー・カーネルを記録する"] --> B["時間のかかっている<br>カーネルを見つける"]
    end
    subgraph NCU["ncu　1つのカーネルの中"]
        direction LR
        C["そのカーネルの起動を<br>実行し直しながら<br>カウンタを読む"] --> D["そのカーネルの性能を<br>何が制限しているかを読む"]
    end
    NSYS --> NCU
```
図7.2 nsysでプログラム全体から時間のかかるカーネルを見つけ、ncuでそのカーネルの中を見る

ncuでは、メモリ帯域に加えて、SMの中の各部がどれだけ動いているかを表す演算器の稼働率（7.5.2項）や、SMにワープがどれだけ乗っているかを表す占有率（7.5.4項）も見ます。これらの指標から、そのカーネルの性能を何が制限しているかを確認します。

## 7.4 nsysでどこに時間がかかっているかを見る

7.2節では、第6章の2つのカーネルについて、どこを測るかを決め打ちして時間を測りました。実際のプログラムでは、まずどこに時間がかかっているかをnsysで見つけるのが常套手段です。

ここでは、第3章で動かした日本語LLMの推論スクリプト `run_llm_local.py` を、長いプロンプトで動かした場合のプロファイリングを題材とします。プロンプトは、この章の `code/prompts/` にある3本のテキストファイル `prompt_1024.txt`・`prompt_4096.txt`・`prompt_8192.txt` です。「次の文章を要約してください。」に長い文章を続けたもので、チャットの書式を含めて、スクリプトがモデルに渡す入力がちょうど1,024・4,096・8,192トークンになる長さにしてあります。まず8,192トークンの1本を、7.2節と同じ `code` ディレクトリで記録します。

```bash
nsys profile \
  --trace=cuda-sw,nvtx --stats=true \
  python ~/gpu-sensei-cuTile/chapters/part1/03-local-ai/code/run_llm_local.py \
  --prompt-file prompts/prompt_8192.txt --max-new-tokens 64
```

行末の `\` は、コマンドが次の行に続くことを示します。

- 1行目 `nsys profile`: 後ろに書いたコマンドを実行しながら、その処理を記録するコマンド
- 2行目: nsysの引数
  - `--trace=cuda-sw,nvtx`: CUDAの呼び出しとカーネルを記録する `cuda-sw` と、**NVTX**（プログラムの区間に名前を付けて記録する仕組み）の区間を記録する `nvtx` の指定
  - `--stats=true`: 記録の要約をターミナル上にテキストの表として出力する指定
- 3行目: 記録するプログラム（第3章の推論スクリプト `run_llm_local.py`）
- 4行目: スクリプトの引数
  - `--prompt-file`: 第3章の `run_llm_local.py` が持つ、プロンプトのテキストをファイルから読み込む引数
  - `--max-new-tokens 64`: 生成を64トークンで止める引数

モデルの読み込みを含めて数分かかります。メモリが16 GBのGPUでは付録BのB.1節、メモリが8 GBのGPUでは付録BのB.2節を見てください。

まずプログラム全体を見ます。8,192トークンの記録では、nsysのメモリのコピーの集計（`cuda_gpu_mem_time_sum`）に次の表が出ます。

```
[6/7] Executing 'cuda_gpu_mem_time_sum' stats report

Time (%)  Total Time (ns)  Operation
--------  ---------------  ------------------------------
   100.0     100700198261  [CUDA memcpy Host-to-Device]
     0.0           276129  [CUDA memcpy Device-to-Device]
     0.0           117184  [CUDA memcpy Device-to-Host]
     0.0            25344  [CUDA memset]
```

`[CUDA memcpy Host-to-Device]` の行は、第3章で見たモデルの重み（約17 GB）をホストからGPUへ送るコピーで、合計は約100秒です。

一方、スクリプトが末尾に出す推論の時間は8,192トークンで8.2秒でした。`prompt_8192.txt` を `prompt_1024.txt` と `prompt_4096.txt` に替えて記録すると、推論の時間は1,024トークンで5.6秒、4,096トークンで6.6秒で、入力を8倍にしても約1.5倍しか伸びません。この結果から、推論の時間の大半は、入力の長さによらない処理が占めていることになります。

`nsys` は、同じ実行で `code` ディレクトリに記録ファイル（例: `report1.nsys-rep`）も書き出します。重みのコピーが記録の大半を占めることを、このファイルをNsight SystemsのGUIで開いた図7.3で見ます。図7.3では、4本のスレッドでGPUへのコピー（`cudaMemcpyAsync`）が約100秒続き、カーネルが走るのは最後の約10秒です。

![図7.3 8,192トークンの記録の全体のタイムライン](images/07-profile-and-metrics/profile-and-metrics-nsys-whole.png)

推論の区間でGPUが何に時間を使ったかは、カーネルの集計（CUDA Kernel Summary・`cuda_gpu_kern_sum`）で見ます。この表に入るのはGPUで走ったカーネルの時間だけで、重みのコピーは入りません。nsysの表は1行が1種類のカーネルなので、本書ではカーネル名に含まれる語で処理の種類に分けます。名前に `gemvx` を含む行は行列ベクトル積、`cutlass`・`nvjet`・`gemm` のどれかを含む行は行列積、`pytorch_flash` を含む行はAttention、残りはその他です。`gemvx` はNVIDIAの行列演算ライブラリであるcuBLASの行列ベクトル積のカーネルの名前で、`pytorch_flash` はPyTorchに含まれているFlashAttentionのカーネルの名前です。

線形層の計算が行列積と行列ベクトル積の2つに分かれるのは、推論の処理が2つの区間に分かれるためです。詳しくは第9章で解説しますが、LLMの推論の処理は、はじめにプロンプトのトークンをまとめて処理する区間（prefill）と、そのあと1トークンずつ生成する区間（decode）の2つのステップに分かれます。モデルの中ではトークン1つが1本のベクトルで表され、重み行列を掛ける線形層の計算は、prefillの区間では行列積になり、decodeの区間では入力がベクトル1本のため行列とベクトルの積（行列ベクトル積）になります。

図7.3の末尾にある推論の区間を時間軸で広げると、図7.4のとおりprefillとdecodeの2つの区間が見えます。図7.4では、CUDA HWの行の前半の約2秒がprefillの区間、後半の約6秒がdecodeの区間です。

![図7.4 推論の区間（104〜114秒）のタイムライン](images/07-profile-and-metrics/profile-and-metrics-nsys-inference.png)

入力の長さごとのカーネルの時間の内訳を図7.5に示します。

![図7.5 入力の長さごとのカーネル時間の内訳（AttentionはPyTorchのFlashAttention）](images/07-profile-and-metrics/profile-and-metrics-nsys-breakdown.png)

図7.5のAttentionはPyTorchのFlashAttentionで、本書が第14章と第15章で実装する改善が既に入った結果です。

図7.5のとおり、生成を64トークンで止めたこの条件では、行列ベクトル積の時間はどの長さでも約4.65秒です。一方、Attentionの時間は入力を1,024から8,192トークンへ8倍に伸ばすと約0.037秒から約0.49秒へと約13倍に伸びており、FlashAttentionを使っても入力が長くなるとAttentionの時間は入力の長さ以上に増えます。

## 7.5 ncuで1つのカーネルの中を見る

ncuの指標は、カーネルのコードと見比べることで、何をどれだけ読み書きしたかが分かります。7.4節で時間の大半を占めた行列ベクトル積のカーネル（`gemvx`）は、本書にコードの無いcuBLASのものなので、ここでは第6章の2つのカーネルで、ncuの指標の読み方を見ます。

### 7.5.1 コピーカーネルの実効帯域

カーネルがDRAMと読み書きしたバイト数を所要時間で割った値を**実効帯域**と呼びます。メモリ律速のカーネルがメモリ帯域をどれだけ使えているかは、この実効帯域の値で読みます。

公称のメモリ帯域は、データを読んで書くだけのカーネルでも出せるとは限りません。そのため、この章では、同じマシンで**コピーカーネル**が出す実効帯域を測り、7.5.2項以降のカーネルの実効帯域と比べます。コピーカーネルは、入力配列のデータを読み、出力配列へ書き出すだけのカーネルです。実装は `code/copy_tile.py` を参照してください。ファイルの先頭のimportと定数の定義は次のとおりです。

```python:chapters/part2/07-profile-and-metrics/code/copy_tile.py
"""入力配列を読み、出力配列へ書き出すカーネルで、実効帯域を測る。"""

import statistics

import cuda.tile as ct
import torch

# 本書の7.2節で作った計測の関数
from gpusensei.ch07.measure import measure_ms

# タイルの大きさの既定値（第6章と同じ。1タイルあたりの要素数）
# タイルの大きさは2のべき乗のみ
DEFAULT_TILE_SIZE = 256
# コピーする配列の要素数（7.2節と同じくL2キャッシュに収まらないサイズに設定）
NUM_ELEMENTS = 2 ** 26
```

コピーのカーネルは次のとおりです。

```python:chapters/part2/07-profile-and-metrics/code/copy_tile.py
@ct.kernel
def copy_kernel(copy_from, copy_to, TILE_SIZE: ct.Constant[int]):
    # 7.5-1 コピーのカーネル: copy_fromのタイルをcopy_toへ書き出す
    # copy_from: 1次元のFP32入力配列
    # copy_to: copy_fromと同じ長さのFP32出力配列
    # TILE_SIZE: 1タイルあたりの要素数（2のべき乗）
    tile_idx = ct.bid(0)
    tile = ct.load(copy_from, index=(tile_idx,), shape=(TILE_SIZE,))
    ct.store(copy_to, index=(tile_idx,), tile=tile)
```

`copy_kernel` は、第6章の `vector_add` から足し算を除き、入力配列を1本にしたカーネルです。起動の関数は次のとおりです。

```python:chapters/part2/07-profile-and-metrics/code/copy_tile.py
def copy_tile(copy_from):
    """copy_fromの全要素を別の配列へコピーして返す。

    copy_from: 1次元のFP32配列
    戻り値: copy_fromと同じshape・dtypeの新しい配列
    """
    # 7.5-2 コピーの起動: グリッドを決めてカーネルを起動する
    copy_to = torch.empty_like(copy_from)
    # ブロックの数: 要素数をタイルの大きさで割って切り上げる
    num_tiles = ct.cdiv(copy_from.numel(), DEFAULT_TILE_SIZE)
    grid = (num_tiles,)
    # copy_kernel()の引数
    kernel_args = (copy_from, copy_to, DEFAULT_TILE_SIZE)
    ct.launch(torch.cuda.current_stream(), grid, copy_kernel, kernel_args)
    return copy_to
```

`copy_tile.py` の全文は次のとおりです。

:::details chapters/part2/07-profile-and-metrics/code/copy_tile.py
```python:chapters/part2/07-profile-and-metrics/code/copy_tile.py
"""入力配列を読み、出力配列へ書き出すカーネルで、実効帯域を測る。"""

import statistics

import cuda.tile as ct
import torch

# 本書の7.2節で作った計測の関数
from gpusensei.ch07.measure import measure_ms

# タイルの大きさの既定値（第6章と同じ。1タイルあたりの要素数）
# タイルの大きさは2のべき乗のみ
DEFAULT_TILE_SIZE = 256
# コピーする配列の要素数（7.2節と同じくL2キャッシュに収まらないサイズに設定）
NUM_ELEMENTS = 2 ** 26

@ct.kernel
def copy_kernel(copy_from, copy_to, TILE_SIZE: ct.Constant[int]):
    # 7.5-1 コピーのカーネル: copy_fromのタイルをcopy_toへ書き出す
    # copy_from: 1次元のFP32入力配列
    # copy_to: copy_fromと同じ長さのFP32出力配列
    # TILE_SIZE: 1タイルあたりの要素数（2のべき乗）
    tile_idx = ct.bid(0)
    tile = ct.load(copy_from, index=(tile_idx,), shape=(TILE_SIZE,))
    ct.store(copy_to, index=(tile_idx,), tile=tile)

def copy_tile(copy_from):
    """copy_fromの全要素を別の配列へコピーして返す。

    copy_from: 1次元のFP32配列
    戻り値: copy_fromと同じshape・dtypeの新しい配列
    """
    # 7.5-2 コピーの起動: グリッドを決めてカーネルを起動する
    copy_to = torch.empty_like(copy_from)
    # ブロックの数: 要素数をタイルの大きさで割って切り上げる
    num_tiles = ct.cdiv(copy_from.numel(), DEFAULT_TILE_SIZE)
    grid = (num_tiles,)
    # copy_kernel()の引数
    kernel_args = (copy_from, copy_to, DEFAULT_TILE_SIZE)
    ct.launch(torch.cuda.current_stream(), grid, copy_kernel, kernel_args)
    return copy_to

def main():
    copy_from = torch.rand(NUM_ELEMENTS, device="cuda")

    _, durations_ms = measure_ms(copy_tile, copy_from)
    steady_median_ms = statistics.median(durations_ms)
    # 1回のコピーで読み書きする2配列分の合計バイト数
    total_bytes = 2 * NUM_ELEMENTS * copy_from.element_size()
    # ミリ秒を秒に、バイトをGBに直して割る
    bandwidth_gbps = (total_bytes / (steady_median_ms * 1e-3)) / 1e9

    print(
        f"コピーカーネル（要素数 {NUM_ELEMENTS}）: "
        f"中央値 {steady_median_ms:.3f} ms | "
        f"実効帯域 {bandwidth_gbps:.2f} GB/s"
    )

if __name__ == "__main__":
    main()
```
:::

7.2節と同じ `code` ディレクトリでコピーカーネルを動かして、実効帯域を測ります。

```bash
python copy_tile.py
```

```
コピーカーネル（要素数 67108864）: 中央値 2.411 ms | 実効帯域 222.68 GB/s
```

データを読み書きするだけのコピーカーネルでも、実効帯域は約220 GB/sで、公称のメモリ帯域（273 GB/s）に届きません。

以降では、この約220 GB/sを、読み書きだけのカーネルがこのマシンで出せる実効帯域として、第6章の2つのカーネルの実効帯域と比べます。

### 7.5.2 ベクトル加算をncuで測る

ncuは、引数で対象を絞らなければ、プログラムの実行中に起動されたカーネルを1回ずつすべて記録します。7.2節の `bench_kernels.py` はウォームアップ3回と計測10回でカーネルごとに計13回起動するため、そのまま渡すとカーネル1つにつき13本分の記録が並びます。そこで、第6章の `vecadd` を1回だけ起動して記録を1本に絞るスクリプトを用意します。

```python:chapters/part2/07-profile-and-metrics/code/vecadd_once.py
"""第6章のベクトル加算を1回起動し、ncuの記録をこのカーネル1本に絞る。"""

import torch

# 本書の第6章で作ったベクトル加算を実行する関数
from gpusensei.ch06.vecadd_tile import vecadd

# 7.5-3 ncuに測らせるベクトル加算を1回起動する

# 入力配列の要素数（7.2節と同じくL2キャッシュに収まらないサイズに設定）
NUM_ELEMENTS = 2 ** 26
# 乱数を作るカーネルをncuの記録に混ぜないため、入力はCPUで作ってGPUへ移す
vector_a = torch.rand(NUM_ELEMENTS).cuda()
vector_b = torch.rand(NUM_ELEMENTS).cuda()
vecadd(vector_a, vector_b)
# カーネルの起動は完了を待たずに戻るので、カーネルが終わるまで待つ
torch.cuda.synchronize()
```

ncuは1回の起動を何度も実行し直してカウンタを読み分け、そのたびにキャッシュを空にします[1]。

さらにncuの `Duration` はGPUがカーネルを実行した時間だけで、起動の前にホスト側で行うJITコンパイルは含まれないため、7.2節のようなウォームアップは必要ありません。なお、ncuが出す `Duration` はnsysや7.2節の方法で測った実行時間とは条件が異なり値がそろうとは限らないため[1]、この章では実行時間は7.2節の方法で測り、ncuは指標を読むために使います。

同じ `code` ディレクトリで、次を実行します。

```bash
ncu --set full python vecadd_once.py
```

`--set full` は、ncuが持つ計測のセクションをすべて取得する指定です。

ncuは、実行したディレクトリにある設定ファイル `config.ncu-cfg` を読み込みます。この章の `code` ディレクトリには、次の2行の設定ファイルを置いてあります。

```text:chapters/part2/07-profile-and-metrics/code/config.ncu-cfg
[Launch-and-attach]
--clock-control = base
```

`--clock-control = base` は、ncuが固定するSMのクロックを、ベースクロック（定格のクロック）にする指定です。どの回も同じクロックで測るので、測った値を同じ条件で比べられます。GB10で固定したときのSMのクロックは2.14 GHzです。

なお、`ncu` が権限のエラーで止まったときは、付録BのB.3節を見てください。

GPU Speed Of Light Throughputのセクションは、GPUの各部の稼働を、理論上の最大に対する割合で示します。ベクトル加算のncuの出力のうち、この章で読む2行を次に示します。

:::details ncuの出力（ベクトル加算・GPU Speed Of Light Throughput）
```
Section: GPU Speed Of Light Throughput
----------------------- ----------- ------------
Metric Name             Metric Unit Metric Value
----------------------- ----------- ------------
Duration                         ms         3.57
Compute (SM) Throughput           %         6.58
----------------------- ----------- ------------
```
:::

出力のうち `Duration` の行は、カーネル1回の所要時間です。`Compute (SM) Throughput` の行は、SMの中の各部の稼働率のうち最も高いものを示す値で、この章ではこの値を**演算器の稼働率**として読みます。

実効帯域を出して7.5.1項で算出したコピーカーネルの実効帯域と比べるには、カーネルがDRAMと実際に読み書きしたバイト数が必要です。次の4つの用語を使います。初めの2つは本書での呼び名です。

- カーネルがグローバルメモリの配列を読み書きするために出すリクエストのバイト数: **DRAMへのリクエスト量**
- リクエストのうちDRAMまで届いて実際に読み書きしたバイト数: **DRAMとの実転送量**
- 探すデータがキャッシュにあった状態: **キャッシュヒット**
- 探すデータがキャッシュになかった状態: **キャッシュミス**

第4章の図4.8のとおり、SMの中にはL1キャッシュがあり、SMの外にL2キャッシュ、さらにその外にDRAMがあります。SMがグローバルメモリのデータを読むときは、L1キャッシュ、L2キャッシュの順に探します。GPUは、L2キャッシュでミスした分だけをDRAMから読み込みます。そのため、同じデータを何度も読むカーネルでは、DRAMとの実転送量がDRAMへのリクエスト量より小さくなります。GB10のncuには、DRAMとの読み書きの量を示す指標（名前が `dram__` で始まる指標）がありません。そのため、この章ではL2キャッシュでのやり取りを見てDRAMとの実転送量を求めます。

L2キャッシュはチップ内にあり、すべてのSMから共通に使われるキャッシュで、GB10では約25 MBです。DRAMはチップ外のグローバルメモリで、GB10ではCPUと共有するメモリ（第4章のユニファイドメモリ）です。

コピーやベクトル加算のように各要素を1回ずつ読み書きするカーネルでは、DRAMとの実転送量をコードの読み書きの量から見積もれます。ベクトル加算の場合は、読み込み2配列（`vector_a` と `vector_b`）と書き込み1配列（`vector_out`）で、合計 $3 \times 2^{26} \times 4$ バイト（約0.81 GB）です。

DRAMとの実転送量は、L2キャッシュでミスした**セクタ**（キャッシュとメモリがデータをやり取りする単位で、1セクタは32バイトです）の数に32バイトを掛けて求めます。この求め方を、各要素を1回ずつ読み書きし、L2キャッシュでヒットしないベクトル加算で確かめます。

L2のミスのセクタは、`--set full` の出力の表には出ません。そのため、この値と、7.5.3項の行列積で読むTensorパイプの使用率を1つの表に並べるセクションファイルを用意して、もう1回測ります。

- ncuの出力のセクションは、取得する指標とその表示名を並べた、ncuが定める形式のテキストファイル（拡張子 `.section`）で決まります。
- この章では、セクションファイルとして `code/sections/BookValues.section` を使います。

```text:chapters/part2/07-profile-and-metrics/code/sections/BookValues.section
Identifier: "BookValues"
DisplayName: "本文で確かめる値"
Header {
  Metrics {
    Label: "Tensorパイプの使用率"
    Name: "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"
  }
  Metrics {
    Label: "L2のミスのセクタ"
    Name: "lts__t_sectors_lookup_miss.sum"
  }
}
```

`Label` が表示名、`Name` がncuの指標の名前です。

指標を足したいときは、次の順に見ます。

- 指標の名前に出てくる語（`sm`・`lts`・`sector` など）は、Nsight ComputeのKernel Profiling Guideの「[Metrics Decoder](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#metrics-decoder)」に解説がある
- 使える指標の名前と説明は `ncu --query-metrics` で一覧できる
- `Name` には、一覧の名前に集計の方法（`.sum`・`.avg` など）を付けて書き、`Metrics { ... }` のブロックを1つ足す

ベクトル加算は、次のコマンドでこのセクションを指定して測ります。

```bash
ncu --section-folder sections --section BookValues python vecadd_once.py
```

コマンドの引数の意味は次のとおりです。

- `--section-folder`: 自分で用意したセクションファイルのフォルダの指定
- `--section`: 実行するセクションとしてファイルの `Identifier`（ここでは `BookValues`）を選ぶ指定

出力の見出しには `DisplayName`、各行の左には `Label` が出ます。セクションの表の行の並びは、ファイルに書いた順とは限らないので、表示名で行を探します。

ベクトル加算のL2のミスのセクタは約2,518万で、32バイトを掛けると約0.806 GBになり、コードから見積もった0.805 GB（$3 \times 2^{26} \times 4$ バイト）と0.1%以内で合います。ncuの指標からDRAMとの実転送量を求められることが確かめられたので、コードから見積もれない行列積でも同じ求め方を使います。

### 7.5.3 行列積をncuで測る

次は行列積です。第6章の `tile_matmul` を既定のタイルで1回だけ呼ぶスクリプトを用意します。

```python:chapters/part2/07-profile-and-metrics/code/matmul_once.py
"""第6章の行列積を1回起動し、ncuの記録をこのカーネル1本に絞る。"""

import torch

# 本書の第6章で作った行列積を実行する関数
from gpusensei.ch06.matmul_tile import tile_matmul

# 7.5-4 ncuに測らせる行列積を1回起動する

# 第6章の行列積と同じFP32の入力行列（4,096 × 4,096）
# 1枚は約67 MBで、L2（約25 MB）を超える大きさ（7.2節と同じ）
# 乱数を作るカーネルをncuの記録に混ぜないため、入力はCPUで作ってGPUへ移す
A = torch.randn(4_096, 4_096).cuda()
B = torch.randn(4_096, 4_096).cuda()
tile_matmul(A, B)
# カーネルの起動は完了を待たずに戻るので、カーネルが終わるまで待つ
torch.cuda.synchronize()
```

演算器の稼働率と占有率（7.5.4項）を読むために、ベクトル加算と同じく `--set full` で測ります。

```bash
ncu --set full python matmul_once.py
```

行列積では、同じ行や列に並ぶ $C$ のタイルが $A$ や $B$ の同じタイルを使うので（第6章の式 (6.1)）、同じデータを何度も読みます。そのためキャッシュヒットが多く発生し、DRAMへのリクエスト量とDRAMとの実転送量が一致しません。L2キャッシュでヒットした分はDRAMまで行かないため、行列積のDRAMとの実転送量は、7.5.2項と同じくL2のミスのセクタから求めます。

行列積は、Tensor Coreによる行列積和演算（MMA）により実行されます。そこで演算器の稼働率として、`Compute (SM) Throughput` に加えて、Tensorパイプの使用率も読みます。**Tensorパイプの使用率**は、SMが動いていたサイクル（クロックの1周期）のうち、行列積和の命令を実行する部分（Tensorパイプ）が動いていたサイクルの割合です。

行列積も同じセクションを指定して測ります。

```bash
ncu --section-folder sections --section BookValues python matmul_once.py
```

行列積の出力は次のとおりです。

:::details ncuの出力（行列積・本文で確かめる値）
```
Section: 本文で確かめる値
--------------------------- ----------- ------------
Metric Name                 Metric Unit Metric Value
--------------------------- ----------- ------------
L2のミスのセクタ                 sector    140571219
Tensorパイプの使用率                  %        12.67
--------------------------- ----------- ------------
```
:::

L2のミスのセクタは約1億4,057万で、32バイトを掛けると、行列積のDRAMとの実転送量は約4.50 GBになります。3つのカーネルのDRAMとの実転送量・所要時間・実効帯域は次の表のとおりです。コピーカーネルの値は `copy_tile.py` の出力、ベクトル加算と行列積の所要時間は7.2節の出力の定常中央値です。

| カーネル | DRAMとの実転送量 (GB) | 所要時間 (ms) | 実効帯域 (GB/s) |
|---|---:|---:|---:|
| コピーカーネル | 0.537 | 2.411 | 223 |
| ベクトル加算 | 0.805 | 3.564 | 226 |
| 行列積（タイル64 × 64） | 4.50 | 20.392 | 221 |

3つのカーネルの実効帯域は221〜226 GB/sで、ほぼ同じ水準でした。どれも公称のメモリ帯域（273 GB/s）の約8割です。行列積も、データを読み書きするだけのコピーカーネルと同じ速さでしかDRAMと読み書きできていないので、所要時間はDRAMとの読み書きの速さで決まっています。

### 7.5.4 演算器の稼働率と占有率

演算器がどれだけ動くかは、SMにワープがどれだけ常駐しているかにも左右されます。第4章で解説した遅延の隠ぺいにより、あるワープがグローバルメモリからデータが届くのを待つあいだ、別のワープを実行して待ち時間を隠すことができます。前の命令の結果が出るまでの待ち時間も、同じように別のワープで隠せます。この待ち時間を隠すには、SMに実行の準備が整ったワープが十分な数だけ常駐している必要があります。

この常駐の度合いを、次の3つの用語で表します。

- SMに常駐できるワープの上限に対する、実際に常駐しているワープの割合を**占有率（Occupancy）** と呼びます。
- 1ブロックが使うレジスタや共有メモリの量などから決まる占有率の上限を**理論占有率（Theoretical Occupancy）** と呼びます。
- 実際の実行で測った占有率を**達成占有率（Achieved Occupancy）** と呼びます。

演算器の稼働率と占有率は、2つのカーネルの `--set full` の出力から読みます。達成占有率と理論占有率はOccupancyのセクションに出ます。2つのカーネルの値は次の表のとおりです。

| カーネル | Compute (SM) Throughput (%) | Tensorパイプの使用率 (%) | 理論占有率 (%) | 達成占有率 (%) |
|---|---:|---:|---:|---:|
| ベクトル加算 | 6.6 | — | 100 | 90 |
| 行列積 | 13 | 13 | 17 | 12 |

ベクトル加算は、`Compute (SM) Throughput` が6.6%で、演算器はほとんど動いていません。ベクトル加算はTensor Coreを使わないので、Tensorパイプの使用率は読みません（表の「—」）。一方、理論占有率は100%、達成占有率は90%あり、占有率は十分です。

行列積は、`Compute (SM) Throughput` とTensorパイプの使用率がどちらも13%で、SMの中で最も高い稼働率の部分がTensorパイプにあたります。理論占有率は17%、達成占有率は12%と低い値です。それでも実効帯域はコピーカーネルとほぼ同じ水準まで出ているので、この行列積の性能を決めているのは占有率の低さではなく、DRAMとの読み書きの量です。

## 7.6 メモリ律速か計算律速か

ベクトル加算と行列積の実効帯域は、どちらもコピーカーネルとほぼ同じ水準でした。この2つのカーネルを7.1節のRooflineモデルの図に置き、ハードウェアの上限と比べます。

図に点を打つときは、演算強度の分母 $D$ に、7.5節で求めたDRAMとの実転送量を使います。ベクトル加算は、各要素を1回ずつ読み書きするため、7.1節でコードから見積もった値と同じ約0.083 FLOP/Byteです。行列積は、演算の回数が $2 \times 4{,}096^3$ FLOP（約140 GFLOP）、DRAMとの実転送量が4.50 GBなので、演算強度は次のとおりです。

$$I_{\text{matmul}} = \frac{140 \text{ GFLOP}}{4.50 \text{ GB}} \approx 31 \text{ FLOP/Byte}$$

FLOPSは、演算の回数を7.2節の出力の定常中央値で割って求めます。ベクトル加算は約0.019 TFLOPS、行列積は約6.7 TFLOPSです。

第6章の行列積のカーネルは、FP32の入力のタイルをカーネルの中でTF32に変換し、Tensor Coreで行列積和を計算します。そのため、水平の線（演算の性能の上限）は、Tensor CoreがTF32の行列積和で出せる演算の性能の上限にします。この上限の値は、7.5節の行列積と同じ `matmul_once.py` をncuで測って出します。7.5節と同じ `code` ディレクトリで次を実行します。

```bash
ncu --section SpeedOfLight_HierarchicalTensorRooflineChart \
  --print-details all python matmul_once.py
```

コマンドの引数の意味は次のとおりです。

- `--section SpeedOfLight_HierarchicalTensorRooflineChart`: Tensor CoreのRooflineのセクションだけを取得する指定
- `--print-details all`: そのセクションに含まれる詳細な表をすべて出力に出す指定

出力には演算の型ごとに表が並びます。第6章の行列積はTF32の入力の行列積和をFP32で足し込む演算なので、見出しが `L2 Cache Roofline (Op:hmma Src:tf32 Dst:fp32 Sparsity:off)` の上限の表と、`L2 Cache Achieved Value (Op:hmma Src:tf32 Dst:fp32 Sparsity:off)` の達成値の表が対象です。次の抜粋の2つの表から、`SM Frequency`・`Theoretical Tensor Operations`・`Tensor Operations Per Cycle` の行を読みます。

:::details ncuの出力（行列積・Tensor CoreのRoofline）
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
:::

2つの表から読む行の値と意味は次のとおりです。

- 上限の表の `Theoretical Tensor Operations`: 1サイクルあたりに実行できる演算の数（24,576）
- `SM Frequency`: SMのクロック（2.14 GHz）
- 達成値の表の `Tensor Operations Per Cycle`: 1サイクルあたりの達成値（3,160.12）

1秒あたりの値にするには、1サイクルあたりの数に同じ表の `SM Frequency` を掛けます。上限はncuがベースクロックに固定して測った値で、次のとおりです。

$$P_{\text{peak}} = 24{,}576 \times 2.14 \text{ GHz} \approx 53 \text{ TFLOPS}$$

達成値の表の `Tensor Operations Per Cycle` に同じクロックを掛けると約6.8 TFLOPSで、7.2節の定常中央値から求めた行列積の性能（約6.7 TFLOPS）とほぼ同じ値です。これは、ncuの指標から求めた性能と時間の計測から求めた性能が合っていることを示しています。図7.6では水平の線を約53 TFLOPSの高さに引きます。

2つのカーネルの点を図7.6に示します。

![図7.6 GB10のRooflineの図と2つのカーネルの実測の点](images/07-profile-and-metrics/profile-and-metrics-roofline.png)

図7.6の2つの点は、2本の上限の線が交わる折れ曲がり（約190 FLOP/Byte）よりはるかに左にあり、コピーカーネルの実効帯域（約220 GB/s）の線の近くにあります。演算器の稼働率もベクトル加算で6.6%、行列積で13%と低いため、2つのカーネルはどちらも性能がメモリ帯域で制限されるメモリ律速です。行列積のタイルの大きさを変えてDRAMとの実転送量を減らした結果は、第8章で解説します。

## 参考文献

- [1] NVIDIA Corporation. "[Nsight Compute Kernel Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)". *Nsight Compute Documentation*. v2026.4.0, 2026.
- [2] Wen-mei W. Hwu, David B. Kirk, Izzat El Hajj. *Programming Massively Parallel Processors: A Hands-on Approach*, 5th Edition. Morgan Kaufmann, 2027.
- [3] NVIDIA Corporation. "[Execution Model](https://docs.nvidia.com/cuda/cutile-python/execution.html)" / "[Debugging](https://docs.nvidia.com/cuda/cutile-python/debugging.html)". *cuTile Python Documentation*.
- [4] NVIDIA Corporation. "[Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)". *Nsight Systems Documentation*. v2026.5, 2026.
- [5] NVIDIA Corporation. "[Developer Tools Overview](https://developer.nvidia.com/tools-overview)". *NVIDIA Developer*.
- [6] Samuel Williams, Andrew Waterman, David Patterson. "Roofline: An Insightful Visual Performance Model for Multicore Architectures". *Communications of the ACM*, 52(4), 2009.
