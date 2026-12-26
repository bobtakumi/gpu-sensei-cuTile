# 第5章 cuTile Pythonとは

本章では、本書の主役であるcuTile Pythonについて、以下のトピックを解説します。

- CUDA Tileのプログラミングモデル
- スレッド単位とタイル単位の書き方
- プログラマとコンパイラの分担
- 中間表現Tile IRとコンパイルの経路
- Triton・CuTe DSLとの比較

---

## 5.1 cuTile Pythonとは何か

**cuTile Python** はNVIDIAが提供する、GPUプログラミング用の言語です。

**CUDA Tile** では、データを一定の大きさで切り出した塊である「タイル」を単位として処理を記述します。CUDA Tileは、NVIDIAがGPUカーネルをできるだけ平易に記述できるよう新しく設計したプログラミングモデルです。個々のスレッドへの処理の割り当てはコンパイラが行います。

cuTile Pythonは、CUDA TileのプログラミングモデルをPythonから扱うための **DSL（Domain-Specific Language）** です。DSLは、書く対象を特定の領域の処理に限り、言語の機能もその処理を書くのに必要なものだけに絞った言語です。cuTile Pythonの場合、書く対象はGPUで配列をタイル単位で処理するカーネルです。PythonやC++のような汎用の言語より機能が限られるぶん、プログラマにとって習熟しやすいという特徴があります。cuTile Pythonでは、タイルをレジスタと共有メモリのどちらに置くかといった、性能を左右する判断をコンパイラが行うため、比較的簡単に良好なパフォーマンスが得られます。

なお、CUDA TileのプログラミングモデルはPythonだけのものではなく、C++ 向けの[CUDA Tile C++](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/) や、NVIDIAがCUDA Rustの一部として公開しているRust向けの[cutile-rs](https://github.com/NVIDIA/cuda-rust/tree/main/cutile-rs)（開発の初期段階）でも提供されています。

SIMTでは、プログラマは「1つのスレッドが、どのデータに対し何をするか」を記述していました。これに対し、cuTile Pythonでは、プログラマは配列をタイルにどう分割し、タイルに対してどのような処理を行うかを記述します。cuTile Pythonでは、タイルの処理を実行する単位を **[ブロック（block）](https://docs.nvidia.com/cuda/cutile-python/execution.html)** と呼び、これをグリッドに並べて起動します。プログラマが指定するのはタイルの大きさです。スレッドの数はコンパイラが決め、タイルの演算はブロックのスレッドが分担して並列に実行します。

ここで、第4章で読んだCUDA C++ のベクトル加算カーネルと、同じ計算を行うcuTile Pythonのカーネルを見比べてみましょう。

```cpp:chapters/part1/04-gpu-overview/code/vecadd_cuda.py
__global__ void vecadd_kernel(float *a, float *b, float *out, int n) {
    // a, b: 入力の配列、out: 出力の配列。どれも要素数nのFP32の1次元配列
    // 担当する要素のインデックスを計算する
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // 境界チェック: 要素数nに収まるスレッドだけが計算する
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}
```

```python:chapters/part2/06-cutile-first-step/code/vecadd_tile.py
import cuda.tile as ct

@ct.kernel
def vector_add(vector_a, vector_b, vector_out, TILE_SIZE: ct.Constant[int]):
    # vector_a・vector_b: 1次元の同じ長さのFP32入力配列
    # vector_out: 1次元の同じ長さのFP32出力配列
    # TILE_SIZE: 1タイルあたりの要素数

    # 担当するタイルの番号を取得
    tile_idx = ct.bid(0)

    # 要素の位置ではなく「tile_idx番目のタイル」を読み込む
    a_tile = ct.load(vector_a, index=(tile_idx,), shape=(TILE_SIZE,))
    b_tile = ct.load(vector_b, index=(tile_idx,), shape=(TILE_SIZE,))

    # タイルどうしの演算（要素ごとの加算）
    out_tile = a_tile + b_tile

    # 計算結果のタイルをグローバルメモリへ書き戻す
    ct.store(vector_out, index=(tile_idx,), tile=out_tile)
```

このカーネルで使っている主なAPIと引数の意味は次のとおりです。

- `@ct.kernel` : この関数をPythonのインタプリタで実行するのではなく、cuTileのコンパイラにGPU向けにコンパイルさせるデコレータ
- `ct.bid()` : ブロックの番号を返す関数（引数 `0` はグリッドの0番の軸を指す）
- `TILE_SIZE` : プログラマが指定するタイルの大きさ（`ct.Constant[int]` はコンパイル時に値が決まる定数であることを示す型注釈）

どちらのコードも、メモリからデータを読み込み、加算を行い、結果を書き戻すという3段階の流れは共通しています。しかし、処理を記述する単位が大きく異なります。SIMTの実装では1スレッドが1要素を足しますが、cuTile Pythonの実装ではブロックがタイルどうしを足します。スレッドごとの通し番号の計算や境界チェックのコードがどこにも現れない点に注目してください。

## 5.2 コンパイラの役割とTile IR

SIMTとcuTile Pythonのカーネルの書き方を観点ごとに比べると、次の表のとおりです。

| 観点 | SIMT（第4章のCUDA C++） | cuTile Python |
|---|---|---|
| 処理を記述する単位 | 1スレッドが要素1つ | ブロックがタイル1枚 |
| 指定する大きさとスレッドの数 | ブロックサイズをプログラマが指定する | タイルのshape（`TILE_SIZE`）をプログラマが指定し、スレッドの数はコンパイラが決める |
| グリッドの大きさ | プログラマがスレッドブロックの数で指定する | プログラマがブロックの数で指定する |
| 読み書きする位置 | プログラマが要素のインデックスを計算する | タイルの番号をプログラマが渡し、要素の位置はコンパイラが計算する |
| 演算 | 要素1つどうし（`a[i] + b[i]`） | タイルどうし（`a_tile + b_tile`） |
| 配列の端の扱い | プログラマが境界チェックの `if` で飛ばす | `ct.load` と `ct.store` が処理する |
| 共有メモリの使い方とスレッドブロック内の同期 | プログラマが書く | コンパイラが担い、プログラマは書かない |

cuTile Pythonは、コンパイル経路も従来のCUDA C++ とは異なります。CUDA C++ とcuTile Pythonのコンパイル経路を図5.1に示します。

![図5.1 CUDA C++ とcuTile Pythonのコンパイル経路のイメージ](images/05-cutile-intro/cutile-intro-compile-path.png)

従来のCUDA C++ では、ソースコードはスレッド単位の仮想命令セットである **PTX（Parallel Thread Execution）** という**中間表現（IR: Intermediate Representation）** に変換されます。このPTXは、ドライバが実行の直前にそのGPU向けの機械語を作る **JITコンパイル（Just-In-Timeコンパイル）** などによって、GPUの機械語である**SASS**へとコンパイルされます。PTXは本来、GPUの世代を超えた互換性を支える仕組みです。一方、第3章で見たTensor Coreの性能を引き出すための新しい世代の命令は、特定のCCでだけ使える形でPTXに加わり、この互換性の一部が崩れました。

NVIDIAが **Tile IR** という新しい中間表現を設計したのには、この互換性の崩れも要因になっていると考えられます。テックブログ[1]は、CUDA TileがTensor Coreの扱いを抽象化し、現在と将来のTensor Coreで同じコードが動くようにするとしています。Tile IRはタイルを単位として扱う中間表現で、PTXの内部や下層に組み込まれるものではなく、PTXと並ぶもう1つの仮想命令セットです。cuTile Pythonは、カーネルを初めて起動するときにコードをTile IRに変換し、専用コンパイラのtileirasがこのTile IRを手元のGPU向けのSASSへコンパイルします。

Tile IRがCCごとの命令の違いを抽象化し、tileirasがそのGPU向けの命令を選ぶため、cuTile Pythonが対応しているGPUであれば、プログラマがCCごとの命令の違いに合わせてコードを書き分ける必要はありません。

タイルプログラミングは、従来のSIMTを完全に置き換えるものではないとされています[2]。汎用のSIMTと併存し、処理の性質に応じて使い分けます。

## 5.3 タイルで記述する他の言語

タイルを扱う言語には、cuTile Pythonのほかに、OpenAIの[Triton](https://openai.com/index/triton/)とNVIDIAの[CuTe DSL](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_introduction.html)があります。TritonとcuTile Pythonは、グリッドに並べる単位1つで出力のタイル1枚を計算し、その単位をタイルの枚数だけ並べて起動する、という書き方が共通しています。この単位を、cuTile Pythonはブロック、Tritonはprogramと呼びます。一方、CuTe DSLはタイルを扱いますが、カーネルはCUDA C++ と同じくスレッド単位で書きます。

こうした複数の言語があるなか、本書がcuTile Pythonを選んだ理由は以下の二つです。

- Pythonで書けて学習障壁が低い
- NVIDIA自身が提供しているDSLであること

## 参考文献

図の作成で参照した資料を含みます。

- [1] Jonathan Bentz, Tony Scudiero. "[Focus on Your Algorithm—NVIDIA CUDA Tile Handles the Hardware](https://developer.nvidia.com/blog/focus-on-your-algorithm-nvidia-cuda-tile-handles-the-hardware/)". *NVIDIA Technical Blog*, 2025.
- [2] NVIDIA Corporation. "[Tile Programming in CUDA](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)". *CUDA Programming Guide*, v13.4.2, 2026.
