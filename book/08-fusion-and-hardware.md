# 第8章 ハードウェア制約とパフォーマンス改善

本章では、GB10のメモリに関するハードウェアの制約を解説しつつ、その制約を意識してカーネルを速くする例を実測とともに示します。本章では以下のトピックを解説します。

- GB10のSM内のメモリ
- 本章で体験するパフォーマンス改善の流れ
- Softmax
- カーネルの融合とSoftmaxへの適用
- 融合の効果を測る
- タイリング
- レジスタに収まらなくなる場合

---

## 8.1 GB10のSM内のメモリ

第7章で見たとおり、GB10のベクトル加算と行列積の性能はDRAMのメモリ帯域で制限されており、速くするにはDRAMとの読み書きを減らす必要があります。SMの中にあるレジスタと共有メモリは、容量が小さい代わりにDRAMより帯域が高く、遅延も短いメモリです。

| メモリ   | GB10での大きさ                   |
| ----- | --------------------------- |
| 共有メモリ | 1 SMあたり100 KB               |
| レジスタ  | 1 SMあたり65,536本（1 SMあたり約262 KB） |

レジスタ1本は32ビットで、1つのスレッドが使えるレジスタは255本までです。第7章の行列積でも、1スレッドにこの上限まで割り当てられています（8.7節）。

cuTile Pythonの配列はグローバルメモリ（実体はDRAM）に置かれます。タイルをどこに置くかはコンパイラが決め、置き場にはSMのレジスタや共有メモリが使われます。

## 8.2 本章で体験するパフォーマンス改善の流れ

DRAMとの読み書きを減らす基本の方針は、8.1節のレジスタと共有メモリにデータを置くことです。

DRAMとの読み書きを減らす方法は2つあります。1つ目は、複数のカーネルをまたぐ中間結果をSMの中に置いたまま次の演算へ渡す方法です。題材にはSoftmax（8.3節）を使います。Softmaxの計算を1つのカーネルにまとめることで中間結果のDRAMへの書き出しと読み直しを省き、その効果を測ります。

2つ目は、1つのカーネルの中でグローバルメモリから読み込んだデータをSM内のメモリに置き、複数の計算で何度も再利用する方法です。第6章の行列積を例に、タイルを単位としてデータを再利用する考え方を整理します。

ただし、SMの中のメモリには8.1節の上限があり、行列積のタイルを大きくしすぎると1スレッドのレジスタに収まらなくなり、かえって遅くなります。

## 8.3 Softmax

LLMの推論では、Attentionがトークンどうしのスコアを確率に直す計算と、最後に語彙ごとの値を確率に直して次のトークンを選ぶ計算にSoftmaxが使われます。**Softmax**は、行ごとの値を確率に変える計算です。Softmaxの計算式は次のとおりです。$x$ は行列の1行、$j$ と $l$ はその行の中の列の番号です。

$$ \mathrm{softmax}(x)_j = \frac{\exp(x_j)}{\sum_l \exp(x_l)} $$

実際の計算では、指数を計算する前に行の最大値を引きます。最大値を引くのは指数関数の計算値が無限大へ発散する**オーバーフロー**を防ぐ、数値的な安定性のための処置です。行の全要素から同じ最大値 $m$ を引くと、分子と分母のどちらにも同じ $\exp(-m)$ が掛かるので、確率の値は変わりません。

最大値 $m$ を引いた計算式は、次のとおりです。

$$ \mathrm{softmax}(x)_j = \frac{\exp(x_j - m)}{\sum_l \exp(x_l - m)}, \quad m = \max_l x_l \tag{8.1} $$

Softmaxは、以下の手順から構成されています。

1. 行ごとの最大値を求める
2. 行の全要素から上記の最大値を引いて、その値の指数を計算する
3. 指数の和を求める
4. 和で行の全要素を割る

## 8.4 カーネルの融合とSoftmaxへの適用

Softmaxの手順を、最大値を求めるカーネル、指数を計算するカーネル、和を求めて割るカーネルの3つに分けて書くと、手順のあいだの中間結果（行ごとの最大値と指数の配列）をカーネルの境目でグローバルメモリへ書き出し、次のカーネルが読み直します。本章の入力は32,768行 × 4,096列のFP32の行列で、1枚が0.537 GBあり、GB10のL2キャッシュ（約25 MB）に収まらないので、この読み書きはDRAMまで及びます。カーネルが3つなので、カーネルの起動も3回になります。

複数のカーネルを1つのカーネルにまとめることを**融合（fusion）** と呼びます。演算を融合すると、中間結果をDRAMへ書き出さずにタイルのまま次の演算へ渡せるため、DRAMとの読み書きは入力を読む1回と出力を書く1回だけになります。また、カーネルの起動はカーネルごとにCPUから行うので、起動の回数も3回から1回に減ります。

本節の実装では、1行分を1枚のタイルとして読み出し、1行を1つのブロックで処理します。この実装は、1行の全要素が1枚のタイルの幅に収まる範囲で成り立ちます。

コードは `chapters/part2/08-fusion-and-hardware/code` ディレクトリの次の3つのファイルに置きます。

- `softmax_unfused_tile.py`: 融合を行わない実装
- `softmax_fused_tile.py`: 融合した実装
- `bench_softmax.py`: 2つの実装の結果を `torch.softmax` と突き合わせ、2つの実装の所要時間を測るスクリプト

融合なしの実装での処理とデータの流れを図8.1に示します。

```mermaid
%%{init: {"fontSize": 22, "themeVariables": {"noteBkgColor": "#80808038", "noteBorderColor": "#888888", "noteTextColor": "#222222"}, "sequence": {"mirrorActors": false, "actorMargin": 16, "width": 225, "height": 58, "boxMargin": 10, "wrapPadding": 6, "noteMargin": 12, "messageMargin": 24}}}%%
sequenceDiagram
    participant C as 呼び出し側
    box transparent 融合なし
        participant K1 as row_max_kernel
        participant K2 as exp_sub_kernel
        participant K3 as sum_and_div_kernel
    end
    box transparent グローバルメモリ
        participant X as X
        participant MV as X_row_max
        participant EX as X_exp
        participant O as Out
    end
    Note over C,O: unfused_softmax(X)
    C->>K1: 起動<br>行の最大値
    X-->>+K1: 読む
    K1->>-MV: 書く
    C->>K2: 起動<br>最大値を引いて指数
    X-->>+K2: 読む
    MV-->>K2: 読む
    K2->>-EX: 書く
    C->>K3: 起動<br>総和で割る
    EX-->>+K3: 読む
    K3->>-O: 書く
```

図8.1 融合なしの実装が起動する3つのカーネルとグローバルメモリの読み書き

融合した実装は、1つのカーネルで入力を読み、出力を書きます（図8.2）。

```mermaid
%%{init: {"fontSize": 22, "themeVariables": {"noteBkgColor": "#80808038", "noteBorderColor": "#888888", "noteTextColor": "#222222"}, "sequence": {"mirrorActors": false, "actorMargin": 16, "width": 225, "height": 58, "boxMargin": 10, "wrapPadding": 6, "noteMargin": 12, "messageMargin": 24}}}%%
sequenceDiagram
    participant C as 呼び出し側
    box transparent 融合あり
        participant KF as fused_softmax_kernel
    end
    box transparent グローバルメモリ
        participant X as X
        participant O as Out
    end
    Note over C,O: fused_softmax(X)
    C->>KF: 起動<br>Softmaxの全手順
    X-->>+KF: 読む
    KF->>-O: 書く
```

図8.2 融合した実装が起動する1つのカーネルとグローバルメモリの読み書き

32,768行 × 4,096列のFP32の入力で、入力と同じ大きさの配列1枚ぶんの読み出しか書き込みを1回として、DRAMとの読み書きの回数を数えます。図8.1の読み書きの矢印は、読む4回と書く3回の7本です。このうち、行ごとの最大値 `X_row_max` は行数 × 1 の大きさで入力の列数分の1なので除き、融合なしの実装で数える回数は次のとおりです。

- 読み出し3回: `row_max_kernel` が読む `X`、`exp_sub_kernel` が読む `X`、`sum_and_div_kernel` が読む `X_exp`
- 書き込み2回: `exp_sub_kernel` が書く `X_exp`、`sum_and_div_kernel` が書く `Out`

合計で5回です。図8.2のとおり、融合した実装は入力 `X` の読み出し1回と出力 `Out` の書き込み1回の計2回です。この回数に配列1枚の大きさ（0.537 GB）を掛けた値が、第7章のDRAMへのリクエスト量です。

融合を行わない実装のホスト側の関数 `unfused_softmax` では、以下のように3つのカーネルを順に起動します。

```python:chapters/part2/08-fusion-and-hardware/code/softmax_unfused_tile.py
def unfused_softmax(X):
    """3つのカーネルを順に起動し、行ごとにSoftmaxを計算した配列を返す。

    X: 入力行列、shapeは [M, N]（Mは行数、Nは列数かつ2のべき乗）
    戻り値: Xと同じshape・dtypeの配列
    """
    M, N = X.shape
    stream = torch.cuda.current_stream()
    # 1行を1ブロックで処理するので、グリッドは行数ぶん（3カーネル共通）
    grid = (M,)

    # 中間結果（行ごとの最大値と指数）と出力の置き場
    X_row_max = torch.empty((M, 1), dtype=X.dtype, device="cuda")
    X_exp = torch.empty_like(X)
    Out = torch.empty_like(X)

    # 3つのカーネルを同じstreamに順に起動する
    # 前のカーネルが書き終えてから次のカーネルが読む
    # row_max_kernel()の引数
    row_max_args = (X, X_row_max, N)
    ct.launch(stream, grid, row_max_kernel, row_max_args)
    # exp_sub_kernel()の引数
    exp_sub_args = (X, X_row_max, X_exp, N)
    ct.launch(stream, grid, exp_sub_kernel, exp_sub_args)
    # sum_and_div_kernel()の引数
    sum_and_div_args = (X_exp, Out, N)
    ct.launch(stream, grid, sum_and_div_kernel, sum_and_div_args)
    return Out
```

融合した実装では以下のように1つのカーネル内で全計算を完結させます。

```python:chapters/part2/08-fusion-and-hardware/code/softmax_fused_tile.py
@ct.kernel
def fused_softmax_kernel(X, Out, N: ct.Constant[int]):
    # 8.4-1 融合した実装: 1行を1枚のタイルで読み、Softmaxを計算してOutへ書く
    # X・Out: 2次元の入出力行列、shapeは [M, 列数]
    # N: タイルの幅（列数以上の2のべき乗）

    # このブロックが処理する行の番号
    row_idx = ct.bid(0)

    # 1行を [1, N] のタイル1枚で読むため、列の方向のタイル番号は0にする
    # 列数より広い幅Nが渡されたとき、配列の端からはみ出した分は−∞で埋める
    # exp(-∞) は0なので、埋め値は行の最大値にも指数の総和にも影響しない
    row = ct.load(
        X, index=(row_idx, 0), shape=(1, N),
        padding_mode=ct.PaddingMode.NEG_INF
    )

    # 丸め誤差を抑えるため、入力の型によらず最大値から割り算までFP32で計算する
    row_fp32 = row.astype(ct.float32)

    # 列の軸（axis=-1）で最大値を求め、keepdims=Trueで [1, 1] を保つ
    row_max = ct.max(row_fp32, axis=-1, keepdims=True)
    # 式 (8.1) の分子: 最大値を各要素から引いて指数を取る
    exp_shifted = ct.exp(row_fp32 - row_max)

    # 式 (8.1) の分母: 行ごとの指数の総和を求める
    row_sum = ct.sum(exp_shifted, axis=-1, keepdims=True)
    # 分子をその行の総和で割って正規化する
    output_tile = exp_shifted / row_sum

    # FP32で計算した結果を出力配列Outの型に戻して書き込む
    # ct.storeはFP32より狭い型の配列へ暗黙に変換せずコンパイルで止まる
    ct.store(Out, index=(row_idx, 0), tile=output_tile.astype(Out.dtype))
```

数式の各項とカーネルの変数は以下のように対応しています。

- $m$: `row_max`
- $\exp(x_j - m)$: `ct.exp` で要素ごとに指数関数を取った `exp_shifted`
- 分母の総和: `row_sum`
- 割り算の結果: `output_tile`

指定した軸に沿ってタイルを集約し、1行から1つの値を計算する操作を**縮約（reduction）** と呼びます。Softmaxでは、行ごとの最大値と指数の総和を求める計算が縮約にあたります。

融合した実装のカーネルは `ct.max(..., axis=-1, keepdims=True)` で行の最大値を、`ct.sum(..., axis=-1, keepdims=True)` で行の総和を求めます。いずれも縮約であり、`axis=-1` はタイルの最後の軸を指します。`[1, N]` のタイルでは列の方向に1行を集約します。

`keepdims=True` を指定すると、縮約の結果のタイルは軸の数を保った `[1, 1]` のshapeになります。最大値を引く減算と総和で割る除算では、cuTileがこの `[1, 1]` のタイルを行の長さぶん自動で引き伸ばし、`[1, N]` のタイルの各要素と演算します。

タイルの幅は2のべき乗に限られます（第6章）。列数が2のべき乗でないときは、呼び出し側が列数以上の2のべき乗をタイルの幅 `N` として渡し、はみ出した分は負の無限大で埋めて読みます（`padding_mode=ct.PaddingMode.NEG_INF`）。本章の呼び出し側 `fused_softmax` は列数（4,096）をそのまま `N` として渡し、4,096は2のべき乗なので埋める要素はありません。

入力の型によらずFP32へ変換して計算し、出力の型へ戻して書く形にしてあるのは、第12章で入力も出力もbfloat16の配列でこのカーネルを使うためです。

:::details chapters/part2/08-fusion-and-hardware/code/softmax_unfused_tile.py
```python:chapters/part2/08-fusion-and-hardware/code/softmax_unfused_tile.py
"""融合なしの実装のSoftmax。3つのカーネルを順に起動する。"""

import cuda.tile as ct
import torch

@ct.kernel
def row_max_kernel(X, X_row_max, N: ct.Constant[int]):
    # 融合なしの実装の1つ目: 行の最大値を求め、X_row_maxへ書く
    # X: 入力行列、shapeは [M, N]
    # X_row_max: 各行の最大値、shapeは [M, 1]
    # N: タイルの幅（列数と同じ2のべき乗）
    # このブロックが処理する行の番号
    row_idx = ct.bid(0)
    # 1行を [1, N] のタイル1枚で読むため、列の方向のタイル番号は0にする
    row = ct.load(X, index=(row_idx, 0), shape=(1, N))
    row_max = ct.max(row, axis=-1, keepdims=True)
    ct.store(X_row_max, index=(row_idx, 0), tile=row_max)

@ct.kernel
def exp_sub_kernel(X, X_row_max, X_exp, N: ct.Constant[int]):
    # 融合なしの実装の2つ目: 最大値を引いた指数をX_expへ書く
    # X・X_exp: 入出力の行列、shapeは [M, N]
    # X_row_max: 各行の最大値、shapeは [M, 1]
    # N: タイルの幅（列数と同じ2のべき乗）
    row_idx = ct.bid(0)
    row = ct.load(X, index=(row_idx, 0), shape=(1, N))
    row_max = ct.load(X_row_max, index=(row_idx, 0), shape=(1, 1))
    exp_tile = ct.exp(row - row_max)
    ct.store(X_exp, index=(row_idx, 0), tile=exp_tile)

@ct.kernel
def sum_and_div_kernel(X_exp, Out, N: ct.Constant[int]):
    # 融合なしの実装の3つ目: X_expを行の総和で割ってOutへ書く
    # X_exp・Out: 入出力の行列、shapeは [M, N]
    # N: タイルの幅（列数と同じ2のべき乗）
    row_idx = ct.bid(0)
    exp_row = ct.load(X_exp, index=(row_idx, 0), shape=(1, N))
    row_sum = ct.sum(exp_row, axis=-1, keepdims=True)
    output_tile = exp_row / row_sum
    ct.store(Out, index=(row_idx, 0), tile=output_tile)

def unfused_softmax(X):
    """3つのカーネルを順に起動し、行ごとにSoftmaxを計算した配列を返す。

    X: 入力行列、shapeは [M, N]（Mは行数、Nは列数かつ2のべき乗）
    戻り値: Xと同じshape・dtypeの配列
    """
    M, N = X.shape
    stream = torch.cuda.current_stream()
    # 1行を1ブロックで処理するので、グリッドは行数ぶん（3カーネル共通）
    grid = (M,)

    # 中間結果（行ごとの最大値と指数）と出力の置き場
    X_row_max = torch.empty((M, 1), dtype=X.dtype, device="cuda")
    X_exp = torch.empty_like(X)
    Out = torch.empty_like(X)

    # 3つのカーネルを同じstreamに順に起動する
    # 前のカーネルが書き終えてから次のカーネルが読む
    # row_max_kernel()の引数
    row_max_args = (X, X_row_max, N)
    ct.launch(stream, grid, row_max_kernel, row_max_args)
    # exp_sub_kernel()の引数
    exp_sub_args = (X, X_row_max, X_exp, N)
    ct.launch(stream, grid, exp_sub_kernel, exp_sub_args)
    # sum_and_div_kernel()の引数
    sum_and_div_args = (X_exp, Out, N)
    ct.launch(stream, grid, sum_and_div_kernel, sum_and_div_args)
    return Out
```
:::

:::details chapters/part2/08-fusion-and-hardware/code/softmax_fused_tile.py
```python:chapters/part2/08-fusion-and-hardware/code/softmax_fused_tile.py
"""融合した実装のSoftmax。1つのカーネルでSoftmaxを計算する。"""

import cuda.tile as ct
import torch

@ct.kernel
def fused_softmax_kernel(X, Out, N: ct.Constant[int]):
    # 8.4-1 融合した実装: 1行を1枚のタイルで読み、Softmaxを計算してOutへ書く
    # X・Out: 2次元の入出力行列、shapeは [M, 列数]
    # N: タイルの幅（列数以上の2のべき乗）

    # このブロックが処理する行の番号
    row_idx = ct.bid(0)

    # 1行を [1, N] のタイル1枚で読むため、列の方向のタイル番号は0にする
    # 列数より広い幅Nが渡されたとき、配列の端からはみ出した分は−∞で埋める
    # exp(-∞) は0なので、埋め値は行の最大値にも指数の総和にも影響しない
    row = ct.load(
        X, index=(row_idx, 0), shape=(1, N),
        padding_mode=ct.PaddingMode.NEG_INF
    )

    # 丸め誤差を抑えるため、入力の型によらず最大値から割り算までFP32で計算する
    row_fp32 = row.astype(ct.float32)

    # 列の軸（axis=-1）で最大値を求め、keepdims=Trueで [1, 1] を保つ
    row_max = ct.max(row_fp32, axis=-1, keepdims=True)
    # 式 (8.1) の分子: 最大値を各要素から引いて指数を取る
    exp_shifted = ct.exp(row_fp32 - row_max)

    # 式 (8.1) の分母: 行ごとの指数の総和を求める
    row_sum = ct.sum(exp_shifted, axis=-1, keepdims=True)
    # 分子をその行の総和で割って正規化する
    output_tile = exp_shifted / row_sum

    # FP32で計算した結果を出力配列Outの型に戻して書き込む
    # ct.storeはFP32より狭い型の配列へ暗黙に変換せずコンパイルで止まる
    ct.store(Out, index=(row_idx, 0), tile=output_tile.astype(Out.dtype))

def fused_softmax(X):
    """1つのカーネルを起動し、行ごとにSoftmaxを計算した配列を返す。

    X: 入力行列、shapeは [M, N]（Mは行数、Nは列数かつ2のべき乗）
    戻り値: Xと同じshape・dtypeの配列
    """
    M, N = X.shape
    stream = torch.cuda.current_stream()
    # 1行を1つのブロックで処理するので、グリッドは行数ぶん
    grid = (M,)

    Out = torch.empty_like(X)
    # fused_softmax_kernel()の引数
    kernel_args = (X, Out, N)
    ct.launch(stream, grid, fused_softmax_kernel, kernel_args)
    return Out
```
:::

:::details chapters/part2/08-fusion-and-hardware/code/bench_softmax.py
```python:chapters/part2/08-fusion-and-hardware/code/bench_softmax.py
"""融合なしの実装と融合した実装のSoftmaxの結果をtorch.softmaxと突き合わせ、
所要時間を測る。"""

import statistics

import torch

# 本書の7.2節で作った計測の関数
from gpusensei.ch07.measure import measure_ms
# 本書の8.4節で作った融合なしの実装と融合した実装のSoftmax
from gpusensei.ch08.softmax_fused_tile import fused_softmax
from gpusensei.ch08.softmax_unfused_tile import unfused_softmax

# SoftmaxにかけるFP32の入力行列の行数と列数
# 行列1枚の大きさは0.537 GBになる
# GB10のL2キャッシュ（約25 MB）に収まらない大きさに設定する
NUM_ROWS = 32_768
NUM_COLS = 4_096

def main():
    X = torch.randn(NUM_ROWS, NUM_COLS, device="cuda")

    expected = torch.softmax(X, dim=-1)
    unfused_out = unfused_softmax(X)
    fused_out = fused_softmax(X)
    # 2つの実装とtorch.softmaxの差が許容誤差に収まるかを確かめる
    # 許容誤差はPyTorchのFP32の既定値（rtol=1.3e-6・atol=1e-5）を流用する
    # 収まらなければ、ずれた要素の数と最大の差を示す例外で止まる
    torch.testing.assert_close(unfused_out, expected)
    torch.testing.assert_close(fused_out, expected)
    print(
        f"入力 [{NUM_ROWS}x{NUM_COLS}]: "
        "融合なし・融合ありともtorch.softmaxと一致"
    )

    # 2つの実装の所要時間を測り、ウォームアップのあとに測った回の中央値を取る
    _, unfused_durations_ms = measure_ms(unfused_softmax, X)
    _, fused_durations_ms = measure_ms(fused_softmax, X)
    unfused_ms = statistics.median(unfused_durations_ms)
    fused_ms = statistics.median(fused_durations_ms)

    print(f"融合なし: {unfused_ms:.3f} ms")
    print(
        f"融合あり: {fused_ms:.3f} ms"
        f"（短縮比: {unfused_ms / fused_ms:.2f} 倍）"
    )

if __name__ == "__main__":
    main()
```
:::

## 8.5 融合の効果を測る

融合で読み書きの回数が5回から2回に減った分だけ速くなるかを、所要時間と第7章のコピーカーネルの実効帯域で確かめます。

スクリプトを実行して結果の確認と時間計測を行います。`chapters/part2/08-fusion-and-hardware/code` ディレクトリで以下を実行します。

```bash
cd ~/gpu-sensei-cuTile/chapters/part2/08-fusion-and-hardware/code
python bench_softmax.py
```

スクリプトは、2つの実装の出力をPyTorchの `torch.softmax` の結果と `torch.testing.assert_close` で突き合わせ、一致すれば `融合なし・融合ありともtorch.softmaxと一致` と表示します。

GB10で1回実行した出力は次のとおりです。

```
入力 [32768x4096]: 融合なし・融合ありともtorch.softmaxと一致
融合なし: 11.542 ms
融合あり: 4.569 ms（短縮比: 2.53 倍）
```

GB10で測った所要時間とDRAMへのリクエスト量を図8.3に示します。

![図8.3 融合なしと融合ありのSoftmaxの所要時間とDRAMへのリクエスト量](images/08-fusion-and-hardware/fusion-and-hardware-softmax-time.png)

図8.3の線は、第7章のコピーカーネルの実効帯域（約220 GB/s）でDRAMへのリクエスト量を読み書きした場合の所要時間で、線に乗る点はコピーカーネルと同じ実効帯域で読み書きしています。入力がL2キャッシュに収まらず各要素を1回ずつ運ぶため、DRAMへのリクエスト量をDRAMとの実転送量とみなしています。

図8.3では、2点がどちらもこの線の近くにあります。融合なしの所要時間は融合ありの2.5倍で、読み書きの回数の比（5回対2回）とほぼ同じなので、時間の差は読み書きの量の差で決まっています。

## 8.6 タイリング

1つのカーネルの中でも、グローバルメモリから読み込んだデータをSMの中に置いて再利用すれば、DRAMとの読み書きを減らせます。行列をタイルに分け、読み込んだタイルを複数の計算で再利用して、遅いメモリからの読み込みを減らす技法を**タイリング（tiling）** と呼びます[1]。タイリングはCPUでもキャッシュを使って行われてきた技法で、GPUではSM内の共有メモリをタイルの置き場に使います[1]。

タイリングを、1辺が8要素の正方行列$A$と$B$の積$C=AB$の例で解説します。$A$ の大きさを $M \times K$、$B$ の大きさを $K \times N$ とし、この例では $M = N = K = 8$ とします。

第4章のベクトル加算と同じく、1本のスレッドが $C$ の `(i, j)` 要素を計算するようにカーネルを書くと、各スレッドは $A$ の `i` 行と $B$ の `j` 列をグローバルメモリから読み込みます。この形を図8.4に示します。

![図8.4 タイリングをしない形（M = N = K = 8）](images/08-fusion-and-hardware/fusion-and-hardware-no-tiling.png)

$C$ の同じ行を計算する $N$ 本（8本）のスレッドがどれも $A$ の同じ行を読み込むので、$A$ の各要素はグローバルメモリから $N$ 回（8回）読み込まれます。$B$ の各要素も、$C$ の同じ列を計算する $M$ 本（8本）のスレッドに $M$ 回（8回）読み込まれます。1本のスレッドが出力の1要素を計算するように書いた行列積は、内積のループ1回で2 FLOPの演算に8バイトを読み込むので、演算強度は0.25 FLOP/Byteと低くなります[1]。

タイリングでは、$C$ を $T \times T$ のタイルに分割し、1つのスレッドブロックが $C$ のタイル1枚を計算します。$A$ と $B$ も $T \times T$ のタイルに分割し、$K$ の方向に1枚ずつ共有メモリへ読み込んで使います。$M = N = K = 8$、$T = 4$ の例を図8.5に示します。

![図8.5 Cのタイル1枚を計算するスレッドブロックと、共有メモリに読み込むAとBのタイル（M = N = K = 8、T = 4）](images/08-fusion-and-hardware/fusion-and-hardware-tiling.png)

1つのスレッドブロックは、$K$ の方向のタイルごとに $A$ と $B$ のタイルを共有メモリへ読み込み、同じブロック内の $T \times T$ 本（16本）のスレッドがそのタイルを使って積の和をレジスタの累積値に足し込みます。$K$ の方向のすべてのタイルを計算し終えたら、累積値を $C$ のタイルへ書き込みます。同じ大きさの行列を $T = 4$ のタイルに分割したときの読み込み回数を図8.6に示します。

![図8.6 タイリングをした形（M = N = K = 8、T = 4）](images/08-fusion-and-hardware/fusion-and-hardware-tiling-reads.png)

共有メモリに1回読み込んだ要素は、$C$ のタイルの同じ行（$B$ のタイルの要素なら同じ列）を計算する $T$ 本（4本）のスレッドで共有して使うため、グローバルメモリから読み込む回数はタイリングをしない形の $1/T$ になります[1]。$M = N = K = 8$、$T = 4$ の例では、$A$ の要素をグローバルメモリから読み込む回数が8回から2回に減ります。タイルを大きくするほど読み込む回数は減りますが、共有メモリはSM内の有限な資源（GB10では1 SMあたり100 KB、8.1節）であり、1つのブロックが多く使うほど、1つのSMに同時に常駐できるブロックの数が減ります（第4章）。

1要素の大きさを $b$ バイトとして、タイリングを行ったときの読み込みの量を一般式で表します。$C$ は各要素を1回書くだけで読み込みの量に比べて小さいため、ここでは無視します。

タイリングをしない形で読み込む量は、$A$ の $MK$ 要素を $N$ 回、$B$ の $KN$ 要素を $M$ 回読み込むため、$2MNK \times b$ バイトです。タイリングをすると読み込む量が $1/T$ になるので、タイリングをしたときの読み込みの量を $D$ と置くと次の式で表せます。

$$D = \frac{2MNK}{T} \times b \text{ (Byte)}$$

$D$ は、第7章のDRAMへのリクエスト量にあたります。行列積の演算は積和が $MNK$ 回で $2MNK$ FLOPなので、演算強度は次のとおりです。

$$I = \frac{2MNK}{D} = \frac{T}{b} \text{ (FLOP/Byte)}$$

FP32（$b = 4$）では、$T = 64$ なら演算強度は16 FLOP/Byteになり、タイリングをしない形の0.25 FLOP/Byteの64倍です。同じ演算量で、DRAMへのリクエスト量が64分の1になります。第6章の行列積（$M = N = K = 4{,}096$、$T = 64$）では、$D$ は約8.6 GBです。第7章の図7.6で同じ行列積の演算強度が約31 FLOP/Byteだったのは、分母にDRAMへのリクエスト量ではなく、L2キャッシュでヒットした分を除いたDRAMとの実転送量4.5 GBを使ったためです。

SIMTプログラミングではスレッドへの要素の割り当て・共有メモリの確保・同期もプログラマが書きますが、タイルプログラミング（第4章）ではタイルの大きさだけを指定し、この3つはコンパイラが行います。第6章の行列積で指定する `TILE_M` × `TILE_N` の出力タイルと、$K$ の方向のループで `ct.load` が読み込む $A$ と $B$ のタイルが、このタイリングのタイルにあたります。

## 8.7 レジスタに収まらなくなる場合

8.6節で見たとおり、行列積ではタイルを大きくしてSMの中に置くデータの量を増やすことで、同一の入力タイルを複数のブロックが重複して読み出す回数が減り、DRAMとの読み書きが減ります。

測定スクリプト `chapters/part2/08-fusion-and-hardware/code/matmul_tile_sweep.py` は、第6章の `chapters/part2/06-cutile-first-step/code/matmul_tile.py` の関数 `tile_matmul` を呼び出します。タイルの行数と列数を32、64、128、256と変更して測定します（`TILE_K` は32に固定）。入力は4,096 × 4,096のFP32の行列どうしで、カーネルは第6章と同じく、FP32の入力をTF32に変換してTensor Coreで計算します。参照として、cuBLAS（`torch.matmul`、`fp32_precision = "tf32"`）も同じ条件で測ります。

```python:chapters/part2/08-fusion-and-hardware/code/matmul_tile_sweep.py
def main():
    # ……（入力行列の作成と参照値の計算）
    # Cのタイルの行数と列数（TILE_M = TILE_N）を4通りに変える
    for tile_size in (32, 64, 128, 256):
        # 自作の行列積
        actual = tile_matmul(A, B, tile_m=tile_size, tile_n=tile_size)
        # ……（許容誤差の確認）
        # 自作の行列積の所要時間を測り、ウォームアップのあとに
        # 測った回の中央値を表示する
        _, tile_durations_ms = measure_ms(
            tile_matmul, A, B, tile_m=tile_size, tile_n=tile_size
        )
```

:::details chapters/part2/08-fusion-and-hardware/code/matmul_tile_sweep.py
```python:chapters/part2/08-fusion-and-hardware/code/matmul_tile_sweep.py
"""第6章の行列積を、Cのタイルの行数と列数を4通りに変えて測る。

結果をtorch.matmulの結果と突き合わせ、
所要時間をcuBLAS（NVIDIAの行列演算ライブラリ）と並べて表示する。"""

import statistics

import torch

# 本書の第6章で作った行列積を実行する関数
from gpusensei.ch06.matmul_tile import tile_matmul
# 本書の7.2節で作った計測の関数
from gpusensei.ch07.measure import measure_ms

# 行列の行数と列数（A・B・Cとも同じ。第6章の行列積に合わせた大きさ）
# 行列1枚は約67 MBで、GB10のL2キャッシュ（約25 MB）に収まらない
# 4,096は4通りのタイルの大きさ（32・64・128・256）で割り切れる
MAT_SIZE = 4_096

def main():
    # 入力の行列（FP32）
    A = torch.randn(MAT_SIZE, MAT_SIZE, device="cuda")
    B = torch.randn(MAT_SIZE, MAT_SIZE, device="cuda")

    # 以降のtorch.matmul（結果を突き合わせる参照と、比べるcuBLAS）に
    # TF32を使うことを許し、自作のカーネルと計算の精度を揃える
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    expected = torch.matmul(A, B)

    print(f"行列サイズ: {MAT_SIZE} x {MAT_SIZE} x {MAT_SIZE}")
    print("タイルごとの所要時間:")

    # Cのタイルの行数と列数（TILE_M = TILE_N）を4通りに変える
    for tile_size in (32, 64, 128, 256):
        # 自作の行列積
        actual = tile_matmul(A, B, tile_m=tile_size, tile_n=tile_size)
        # torch.matmulの結果との差が許容誤差に収まるかを確かめる
        # 許容誤差はPyTorchのFP32の既定値（rtol=1.3e-6・atol=1e-5）を流用する
        # 収まらなければ、ずれた要素の数と最大の差を示す例外で止まる
        torch.testing.assert_close(actual, expected)

        # 自作の行列積の所要時間を測り、ウォームアップのあとに
        # 測った回の中央値を表示する
        _, tile_durations_ms = measure_ms(
            tile_matmul, A, B, tile_m=tile_size, tile_n=tile_size
        )
        tile_median_ms = statistics.median(tile_durations_ms)
        print(
            f"  タイル {tile_size:3d} x {tile_size:3d}: "
            f"中央値 {tile_median_ms:.3f} ms"
        )

    # 比べる相手のcuBLAS（TF32）の所要時間を、
    # 自作の行列積と同じ計測関数（measure_ms）で測る
    _, cublas_durations_ms = measure_ms(torch.matmul, A, B)
    cublas_median_ms = statistics.median(cublas_durations_ms)
    print(f"  cuBLAS (TF32): 中央値 {cublas_median_ms:.3f} ms")
    # 4通りすべての照合を通ったあとで一致を表示する
    print("4通りのタイルともtorch.matmulと一致")

if __name__ == "__main__":
    main()
```
:::

タイルの行数と列数を順に変えて測るスクリプトを実行します。

```bash
python matmul_tile_sweep.py
```

GB10で1回実行したときの所要時間は次の表のとおりです。

| カーネル | タイル（行数 × 列数） | 所要時間 (ms) |
|---|---|---:|
| 自作の行列積 | 32 × 32 | 40 |
| 自作の行列積 | 64 × 64 | 20 |
| 自作の行列積 | 128 × 128 | 7.7 |
| 自作の行列積 | 256 × 256 | 65 |
| 参照: cuBLAS（NVIDIAのライブラリ・TF32） | — | 3.3 |

表のとおり、最速は128 × 128のタイルです。32から128までは、タイルが大きいほど速くなります。最大の256 × 256では最速の約8.5倍の時間がかかり、最小の32 × 32よりも遅くなりました。自作で最速の128 × 128のタイルは、参照のcuBLASの約2.3倍の時間でした。cuBLASは、NVIDIAが高度に最適化した既製のライブラリです。なお、4通りのタイルとも計算結果は `torch.matmul` と一致しました。

256 × 256のタイルだけで何が増えたかを確かめるため、タイルごとに1スレッドが使う資源の消費を調べます。使うものは次の3つです。

- GPUの機械語であるSASS（第5章）を収めたファイル: **cubin**
- cubinから、カーネルが使うレジスタの本数などの資源の使用量を表示するツール（NVIDIAの開発ツール一式であるCUDA Toolkitに入っている）: **`cuobjdump`**
- カーネルのコードから指定したGPU向けにcubinを書き出す、cuTile Pythonの関数: **`export_kernel`**（`cuda.tile.compilation.export_kernel`）

次のスクリプト `matmul_tile_once.py` で行列積を1回だけ起動するのは、あとでncuで測るときに、記録を行列積の1回に絞るためです。

```python:chapters/part2/08-fusion-and-hardware/code/matmul_tile_once.py
"""第6章の行列積を1回起動し、同じタイルの大きさのカーネルをcubinへ書き出す。"""

import sys

from cuda.tile.compilation import (
    CallingConvention, KernelSignature, export_kernel
)
import torch

# 本書の第6章で作った行列積のカーネルと実行する関数と、
# tile_matmulがカーネルに渡すK方向の幅
from gpusensei.ch06.matmul_tile import DEFAULT_TILE_K, matmul_kernel, tile_matmul

# 8.7-1 ncuに測らせる行列積を、タイルの行数と列数を指定して1回起動する

# Cのタイルの行数と列数（TILE_M = TILE_N）
# python matmul_tile_once.py 128 の128のように、スクリプト名のあとの数で指定する
tile_size = int(sys.argv[1])

# 行列の行数と列数（A・B・Cとも同じ。第6章の行列積と同じ4,096）
# 行列1枚は約67 MBで、GB10のL2キャッシュ（約25 MB）に収まらない
# 4,096は指定するタイルの大きさで割り切れる
MAT_SIZE = 4_096

# FP32の入力行列
# 乱数を作るカーネルをncuの記録に混ぜないため、CPUで作ってGPUへ移す
A = torch.randn(MAT_SIZE, MAT_SIZE).cuda()
B = torch.randn(MAT_SIZE, MAT_SIZE).cuda()

C = tile_matmul(A, B, tile_m=tile_size, tile_n=tile_size)
# カーネルの起動は完了を待たずに戻るので、カーネルが終わるまで待つ
torch.cuda.synchronize()
```

続けて、前のコードで起動した行列積と同じタイルの行数と列数で、カーネルをcubinファイルへ書き出します。書き出しには、カーネルを起動するときの引数の型と定数の組であるシグネチャと、カーネルへの引数の渡し方である呼び出し規約を `export_kernel` に渡します。

```python:chapters/part2/08-fusion-and-hardware/code/matmul_tile_once.py
# 8.7-2 cuobjdumpで読むcubinを書き出す

# matmul_kernel()の引数
kernel_args = (A, B, C, tile_size, tile_size, DEFAULT_TILE_K)
# tile_matmulのct.launchと同じ引数からシグネチャを作る
# 呼び出し規約は、cuTileのドキュメントが勧めるv2
signature = KernelSignature.from_kernel_args(
    matmul_kernel, kernel_args, CallingConvention.cutile_python_v2()
)
# gpu_codeはコンパイルする先のGPUの名前を指定する引数
# sm_121はGB10に対応するGPUの名前
# output_formatは書き出すファイルの形式で、ここではcubinを指定する
export_kernel(
    matmul_kernel, [signature], f"matmul_{tile_size}.cubin",
    gpu_code="sm_121", output_format="cubin"
)
```

書き出されたcubinを `cuobjdump -res-usage` に渡すと、資源の消費が表示されます。32 × 32のタイルでは次の2行を実行します。

```bash
python matmul_tile_once.py 32
cuobjdump -res-usage matmul_32.cubin
```

続けて、2行の32を64・128・256に替えて実行します。

`cuobjdump` の出力は、タイルごとに次のような行になります（256 × 256のタイルの例）。

```
  REG:255 STACK:2872 SHARED:87324 LOCAL:0 CONSTANT[0]:1408 TEXTURE:0 SURFACE:0 SAMPLER:0
```

出力の欄のうち、この節で読むものは次の2つです。

- `REG`: スレッドあたりのレジスタの本数
- `STACK`: スレッドあたりのスタックフレームのバイト数

1スレッドが使えるレジスタの本数（255本）に収まらなくなった値を、コンパイラがローカルメモリへ移すことを**レジスタ退避（register spill）** と呼びます。ローカルメモリはグローバルメモリと同じDRAMの領域に置かれ（第4章）、レジスタ退避が起きるとローカルメモリとの読み書きが増えます。**スタックフレーム**は、スレッドごとにローカルメモリ上に確保されるスタックの領域です。この行列積は関数の中に配列を持たないので、`STACK` が0でなければ、レジスタ退避が起きていると判断します。レジスタ退避が起きても、この行列積では `cuobjdump` の `LOCAL` の欄は0のままです。1スレッドに割り当てられたレジスタは、4通りのタイルのすべてで上限の255本でした（`REG:255`）。レジスタの本数では4通りのタイルの違いを見分けられないため、`STACK` と、次に測るローカルメモリの読み書きで比べます。

DRAMとの実転送量とローカルメモリの読み書きは、ncuで測ります。ncuの指標である「ローカルメモリを読んだバイト」と「ローカルメモリに書いたバイト」の和を、本書では**ローカルメモリの読み書き**と呼びます。この節で使うセクションのファイルは `code/sections/BookValues.section` です。

`BookValues.section` で指定する指標は次の表のとおりです。

| 表示名 | 指標の名前 |
| --- | --- |
| L2のミスのセクタ | `lts__t_sectors_lookup_miss.sum` |
| ローカルメモリを読んだバイト | `l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum` |
| ローカルメモリに書いたバイト | `l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum` |
| メモリの読み込みを待つワープ（発行1回あたり） | `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio` |

章の `code` ディレクトリで、32 × 32のタイルを指定して次を実行します。

```bash
ncu --section-folder sections --section BookValues \
  python matmul_tile_once.py 32
```

続けて、最後の32を64・128・256に替えて実行します。

:::details ncuの出力（256 × 256のタイル）
```
matmul_kernel(…, ConstantConstraint(value=256), …) […]
Section: 本文で確かめる値
-------------------------------  -----------  ------------
Metric Name                      Metric Unit  Metric Value
-------------------------------  -----------  ------------
ローカルメモリを読んだバイト           Gbyte         17.37
ローカルメモリに書いたバイト           Gbyte         13.69
L2のミスのセクタ                      sector     224497114
メモリの読み込みを待つワープ
（発行1回あたり）                       inst         56.07
-------------------------------  -----------  ------------
```
:::

タイルごとの所要時間とDRAMとの実転送量を図8.7に示します。

![図8.7 行列積のタイルの大きさごとの所要時間とDRAMとの実転送量](images/08-fusion-and-hardware/fusion-and-hardware-matmul-tile-sweep.png)

図8.7の原点を通る線は、図8.3と同じくコピーカーネルの実効帯域で読み書きした場合の所要時間で、点に添えた値は `STACK` とローカルメモリの読み書きです。横軸のDRAMとの実転送量は、第7章と同じくL2のミスのセクタに32バイトを掛けた値です。ただし256 × 256のタイルでは、L2キャッシュでミスした分がすべてDRAMまで届いたかは、この指標からは分かりません。

32 × 32から128 × 128の3点は原点を通る線に乗っており、タイルを32 × 32から128 × 128へ大きくすると所要時間とDRAMとの実転送量がどちらも5〜6分の1になるため、DRAMとの読み書きが減った分だけ速くなっています。

256 × 256の点だけは、線の約2倍の高さにあります。1スレッドのレジスタに収まらない値が増えてレジスタ退避が起き、`STACK` は2,872バイト、ローカルメモリの読み書きは31 GBになります。退避した値の読み戻しを待つため、ncuの「メモリの読み込みを待つワープ」の値が128 × 128の20倍を超え、そのあいだ演算器が止まるので遅くなります。なお、128 × 128でも `STACK` が8バイトのレジスタ退避がわずかに起きますが、4通りの中で最速のままです。

最速になるタイルの大きさはハードウェアの世代で変わりうるため、実際の環境でタイルの行数と列数を順に変えて測り、最速のタイルを探して使います。

## 参考文献

- [1] Wen-mei W. Hwu, David B. Kirk, Izzat El Hajj. *Programming Massively Parallel Processors: A Hands-on Approach*, 5th Edition. Morgan Kaufmann, 2027.
