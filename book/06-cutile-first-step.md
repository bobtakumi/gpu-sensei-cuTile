# 第6章 ベクトル加算と行列積

本章では、ベクトル加算と行列積をcuTile Pythonのカーネルで書き、PyTorchの計算結果と突き合わせて正しさを確かめます。本章では以下のトピックを解説します。

- 動作要件の確認と環境の準備
- ベクトル加算のカーネルと起動
- タイルの大きさに関する制限
- 行列積のカーネルとTF32
- PyTorchの計算結果との突き合わせ

---

## 6.1 cuTile Pythonでカーネルを書いてみる

### 6.1.1 環境の準備

cuTile Pythonを動かすには、執筆時点ではCompute Capability（CC）が8.xから12.xで、NVIDIAドライバのバージョンが580以上である必要があります[1]。CC 7.x以前のGPU（TuringやVolta以前の世代）では動作対象外です。ドライバのバージョンは第3章で `nvidia-smi` を実行してDriver Versionの欄で確かめました。CCは第3章で `check_gpu.py` を実行したときの出力の `compute cap` の行の値（GB10では12.1）です。

cuTile Pythonのパッケージ名は `cuda-tile` です。cuTile Pythonを入れる仮想環境には、第3章で作った `.gpu-ai` を使います。コンテナを起動した時点で `.gpu-ai` が有効になっているので、`uv` を使い次のコマンドでcuTile Pythonを入れます。

```bash
cd ~/gpu-sensei-cuTile
uv pip install "cuda-tile[tileiras]"
```

`"cuda-tile[tileiras]"` の角括弧で `tileiras` を指定すると、cuTile Python専用のコンパイラtileirasと、コンパイルに必要なCUDAのライブラリも仮想環境に入ります。

### 6.1.2 ベクトル加算のカーネルと起動

それでは、cuTile Pythonでカーネルを書いてみましょう。ここでは、第4章でCUDA C++での実装を見た、ベクトル加算を題材にします。

`vecadd_tile.py` の先頭では、ライブラリをimportし、タイルの大きさの既定値 `DEFAULT_TILE_SIZE` を定義します。

```python:chapters/part2/06-cutile-first-step/code/vecadd_tile.py
import argparse
import cuda.tile as ct
import torch

# タイルの大きさの既定値（1タイルあたりの要素数・2のべき乗）
DEFAULT_TILE_SIZE = 256
```

2つの入力配列をタイルごとに足して出力配列に書き戻すカーネル `vector_add` は、次のようになります。コメントの頭の「6.1-1」のような番号は、節の番号とその節の中の連番です。

```python:chapters/part2/06-cutile-first-step/code/vecadd_tile.py
@ct.kernel
def vector_add(vector_a, vector_b, vector_out, TILE_SIZE: ct.Constant[int]):
    # 6.1-1 ベクトル加算のカーネル: 担当するタイルを読み、足して書き戻す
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

カーネルで使っている引数と関数の意味は次のとおりです。

- `ct.load` の `shape` : 配列を区切るタイルの大きさ
- `index` : 軸ごとのタイルの番号を並べたタプル
- `ct.store` の `index` : `ct.load` と同じ、軸ごとのタイルの番号を並べたタプル
- `ct.store` の `tile` : 書き戻すタイル
- `ct.Constant[int]` : この引数をコンパイル時に値の決まる定数として扱う、`TILE_SIZE` の型注釈

1次元のこのカーネルでは、`index` は要素1つの `(tile_idx,)` になります。タイルの大きさが256のとき、`index=(0,)` は0番目のタイル（要素0〜255）、`index=(1,)` は1番目のタイル（要素256〜511）です。`ct.store` が書き戻す大きさは `tile` に渡したタイルの大きさで決まるため、`ct.store` には `shape` を渡しません。

カーネルを書いただけではGPUで計算は始まりません。ホスト（CPU）側の関数 `vecadd` は、グリッドの大きさを決めてカーネルを起動します。

```python:chapters/part2/06-cutile-first-step/code/vecadd_tile.py
def vecadd(vector_a, vector_b, tile_size=DEFAULT_TILE_SIZE):
    """vector_aとvector_bを要素ごとに足した配列を返す。

    vector_a・vector_b: 1次元の同じ長さのFP32配列
    tile_size: 1タイルあたりの要素数（2のべき乗）
    戻り値: vector_aと同じshape・dtypeの配列
    """
    # 6.1-2 ベクトル加算の起動: グリッドを決めてカーネルを起動する
    vector_out = torch.empty_like(vector_a)
    # ブロックの数: 要素数をタイルの大きさで割って切り上げる
    num_tiles = ct.cdiv(vector_a.numel(), tile_size)
    grid = (num_tiles,)
    # vector_add()の引数
    kernel_args = (vector_a, vector_b, vector_out, tile_size)

    ct.launch(torch.cuda.current_stream(), grid, vector_add, kernel_args)
    return vector_out
```

カーネルの起動に使っている関数と変数の意味は次のとおりです。

- `ct.cdiv` : 切り上げの割り算
- `torch.empty_like` : 引数と同じshapeとdtypeの配列を、中身を初期化せずに確保する関数
- `grid` : 軸ごとのブロックの数を並べたタプル（ここでは1軸なので `(num_tiles,)`）

`ct.launch` に、実行対象のCUDAストリーム、`grid`、カーネル関数、引数のタプルをこの順に渡すと、カーネルが起動します。`grid` に渡す値はタプルに限定され、第4章の `LaunchConfig` のように整数1つでの指定は受け付けません。`ct.launch` はカーネルの完了を待たずに戻ります。ただし、渡している `torch.cuda.current_stream()` はPyTorchの演算と同じストリームです。同じストリームの処理は投入した順に実行されます。そのため、`vecadd` が返した `vector_out` をこのあと読むPyTorchの演算は `vector_add` カーネルの終了後に実行され、関数の中で完了を待つ必要はありません。

`vecadd_tile.py` の全文は次のとおりです。`main` 関数では、要素数を `--num-elements`、タイルの大きさを `--tile-size` オプションで指定します。

:::details chapters/part2/06-cutile-first-step/code/vecadd_tile.py
```python:chapters/part2/06-cutile-first-step/code/vecadd_tile.py
"""ベクトル加算のカーネルと、グリッドを決めて起動する関数。"""

import argparse
import cuda.tile as ct
import torch

# タイルの大きさの既定値（1タイルあたりの要素数・2のべき乗）
DEFAULT_TILE_SIZE = 256

@ct.kernel
def vector_add(vector_a, vector_b, vector_out, TILE_SIZE: ct.Constant[int]):
    # 6.1-1 ベクトル加算のカーネル: 担当するタイルを読み、足して書き戻す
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

def vecadd(vector_a, vector_b, tile_size=DEFAULT_TILE_SIZE):
    """vector_aとvector_bを要素ごとに足した配列を返す。

    vector_a・vector_b: 1次元の同じ長さのFP32配列
    tile_size: 1タイルあたりの要素数（2のべき乗）
    戻り値: vector_aと同じshape・dtypeの配列
    """
    # 6.1-2 ベクトル加算の起動: グリッドを決めてカーネルを起動する
    vector_out = torch.empty_like(vector_a)
    # ブロックの数: 要素数をタイルの大きさで割って切り上げる
    num_tiles = ct.cdiv(vector_a.numel(), tile_size)
    grid = (num_tiles,)
    # vector_add()の引数
    kernel_args = (vector_a, vector_b, vector_out, tile_size)

    ct.launch(torch.cuda.current_stream(), grid, vector_add, kernel_args)
    return vector_out

def main():
    parser = argparse.ArgumentParser()
    # 配列の要素数の既定値は2の20乗（1,048,576）
    parser.add_argument("--num-elements", type=int, default=1_048_576)
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    args = parser.parse_args()

    # GPU上に入力用の配列を2本作成（既定のFP32）
    vector_a = torch.rand(args.num_elements, device="cuda")
    vector_b = torch.rand(args.num_elements, device="cuda")

    # 自作のカーネルでベクトル加算を実行
    actual = vecadd(vector_a, vector_b, tile_size=args.tile_size)

    # PyTorchの加算結果と照合する
    # 許容誤差はPyTorchのFP32の既定値（rtol=1.3e-6・atol=1e-5）を流用する
    # 誤差が許容誤差を超えると、ずれた要素の数と最大の差を示す例外で止まる
    torch.testing.assert_close(actual, vector_a + vector_b)

    # ブロックの数: 要素数をタイルの大きさで割って切り上げる
    num_tiles = ct.cdiv(args.num_elements, args.tile_size)
    print(
        f"要素数: {args.num_elements} | "
        f"タイルサイズ: {args.tile_size} | "
        f"タイル数: {num_tiles} 枚 | "
        "PyTorchの加算と一致"
    )

if __name__ == "__main__":
    main()
```
:::

スクリプトを手元の環境で動かしてみましょう。`~/gpu-sensei-cuTile` の `chapters/part2/06-cutile-first-step/code` ディレクトリで以下を実行します。

```bash
cd ~/gpu-sensei-cuTile/chapters/part2/06-cutile-first-step/code
python vecadd_tile.py
```

```
要素数: 1048576 | タイルサイズ: 256 | タイル数: 4096 枚 | PyTorchの加算と一致
```

`PyTorchの加算と一致` と表示されれば、自作のカーネルの結果はPyTorchの加算と許容誤差の範囲で一致しています。

## 6.2 タイルの大きさに関する制限

タイルの大きさには、コンパイル時に決まっていることと、各次元が2のべき乗であることの2つの制限があります。また、決まった1つの大きさのタイルで配列を分けるため、配列の要素数がタイルの大きさで割り切れないと、配列の端のタイルには余りが生じることがあります。

### 6.2.1 タイルの大きさに関する2つの制限

1つめの制限は、タイルのディメンション（大きさ）はコンパイル時に静的に確定している必要があるというものです。`TILE_SIZE` に `ct.Constant[int]` の型注釈が付いているのはそのためで、タイルの大きさを変えると別のカーネルとしてコンパイルし直されます。

2つめの制限は、タイルの各次元の大きさは必ず2のべき乗でなければならない、というものです。この要件を満たさない値を指定すると、コンパイルの段階で `TypeCheckingError` が出て止まります。例えば要素数1万に対し `--tile-size 100` を渡すと、最初の `ct.launch` によるコンパイルでこのエラーになります。出力の末尾だけを示します。

```bash
python vecadd_tile.py --num-elements 10000 --tile-size 100
```

```
cuda.tile._exception.TypeCheckingError:
Invalid argument "shape" of load():
Dimension #0 of shape (100,) is not a power of two
  "…/vecadd_tile.py", line 22, col 14-69, in vector_add:
    a_tile = ct.load(vector_a, index=(tile_idx,), shape=(TILE_SIZE,))
```

### 6.2.2 端のタイルの余りの扱い

全体の要素数がタイルの大きさで割り切れないと、末尾のタイルに余りが生じて配列の外へはみ出します。この端の処理は、SIMTでは境界チェックと呼ばれていたものです。タイルがはみ出したとき、`ct.load` ははみ出した位置にも値の入ったタイルを返します。境界外の埋め値は `padding_mode` 引数で指定します。`vecadd_tile.py` は `padding_mode` を省いているので、埋め値を定めない既定の `ct.PaddingMode.UNDETERMINED` になります。

一方、書き込みの `ct.store` は、一部がはみ出したタイルについて、配列の外の位置への書き込みを捨てます。要素ごとの演算では、はみ出した位置の入力の値は同じ位置の出力にしか使われません。その出力は `ct.store` が捨てるため、`PaddingMode.UNDETERMINED` で埋め値を定めなくても結果は変わりません。埋め値が必要なのは、端のタイルの値が積和の結果に加算される行列積のような処理です。6.3節の行列積では `padding_mode=ct.PaddingMode.ZERO` を指定して0で埋めることで、結果への影響を回避します。

`vecadd` はブロックの数を切り上げているので、次のコマンドの要素数100万とタイルの大きさ256でも、余りの要素を計算するブロックが最後に1つ起動されます。最後のブロックのタイルは、256要素のうち先頭の64要素だけが配列の中にあり、後ろの192要素が配列の外にはみ出します。はみ出した192要素の位置への書き込みは `ct.store` が捨てるため、問題なく処理されます。

```bash
python vecadd_tile.py --num-elements 1000000 --tile-size 256
```

```
要素数: 1000000 | タイルサイズ: 256 | タイル数: 3907 枚 | PyTorchの加算と一致
```

## 6.3 行列積のカーネル

1次元のタイルどうしを要素ごとに足すベクトル加算に続いて、タイルどうしの積和を計算する行列積 $C = AB$ をcuTile Pythonで実装します。$A$ を $M \times K$、$B$ を $K \times N$ の行列とすると、$C$ は $M \times N$ の行列です。$C$ の各要素は、それぞれ長さ $K$ の $A$ の1行と $B$ の1列の内積です。ベクトル加算との違いは、タイルが2次元になることと、$K$ の方向のループで積和を累積することです。

### 6.3.1 行列積の式とタイルの大きさ

$C$ のタイル1枚は、そのタイルと同じ行に並ぶ $A$ のタイルと、同じ列に並ぶ $B$ のタイルの積の和です。

$$
C_{i,j} = \sum_{k} A_{i,k} B_{k,j} \tag{6.1}
$$

$i$ と $j$ は $C$ の行と列のタイルの番号、$k$ は $K$ の方向のタイルの番号で、和の各項はタイルどうしの行列積です。

`matmul_tile.py` の先頭では、ライブラリをimportし、4つの定数を定義します。

```python:chapters/part2/06-cutile-first-step/code/matmul_tile.py
import cuda.tile as ct
import torch

# 行列A・B・Cの行数と列数
# 行列1枚は約67 MBで、GB10のL2キャッシュ（約25 MB）に収まらない
# 4,096はタイルの大きさ（64・32）で割り切れる
MAT_SIZE = 4_096

# tile_matmulが使うタイルのshapeの既定値（各次元は2のべき乗）
# MはCのタイルの行数、NはCのタイルの列数、KはAの列とBの行を分割する幅
DEFAULT_TILE_M = 64
DEFAULT_TILE_N = 64
DEFAULT_TILE_K = 32
```

### 6.3.2 アキュムレータとTF32

行列積のカーネル `matmul_kernel` は、計算する $C$ のタイルの番号を取り、全要素が0のタイル `acc` を作るところから始まります。

```python:chapters/part2/06-cutile-first-step/code/matmul_tile.py
@ct.kernel
def matmul_kernel(
    A, B, C,
    TILE_M: ct.Constant[int], TILE_N: ct.Constant[int],
    TILE_K: ct.Constant[int]
):
    # 6.3-1 行列積のカーネル: 計算するCのタイルの番号とaccの用意
    # A: FP32の入力行列、shapeは [M, K]
    # B: FP32の入力行列、shapeは [K, N]
    # C: FP32の出力行列、shapeは [M, N]

    # このブロックが計算するCのタイルの行の番号
    c_row_tile_idx = ct.bid(0)
    # このブロックが計算するCのタイルの列の番号
    c_col_tile_idx = ct.bid(1)

    # 積和を累積するFP32のタイル（アキュムレータ）を0で用意
    acc = ct.full((TILE_M, TILE_N), 0.0, dtype=ct.float32)
```

`acc` は、$K$ の方向に積和を累積するFP32の**アキュムレータ（accumulator）** のタイルです。このカーネルは、$K$ の方向のループの中で、FP32の入力のタイルを `astype(ct.tfloat32)` でTF32に変換し、タイルどうしの行列積を `acc` に足し込む `ct.mma` に渡します。

**TF32（TensorFloat-32）** は、指数部がFP32と同じ8ビット、仮数部がFP32の23ビットより短い10ビットの形式です。入力配列はFP32のまま保持し、掛け算の段階だけ入力をこの形式に丸めてTensor Coreで計算します。cuTile Pythonでは、TF32を型 `tfloat32` として扱います。指数部が同じなので表せる値の範囲はFP32と同じく広く、仮数部が短いのでFP32のまま計算した結果とは誤差が生じ、完全には一致しなくなります。

掛け算の入力の精度を下げても、加算の累積はFP32の `acc` で保持します。低い精度の入力の積をFP32で累積するのは、混合精度の行列積で一般に使われる形で、加算によって生じる丸め誤差を抑制する目的で利用されます。

### 6.3.3 Kの方向のループと書き戻し

内積の次元 $K$ の方向の `for` ループでは、$A$ と $B$ のタイルを順に読み込んで積和を累積します。

```python:chapters/part2/06-cutile-first-step/code/matmul_tile.py
def matmul_kernel(
    # ……（6.3-1までのコード）

    # 6.3-2 K方向のループ: AとBのタイルを読み、積和する
    # KをTILE_Kずつに分割したタイルの枚数（ループの回数）
    num_k_tiles = ct.cdiv(A.shape[-1], TILE_K)

    for k in range(num_k_tiles):
        # Aから[TILE_M, TILE_K]のタイルを読み込む
        # 積和の結果を変えないよう、Kの端からはみ出した要素は0で埋めて読む
        a_tile = ct.load(
            A, index=(c_row_tile_idx, k), shape=(TILE_M, TILE_K),
            padding_mode=ct.PaddingMode.ZERO
        )

        # Bから[TILE_K, TILE_N]のタイルを読み込む
        b_tile = ct.load(
            B, index=(k, c_col_tile_idx), shape=(TILE_K, TILE_N),
            padding_mode=ct.PaddingMode.ZERO
        )

        # Tensor Coreで掛けるために、FP32のタイルをTF32へ変換する
        a_tf32 = a_tile.astype(ct.tfloat32)
        b_tf32 = b_tile.astype(ct.tfloat32)

        # a_tf32とb_tf32の積をaccへ足し込む（Tensor Coreの命令）
        acc = ct.mma(a_tf32, b_tf32, acc)
```

`ct.mma`は、この積和を計算する**行列積和演算（MMA: Matrix Multiply-Accumulate）** のAPIです。`ct.mma(a, b, acc)` は $\mathrm{acc} + a \times b$ を返すので、その値を `acc` に代入することで、タイル同士の行列積が累積されていきます。このカーネルでは、TF32のタイルを渡した `ct.mma` の呼び出しが、Tensor Coreの行列積和命令になります。ループの反復1回ごとに、式 (6.1) の和の1項 $A_{i,k} B_{k,j}$ が `acc` に足されます。

ループの回数 `num_k_tiles` は、$A$ の最後の軸の長さ $K$（`A.shape[-1]`）を `TILE_K` で割って切り上げた回数です。

`ct.bid(0)` と `ct.bid(1)` で取るタイルの番号 (行, 列) の並びは、配列 [行, 列] の軸と同じ順です。ループ変数 `k` は $K$ の方向のタイルの番号で、$A$ では列の方向のため `index` の2つ目に、$B$ では行の方向のため1つ目に指定します。

ループを抜けたら、最後に積和の結果を $C$ のタイルへ書き戻します。

```python:chapters/part2/06-cutile-first-step/code/matmul_tile.py
def matmul_kernel(
    # ……（6.3-2までのコード）

    # 6.3-3 積和の結果をCへ書き戻す
    # Cの端からはみ出した行・列の書き込みはct.storeが捨てる
    ct.store(C, index=(c_row_tile_idx, c_col_tile_idx), tile=acc)
```

6.3-1〜6.3-3の枠で読んだカーネルの呼び出し（`ct.load`・`ct.mma`・`ct.store`）を、$C$ のタイル1枚を計算するブロック1つについて図6.1に示します。

![図6.1 1つのブロックが計算するCのタイル1枚と、Kの方向に読むAとBのタイルのイメージ](images/06-cutile-first-step/cutile-first-step-matmul-tiles.png)

例として、$C$ の行のタイルの番号 $i=1$・列のタイルの番号 $j=3$ のタイルを計算するブロックが、$K$ の方向のループの $k=1$ の反復で読む $A_{1,1}$ と $B_{1,3}$ を描いています。どのブロックも、番号が違うだけで同じ呼び出しをします。

図6.1のブロックが、$K$ の方向のループの反復ごとに読むタイルと、`acc` に足されていく項を、図6.2に示します。

![図6.2 Kの方向のループの反復ごとに読むAとBのタイルと、accへの累積のイメージ](images/06-cutile-first-step/cutile-first-step-matmul-k-loop.png)

図6.2では反復を5回に省いています。実際の反復の回数は $K$ を `TILE_K` で割った値で、既定の行列とタイルでは128回です。$k=0$ から $k=4$ の各反復で $A_{1,k}$ と $B_{k,3}$ を読み、`ct.mma` が式 (6.1) の和の1項 $A_{1,k} B_{k,3}$ を `acc` に足していきます。ループを抜けたあとに、`acc` を $C_{1,3}$ へ書きます。

### 6.3.4 行列積の起動と実行

6.1.2項の `vecadd` と同じく、ホスト側の関数 `tile_matmul` は、$C$ のタイルの行と列の枚数でグリッドの大きさを決めてカーネルを起動します。

```python:chapters/part2/06-cutile-first-step/code/matmul_tile.py
def tile_matmul(A, B, tile_m=DEFAULT_TILE_M, tile_n=DEFAULT_TILE_N):
    """行列Aと行列Bの行列積を計算して返す。

    A: 2次元のFP32行列、shapeは [M, K]
    B: 2次元のFP32行列、shapeは [K, N]
    tile_m・tile_n: 出力Cを分割するタイルの行数・列数（2のべき乗）
    戻り値: 2次元のFP32行列、shapeは [M, N]
    """
    # 6.3-4 行列積の起動: グリッドを決めてカーネルを起動する
    M, _ = A.shape
    _, N = B.shape

    C = torch.empty((M, N), dtype=A.dtype, device="cuda")
    num_c_row_tiles = ct.cdiv(M, tile_m)
    num_c_col_tiles = ct.cdiv(N, tile_n)
    # グリッドの2軸の大きさ: Cの行のタイルの枚数・Cの列のタイルの枚数
    grid = (num_c_row_tiles, num_c_col_tiles)
    # matmul_kernel()の引数
    kernel_args = (A, B, C, tile_m, tile_n, DEFAULT_TILE_K)

    ct.launch(torch.cuda.current_stream(), grid, matmul_kernel, kernel_args)
    return C
```

`tile_matmul` は $C$ の行と列のタイルの枚数を `ct.cdiv` で切り上げるため、$M$・$N$ がタイルの大きさで割り切れない行列でも、$C$ の端のタイルを計算するブロックが起動されます。端のタイルのはみ出した分は、6.3-2の `ct.load` が0を埋めて読み込み、6.3-3の `ct.store` が配列の外への書き込みを捨てることで、無害に処理されます。

`matmul_tile.py` の全文は次のとおりです。`main` 関数は、4,096 $\times$ 4,096の行列2つで `tile_matmul` を実行し、PyTorchの行列積と突き合わせます。

:::details chapters/part2/06-cutile-first-step/code/matmul_tile.py
```python:chapters/part2/06-cutile-first-step/code/matmul_tile.py
"""行列積のカーネルと、グリッドを決めて起動する関数。"""

import cuda.tile as ct
import torch

# 行列A・B・Cの行数と列数
# 行列1枚は約67 MBで、GB10のL2キャッシュ（約25 MB）に収まらない
# 4,096はタイルの大きさ（64・32）で割り切れる
MAT_SIZE = 4_096

# tile_matmulが使うタイルのshapeの既定値（各次元は2のべき乗）
# MはCのタイルの行数、NはCのタイルの列数、KはAの列とBの行を分割する幅
DEFAULT_TILE_M = 64
DEFAULT_TILE_N = 64
DEFAULT_TILE_K = 32

@ct.kernel
def matmul_kernel(
    A, B, C,
    TILE_M: ct.Constant[int], TILE_N: ct.Constant[int],
    TILE_K: ct.Constant[int]
):
    # 6.3-1 行列積のカーネル: 計算するCのタイルの番号とaccの用意
    # A: FP32の入力行列、shapeは [M, K]
    # B: FP32の入力行列、shapeは [K, N]
    # C: FP32の出力行列、shapeは [M, N]

    # このブロックが計算するCのタイルの行の番号
    c_row_tile_idx = ct.bid(0)
    # このブロックが計算するCのタイルの列の番号
    c_col_tile_idx = ct.bid(1)

    # 積和を累積するFP32のタイル（アキュムレータ）を0で用意
    acc = ct.full((TILE_M, TILE_N), 0.0, dtype=ct.float32)

    # 6.3-2 K方向のループ: AとBのタイルを読み、積和する
    # KをTILE_Kずつに分割したタイルの枚数（ループの回数）
    num_k_tiles = ct.cdiv(A.shape[-1], TILE_K)

    for k in range(num_k_tiles):
        # Aから[TILE_M, TILE_K]のタイルを読み込む
        # 積和の結果を変えないよう、Kの端からはみ出した要素は0で埋めて読む
        a_tile = ct.load(
            A, index=(c_row_tile_idx, k), shape=(TILE_M, TILE_K),
            padding_mode=ct.PaddingMode.ZERO
        )

        # Bから[TILE_K, TILE_N]のタイルを読み込む
        b_tile = ct.load(
            B, index=(k, c_col_tile_idx), shape=(TILE_K, TILE_N),
            padding_mode=ct.PaddingMode.ZERO
        )

        # Tensor Coreで掛けるために、FP32のタイルをTF32へ変換する
        a_tf32 = a_tile.astype(ct.tfloat32)
        b_tf32 = b_tile.astype(ct.tfloat32)

        # a_tf32とb_tf32の積をaccへ足し込む（Tensor Coreの命令）
        acc = ct.mma(a_tf32, b_tf32, acc)

    # 6.3-3 積和の結果をCへ書き戻す
    # Cの端からはみ出した行・列の書き込みはct.storeが捨てる
    ct.store(C, index=(c_row_tile_idx, c_col_tile_idx), tile=acc)

def tile_matmul(A, B, tile_m=DEFAULT_TILE_M, tile_n=DEFAULT_TILE_N):
    """行列Aと行列Bの行列積を計算して返す。

    A: 2次元のFP32行列、shapeは [M, K]
    B: 2次元のFP32行列、shapeは [K, N]
    tile_m・tile_n: 出力Cを分割するタイルの行数・列数（2のべき乗）
    戻り値: 2次元のFP32行列、shapeは [M, N]
    """
    # 6.3-4 行列積の起動: グリッドを決めてカーネルを起動する
    M, _ = A.shape
    _, N = B.shape

    C = torch.empty((M, N), dtype=A.dtype, device="cuda")
    num_c_row_tiles = ct.cdiv(M, tile_m)
    num_c_col_tiles = ct.cdiv(N, tile_n)
    # グリッドの2軸の大きさ: Cの行のタイルの枚数・Cの列のタイルの枚数
    grid = (num_c_row_tiles, num_c_col_tiles)
    # matmul_kernel()の引数
    kernel_args = (A, B, C, tile_m, tile_n, DEFAULT_TILE_K)

    ct.launch(torch.cuda.current_stream(), grid, matmul_kernel, kernel_args)
    return C

def main():
    # 入力の行列の準備（FP32）
    A = torch.randn(MAT_SIZE, MAT_SIZE, device="cuda")
    B = torch.randn(MAT_SIZE, MAT_SIZE, device="cuda")

    # 自作のカーネルで行列積を実行
    actual = tile_matmul(A, B)

    # 参照側のtorch.matmulの計算精度をTF32に揃える
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    expected = torch.matmul(A, B)
    # torch.matmulの結果との差が、許容誤差に収まるかを確かめる
    # 許容誤差はPyTorchのFP32の既定値（rtol=1.3e-6・atol=1e-5）を流用する
    # 許容誤差に収まらなければ、ずれた要素の数と最大の差を示す例外で止まる
    torch.testing.assert_close(actual, expected)

    print(
        f"行列サイズ: ({MAT_SIZE}, {MAT_SIZE}, {MAT_SIZE}) | "
        f"タイル: ({DEFAULT_TILE_M}, {DEFAULT_TILE_N}, "
        f"{DEFAULT_TILE_K}) | "
        "PyTorchの行列積と一致"
    )

if __name__ == "__main__":
    main()
```
:::

スクリプトを実行して、行列積カーネルの動作を確かめてみましょう。

```bash
python matmul_tile.py
```

```
行列サイズ: (4096, 4096, 4096) | タイル: (64, 64, 32) | PyTorchの行列積と一致
```

## 6.4 参照実装との突き合わせ

ベクトル加算と行列積のスクリプトが最後に行っている、PyTorchの計算結果との突き合わせは、カーネルの不具合を見つけるための処理です。GPUプログラミングの不具合には、大きく分けて2種類あります。

- 止まる不具合: 構文エラーや配列のディメンションの不一致、型の矛盾など
- 止まらない不具合: インデックス計算の誤りやタイルの境界処理の漏れなど

前者はコンパイル時やカーネル起動時に例外として検出され、トレースバックから発生箇所を特定できます。6.2節の `TypeCheckingError` がこれにあたります。一方、後者ではプログラムが何のエラーも出さずに正常終了しますが、誤った値が出力されたり、未定義動作を引き起こしたりします。出力の値の誤りは、配列全体を参照実装（PyTorchの標準演算など）と突き合わせて機械的に検査しない限り見つかりません。そのため、本書では、カーネルを書くたびに、参照実装と突き合わせる処理を用意します。

配列の突き合わせには `torch.testing.assert_close(actual, expected, atol=..., rtol=...)` を用います。この関数は、すべての要素について次の数式が成り立つかを確かめます。

$$
|\mathrm{actual} - \mathrm{expected}| \le \mathrm{atol} + \mathrm{rtol} \times |\mathrm{expected}| \tag{6.2}
$$

右辺の `atol` は値の大きさによらず許す差で、`rtol` は参照の値の絶対値に掛ける割合なので、参照の値が大きい要素ほど大きな差を許します。

`matmul_tile.py` の `main` 関数は、参照側のPyTorchの計算精度を次のように設定してから突き合わせます。

```python:chapters/part2/06-cutile-first-step/code/matmul_tile.py
def main():
    # ……（入力の準備・tile_matmulの実行）

    # 参照側のtorch.matmulの計算精度をTF32に揃える
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    expected = torch.matmul(A, B)
    # torch.matmulの結果との差が、許容誤差に収まるかを確かめる
    # 許容誤差はPyTorchのFP32の既定値（rtol=1.3e-6・atol=1e-5）を流用する
    # 許容誤差に収まらなければ、ずれた要素の数と最大の差を示す例外で止まる
    torch.testing.assert_close(actual, expected)
```

GB10では、精度をTF32に揃えた `torch.matmul` と自作のカーネルの結果が全要素で一致したため、許容誤差はPyTorchの既定のまま使います。

PyTorchの `torch.matmul` は、既定ではTF32を使用せず、CUDAコアを用いてFP32のまま計算を行います。精度を揃えずに比べると、自作のカーネルが入力をTF32に丸めるため、その丸め誤差が内積のループで累積して許容誤差を超えます。PyTorchの行列積の計算精度は設定 `torch.backends.cuda.matmul.fp32_precision` で決まります。`"tf32"` は、この設定でTF32を使うことを許す値です。

## 参考文献

- [1] NVIDIA Corporation. "[Quickstart](https://docs.nvidia.com/cuda/cutile-python/quickstart.html)". *cuTile Python Documentation*.
