# 第 6 章 ベクトル加算と行列積

- 本文: `book/06-cutile-first-step.md`（Web: https://zenn.dev/bobtk/books/gpu-sensei-cutile-python/viewer/cutile-first-step ）

## 節

- 6.1 cuTile Pythonでカーネルを書いてみる
	- 6.1.1 環境の準備
	- 6.1.2 ベクトル加算のカーネルと起動
- 6.2 タイルの大きさに関する制限
	- 6.2.1 タイルの大きさに関する2つの制限
	- 6.2.2 端のタイルの余りの扱い
- 6.3 行列積のカーネル
	- 6.3.1 行列積の式とタイルの大きさ
	- 6.3.2 アキュムレータとTF32
	- 6.3.3 Kの方向のループと書き戻し
	- 6.3.4 行列積の起動と実行
- 6.4 参照実装との突き合わせ
- 参考文献

## この章で説明する用語

- アキュムレータ（accumulator）（6.3.2 アキュムレータとTF32）
- TF32（TensorFloat-32）（6.3.2 アキュムレータとTF32）
- 行列積和演算（MMA: Matrix Multiply-Accumulate）（6.3.3 Kの方向のループと書き戻し）

## 図

- 図6.1 1つのブロックが計算するCのタイル1枚と、Kの方向に読むAとBのタイルのイメージ（6.3.3 Kの方向のループと書き戻し）
- 図6.2 Kの方向のループの反復ごとに読むAとBのタイルと、accへの累積のイメージ（6.3.3 Kの方向のループと書き戻し）

## 番号つきの枠

| 枠 | 見出し | 掲載コード |
|---|---|---|
| 6.1-1 | ベクトル加算のカーネル: 担当するタイルを読み、足して書き戻す | `chapters/part2/06-cutile-first-step/code/vecadd_tile.py` |
| 6.1-2 | ベクトル加算の起動: グリッドを決めてカーネルを起動する | `chapters/part2/06-cutile-first-step/code/vecadd_tile.py` |
| 6.3-1 | 行列積のカーネル: 計算するCのタイルの番号とaccの用意 | `chapters/part2/06-cutile-first-step/code/matmul_tile.py` |
| 6.3-2 | K方向のループ: AとBのタイルを読み、積和する | `chapters/part2/06-cutile-first-step/code/matmul_tile.py` |
| 6.3-3 | 積和の結果をCへ書き戻す | `chapters/part2/06-cutile-first-step/code/matmul_tile.py` |
| 6.3-4 | 行列積の起動: グリッドを決めてカーネルを起動する | `chapters/part2/06-cutile-first-step/code/matmul_tile.py` |

## コマンドと出力例

出力例はDGX Sparkのものです。時間や速さの値は環境で変わります。

### 6.1.1 環境の準備

```bash
cd ~/gpu-sensei-cuTile
uv pip install "cuda-tile[tileiras]"
```

### 6.1.2 ベクトル加算のカーネルと起動

```bash
cd ~/gpu-sensei-cuTile/chapters/part2/06-cutile-first-step/code
python vecadd_tile.py
```

```
要素数: 1048576 | タイルサイズ: 256 | タイル数: 4096 枚 | PyTorchの加算と一致
```

### 6.2.1 タイルの大きさに関する2つの制限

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

```bash
python vecadd_tile.py --num-elements 1000000 --tile-size 256
```

```
要素数: 1000000 | タイルサイズ: 256 | タイル数: 3907 枚 | PyTorchの加算と一致
```

### 6.3.4 行列積の起動と実行

```bash
python matmul_tile.py
```

```
行列サイズ: (4096, 4096, 4096) | タイル: (64, 64, 32) | PyTorchの行列積と一致
```
