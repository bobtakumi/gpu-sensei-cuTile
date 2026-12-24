# 第 8 章 ハードウェア制約とパフォーマンス改善

- 本文: `book/08-fusion-and-hardware.md`（Web: https://zenn.dev/bobtk/books/gpu-sensei-cutile-python/viewer/fusion-and-hardware ）

## 節

- 8.1 GB10のSM内のメモリ
- 8.2 本章で体験するパフォーマンス改善の流れ
- 8.3 Softmax
- 8.4 カーネルの融合とSoftmaxへの適用
- 8.5 融合の効果を測る
- 8.6 タイリング
- 8.7 レジスタに収まらなくなる場合
- 参考文献

## この章で説明する用語

- Softmax（8.3 Softmax）
- オーバーフロー（8.3 Softmax）
- 融合（fusion）（8.4 カーネルの融合とSoftmaxへの適用）
- 縮約（reduction）（8.4 カーネルの融合とSoftmaxへの適用）
- タイリング（tiling）（8.6 タイリング）
- cubin（8.7 レジスタに収まらなくなる場合）
- `cuobjdump`（8.7 レジスタに収まらなくなる場合）
- `export_kernel`（8.7 レジスタに収まらなくなる場合）
- レジスタ退避（register spill）（8.7 レジスタに収まらなくなる場合）
- スタックフレーム（8.7 レジスタに収まらなくなる場合）
- ローカルメモリの読み書き（8.7 レジスタに収まらなくなる場合）

## 図

- 図8.3 融合なしと融合ありのSoftmaxの所要時間とDRAMへのリクエスト量（8.5 融合の効果を測る）
- 図8.4 タイリングをしない形（M = N = K = 8）（8.6 タイリング）
- 図8.5 Cのタイル1枚を計算するスレッドブロックと、共有メモリに読み込むAとBのタイル（M = N = K = 8、T = 4）（8.6 タイリング）
- 図8.6 タイリングをした形（M = N = K = 8、T = 4）（8.6 タイリング）
- 図8.7 行列積のタイルの大きさごとの所要時間とDRAMとの実転送量（8.7 レジスタに収まらなくなる場合）

## 番号つきの枠

| 枠 | 見出し | 掲載コード |
|---|---|---|
| 8.4-1 | 融合した実装: 1行を1枚のタイルで読み、Softmaxを計算してOutへ書く | `chapters/part2/08-fusion-and-hardware/code/softmax_fused_tile.py` |
| 8.7-1 | ncuに測らせる行列積を、タイルの行数と列数を指定して1回起動する | `chapters/part2/08-fusion-and-hardware/code/matmul_tile_once.py` |
| 8.7-2 | cuobjdumpで読むcubinを書き出す | `chapters/part2/08-fusion-and-hardware/code/matmul_tile_once.py` |

## コマンドと出力例

出力例はDGX Sparkのものです。時間や速さの値は環境で変わります。

### 8.5 融合の効果を測る

```bash
cd ~/gpu-sensei-cuTile/chapters/part2/08-fusion-and-hardware/code
python bench_softmax.py
```

```
入力 [32768x4096]: 融合なし・融合ありともtorch.softmaxと一致
融合なし: 11.542 ms
融合あり: 4.569 ms（短縮比: 2.53 倍）
```

### 8.7 レジスタに収まらなくなる場合

```bash
python matmul_tile_sweep.py
```

### 8.7 レジスタに収まらなくなる場合

```bash
python matmul_tile_once.py 32
cuobjdump -res-usage matmul_32.cubin
```

```
  REG:255 STACK:2872 SHARED:87324 LOCAL:0 CONSTANT[0]:1408 TEXTURE:0 SURFACE:0 SAMPLER:0
```

### 8.7 レジスタに収まらなくなる場合

```bash
ncu --section-folder sections --section BookValues \
  python matmul_tile_once.py 32
```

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
