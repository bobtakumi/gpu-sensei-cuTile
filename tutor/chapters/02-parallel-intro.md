# 第 2 章 GPU 並列処理入門

- 本文: `book/02-parallel-intro.md`（Web: https://zenn.dev/bobtk/books/gpu-sensei-cutile-python/viewer/parallel-intro ）

## 節

- 2.1 大量データの処理
- 2.2 描画処理から生まれたGPU
	- 2.2.1 描画処理の特徴
	- 2.2.2 シェーダからCUDAへ
- 2.3 CPUだけではだめな理由
- 2.4 CPUとGPUのチップ面積の割り当て
- 参考文献

## この章で説明する用語

- データ並列（data parallelism）（2.1 大量データの処理）
- ラスタライズ（rasterization）（2.2.1 描画処理の特徴）
- シェーダ（shader）（2.2.2 シェーダからCUDAへ）
- 統合シェーダ（unified shader）（2.2.2 シェーダからCUDAへ）
- GPUによる汎用計算（GPGPU: General-Purpose computing on Graphics Processing Units）（2.2.2 シェーダからCUDAへ）
- CUDA（2.2.2 シェーダからCUDAへ）
- カーネル（kernel）（2.2.2 シェーダからCUDAへ）
- スレッド（thread）（2.2.2 シェーダからCUDAへ）
- 電力の壁（power wall）（2.3 CPUだけではだめな理由）
- レイテンシ（latency）（2.3 CPUだけではだめな理由）
- スループット（throughput）（2.3 CPUだけではだめな理由）

## 図

- 図2.1 描画パイプラインの並列のイメージ。2つの三角形は互いの計算結果を待たずに同時に進む（2.2.1 描画処理の特徴）
- 図2.2 統合シェーダへの移行のイメージ。統合シェーダは同じ演算器の割り当てを瞬間ごとに変え、アイドル状態の演算器を減らす（2.2.2 シェーダからCUDAへ）
- 図2.3 CPUとGPUの面積の割り当てのイメージ。CPUは面積の多くを制御と、よく使うデータを置いておくキャッシュに、GPUは多数の演算器と、チップの外のメモリであるDRAMとの接続に割り当てる（2.4 CPUとGPUのチップ面積の割り当て）
