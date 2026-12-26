# Part 4 FlashAttention 実装

Part 4では、まずナイーブなAttentionを計測し、計算の途中で作る行列 $S$ と $P$ をDRAMへ書き出して読み直す処理がボトルネックになることを確かめます。この処理をなくしてDRAMへのリクエスト量を減らし、Attentionの計算時間を短くする手法がFlashAttentionです。続けて、FlashAttentionのアイデアから、cuTile Pythonによるカーネルの自作と推論処理への組み込みまでを解説します。
