# 付録C FlashAttentionの系譜
FlashAttentionの各世代が持ち込んだアイデアと、手元のGB10（SM12x）とcuTile Pythonで書ける範囲を、第14章・第15章の実装と対応づけて確認します。本付録では以下のトピックを解説します。

- FlashAttentionの各世代
- 手元のSM12xとcuTile Pythonで書ける範囲

---

## C.1 FlashAttentionの各世代

FlashAttentionの各世代とFlash-Decodingについて、解消したボトルネックと持ち込んだアイデアは次の表のとおりです。表のFA-nはFlashAttention-nの略です。

| 世代                 | 解消したボトルネック                                                        | 持ち込んだアイデア                                                                   | 本書での扱い                            |
| ------------------ | ----------------------------------------------------------------- | --------------------------------------------------------------------------- | --------------------------------- |
| FA-1 [1]           | 系列長 × 系列長の中間行列のグローバルメモリへの読み書き                                     | タイリングとオンラインSoftmaxで、中間行列のグローバルメモリへの読み書きを回避する                                | アイデアを第14章・第15章で使用                 |
| FA-2 [2]           | 行列積以外の演算・系列長方向の並列度の不足・ワープの結果を足し合わせる同期                             | FA-1ではK・Vのタイルが外側のループだったのを入れ替え、Qのタイルを外側にしてスレッドブロックに割り当て、内側のループでK・Vのタイルを順に読む                         | 第15章で実装                           |
| Flash-Decoding [3] | decode（Qが1行）でのスレッドブロックの数の不足                                       | KVキャッシュをトークンの軸で区間に分けて並列に計算し、区間ごとに行ごとの指数の総和の対数を1つ持ち、最後にそれで各区間の寄与をそろえてまとめる | 紹介のみ                              |
| FA-3 [4]           | データセンター向けのHopper（H100などのSM90系）で入ったTensor Coreの命令と転送の機構を使い切れていないこと | 転送と計算をワープごとに分けるwarp specialization・行列積とsoftmaxの重ね合わせ・**FP8**（8ビットの浮動小数点数）   | 紹介のみ（Hopper専用の行列積の命令 `wgmma` を使う） |
| FA-4 [5]           | Tensor Coreの演算性能の伸びに対して、指数を計算する演算器の数が伸びないこと                       | データセンター向けのBlackwell（SM100系）で入ったTensor Coreの機構・指数のソフトウェア近似                   | 紹介のみ                              |

Flash-Decodingは、decode（Qが1行）のAttentionを速くする手法で、KVキャッシュを区間に分けて並列に計算します。

FA-4（2026年）[5]は、指数を計算する演算器の数がTensor Coreほど伸びないため、指数の計算がボトルネックになると診断しています。この診断はデータセンター向けのSM100系を前提にしたもので、手元のGB10（SM12x）にそのまま当てはまるかは、測らないと分かりません。また、FA-4が使うTensor Coreの機構はSM12xにありません。指数のソフトウェア近似も、本書では扱いません。

## C.2 手元のSM12xとcuTile Pythonで書ける範囲

FlashAttentionの各世代が使う技法と機構は、手元のSM12xとcuTile Pythonで書けるかどうかで次のように分けられます。

1. 自分で書いたもの: オンラインSoftmaxの更新式（第14章）、FlashAttention-2のグリッドとループ・GQA・因果マスク（第15章）です
2. コンパイラに任せたもの: 共有メモリへのデータの配置とレジスタの割り当てです
3. 書けると見ているが試していないもの: 指数のソフトウェア近似です。要る操作はcuTile Pythonにあります
4. 本書では、書けるかを確かめていないもの: 行列積とsoftmaxの重ね合わせ、FP8の行列積です
5. cuTile Pythonでは書けないもの: データを置く共有メモリのアドレスを明示することです
6. GPUに機構が無いもの: データセンター向けのBlackwell（B200などのSM100系）で入った、Tensor Coreの演算結果を置くメモリのTMEMとTensor Coreの命令 `tcgen05`、Hopper（H100などのSM90系）で入った行列積の命令 `wgmma` です

直面しているボトルネックの原因が「GPUに機構が無いこと」にあるなら、コードの書き方を直しても解決しません。その機構を使わない別のアルゴリズムへ組み直すことになります。

4,096トークンのprefillの時間は、第12章で測ったナイーブな実装の約2.5秒が本書の最後の実装である第15章のカーネルで約1.1秒になり、既製の `sdpa`（第12章で約1.0秒）とほぼ同じ水準に届いています。cuTile Pythonを使う意義は、同じアルゴリズムで既製のライブラリに勝つことではなく、自分のワークロードをできるだけ少ない労力で高速化することです。

## 参考文献

- [1] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. "[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)". *NeurIPS*, 2022.
- [2] Tri Dao. "[FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)". arXiv:2307.08691, 2023（*ICLR*, 2024）.
- [3] Tri Dao, Daniel Haziza, Francisco Massa, Grigory Sizov. "[Flash-Decoding for long-context inference](https://pytorch.org/blog/flash-decoding/)". PyTorch Blog, 2023.
- [4] Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. "[FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)". arXiv:2407.08608, 2024.
- [5] Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, Tri Dao. "[FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](https://tridao.me/blog/2026/flash4)". 2026.
