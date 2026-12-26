# cuTile Pythonで学ぶGPUプログラミング

教科書の本文です。Webでは https://zenn.dev/bobtk/books/gpu-sensei-cutile-python で読めます。

このディレクトリの文章と図の著作権は著者（bob_takumi）にあり、リポジトリのほかの部分に適用するMITライセンスの対象外です。手元で読むことと、コーディングエージェントに読ませて学ぶことは自由です。

## 目次

- [Part 1 GPU プログラミング入門](part1-intro.md)
- [第 1 章 本書の目的と構成](01-positioning.md)
- [第 2 章 GPU 並列処理入門](02-parallel-intro.md)
- [第 3 章 手元の GPU で AI ワークロードを動かす](03-local-ai.md)
- [第 4 章 GPU 処理の概要](04-gpu-overview.md)
- [Part 2 cuTile Python を使ったカーネル実装](part2-intro.md)
- [第 5 章 cuTile Python とは](05-cutile-intro.md)
- [第 6 章 ベクトル加算と行列積](06-cutile-first-step.md)
- [第 7 章 測定とプロファイリング](07-profile-and-metrics.md)
- [第 8 章 ハードウェア制約とパフォーマンス改善](08-fusion-and-hardware.md)
- [Part 3 LLM 推論と Attention](part3-intro.md)
- [第 9 章 LLM 推論の仕組み](09-llm-inference-anatomy.md)
- [第 10 章 Attention の実装と推論の計算量](10-attention-compute.md)
- [第 11 章 mini-infer](11-mini-infer-baseline.md)
- [第 12 章 ナイーブな Attention の実装](12-mini-infer-naive.md)
- [Part 4 FlashAttention 実装](part4-intro.md)
- [第 13 章 推論パイプラインのプロファイリング](13-infer-profile.md)
- [第 14 章 FlashAttention のアイデア](14-flash-attention-idea.md)
- [第 15 章 FlashAttention-2 実装](15-flash-attention-impl.md)
- [おわりに](closing.md)
- [付録 A Docker と NVIDIA Container Toolkit の導入](A-app-docker-setup.md)
- [付録 B RTX 50 系で動かすときの差分](B-app-two-memory.md)
- [付録 C FlashAttention の系譜](C-fa-lineage.md)
