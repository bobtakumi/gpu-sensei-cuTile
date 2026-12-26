# GPU-Sensei

教科書「cuTile Pythonで学ぶGPUプログラミング」の掲載コードと本文を置いたリポジトリです。

## 使い方

- 本の第 3 章の手順で、`container/` からイメージを組み、`bash container/run.sh` でコンテナを起動します
- 本文のコマンドは、コンテナの中で打ちます。このリポジトリはコンテナの中の `~/gpu-sensei-cuTile` に見えます
- イメージは、本書の値を採ったときの CUDA・ncu・nsys・Python と、本文の `uv pip install` が入れるパッケージのバージョン(`container/versions.txt`)を固定しています
- 第 4 章の `vecadd_cuda.py` を動かすときは、コンテナの中のリポジトリの最上位で `uv pip install cupy-cuda13x cuda-core` を実行して 2 つのパッケージを足します

## 構成

- `chapters/<Part>/<章>/code/` — 各章の掲載コード
- `gpusensei/` — 本書のモジュールを `from gpusensei.ch06.vecadd_tile import vecadd` の形で import するための、各章の `code/` を指すシンボリックリンク(`container/run.sh` がリポジトリの直下を import の探索先に渡す)
- `mini-infer/` — Part 3 で育てる小さな推論器
- `container/` — 本文のコマンドを打つコンテナの定義(`Dockerfile`)・起動のスクリプト(`run.sh`)・パッケージのバージョンの一覧(`versions.txt`)
- `utsushi/` — 各章の写経用のファイル(第 11・12 章は `mini-infer/` 一式も含む)
- `book/` — 教科書の本文と図([目次](book/README.md))。コーディングエージェントが手元で読めるように置いています
- `AGENTS.md`・`CLAUDE.md`・`.agents/`・`.claude/`・`tutor/` — コーディングエージェントを、本書のチューターとして動かすための指示書と章の地図

## コーディングエージェントと一緒に読む

- clone したこのリポジトリのディレクトリで、ふだん使っているコーディングエージェントを起動すると、本書のチューターとして動きます
- 手元のマシンの側(コンテナの外)で起動し、「第 6 章を読んでいます。`ct.load` は何をしていますか」「写経 6.1-1 を見て」のように話しかけます
- 理解を確かめる問題を出すか、写経で詰まったときにすぐ答えを見せるかなどの好みは、チューターが途中で尋ね、`tutor/reader.md` に保存します。このファイルは手元だけに残り、自由に直せます
- チューターとして動かないときは、「`AGENTS.md` を読んで、チューターとして始めて」と伝えます

## 写経のファイル

- 写経のファイルは `utsushi/<章のフォルダ>/` にあり、対象は第 6・7・8・10・11・12・13・14・15 章です(例: `utsushi/06-cutile-first-step/vecadd_tile.py`)
- 第 11・12 章は `utsushi/<章のフォルダ>/mini-infer/` に `mini-infer/` の写し一式があり、その章の枠だけが空いています
- 各ファイルの頭のコメントのとおり、`# ── 写経 <番号> … ──` の印のあいだの `pass` の行を、本文の同じ番号の枠の行で置き換えて使います
- 実行するときは、本文のコマンドの `chapters/<Part>/<章>/code` を `utsushi/<章>` に替えて打ちます(例: `cd ~/gpu-sensei-cuTile/utsushi/06-cutile-first-step` のあと本文と同じ `python vecadd_tile.py`)
- `mini-infer` を実行するときは、リポジトリのルートで本文のコマンドの `mini-infer/bench_speed.py` を `utsushi/11-mini-infer-baseline/mini-infer/bench_speed.py` のように替えて打ちます
- ncu の設定ファイル `config.ncu-cfg` と `sections/` も写経のフォルダにあるため、ncu のコマンドもそのまま打てます
- 後の章と `mini-infer` が `gpusensei.ch06` などの名前で import するのは `chapters/` の掲載コードであるため、前の章の写経が途中でも後の章は動きます
- `utsushi/` に無い掲載コード(第 3 章のコード、第 7 章の `bench_kernels.py` など)は写経せず、本文のコマンドのとおり `chapters/` のものを打ちます(第 4 章の `vecadd_cuda.py` は本文では実行しません)

## 出力の見方

- 書いた行が合っているかは、本文の出力例と同じ形の行が出てエラーで止まらないことで見ます
- 結果を PyTorch などと照合するスクリプトは、一致すると「一致」を含む行を出し、ずれると例外で止まります
- 時間・速さ・使用率などの値は GPU の機種と状態で本文の値と変わります(本文の値は DGX Spark で測ったものです)

## ディスクの量と時間の見当

- RTX 5060 Ti のマシンで測ったディスクの量の例は、イメージ 16 GB、仮想環境 `.gpu-ai` 5.9 GB、uv のキャッシュ 5.9 GB、モデル `llm-jp/llm-jp-4.2-8b-thinking` 17 GB で、合計約 45 GB です
- 同じマシンでの所要時間の目安は、土台の CUDA のイメージを取得したあとでイメージを組むのに約 2 分、本文の順に仮想環境を作るのに約 5 分(大半は PyTorch の導入)です
- 土台のイメージとモデルのダウンロードの時間は回線の速さで変わります

## ライセンス

- 掲載コードは MIT ライセンスです(`LICENSE`)
- コンテナの土台に使う `nvidia/cuda` のイメージは MIT の対象外で、[NVIDIA Deep Learning Container License](https://developer.nvidia.com/ngc/nvidia-deep-learning-container-license) に従います
- `book/` の文章と図は MIT ライセンスの対象外で、著作権は著者にあります
