#!/usr/bin/env bash
# 本書のコマンドを打つコンテナを起こし、その中のシェルに入る。ターミナルを開くたびに 1 回打つ
#   bash container/run.sh
# - このリポジトリを、コンテナの中の ~/gpu-sensei-cuTile にマウントする(ホストで編集したファイルがそのまま見える)
# - ホストの ~/.cache を、コンテナの中の ~/.cache にマウントする(Hugging Face のモデルと uv のダウンロードを残す)
# - ホストの利用者の番号で動かす(コンテナで作ったファイルの持ち主がホストの自分になる)
# - リポジトリの直下を、Python が import するモジュールの探索先に加える(本書のモジュールを gpusensei.ch06 などの名前で読み込む)
set -e
repo=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$HOME/.cache"
exec docker run --rm -it --gpus all --user "$(id -u):$(id -g)" \
  -v /etc/passwd:/etc/passwd:ro -v /etc/group:/etc/group:ro \
  -v "$repo:/home/reader/gpu-sensei-cuTile" -v "$HOME/.cache:/home/reader/.cache" \
  -e PYTHONPATH=/home/reader/gpu-sensei-cuTile \
  gpu-sensei "$@"
