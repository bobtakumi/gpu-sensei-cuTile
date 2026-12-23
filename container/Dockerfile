# 本書のコマンドを打つコンテナ(DGX Spark の arm64 と、RTX 50 系などの x86_64 で同じ定義)
# NVIDIA 公式の CUDA 13.5.1 の devel(Ubuntu 24.04)をそのまま土台にし、下の 5 点だけを調整する
FROM nvidia/cuda@sha256:eb219cfc50a7073426a21de46fdd8756394ca71ed115b6a33963536ceb199971

# 調整 1: nsys を足す(ncu は土台に入っている)。CUDA 13.5 の公式のパッケージで、/usr/local/cuda/bin/nsys が入る
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates git procps cuda-nsight-systems-13-5=13.5.1-1 \
 && rm -rf /var/lib/apt/lists/*

# 調整 2: 土台の前方互換のドライバを消し、ホストのドライバを読ませる(残るとホストより新しい方を読み、LLM の生成が 4 割遅くなった)
#         起動できるホストのドライバの条件を、本書が求める 580 以上(CUDA 13.0)に合わせる
RUN rm -f /usr/local/cuda-*/compat/lib* && ldconfig
ENV NVIDIA_REQUIRE_CUDA="cuda>=13.0"

# 調整 3: uv(公式のイメージから写す)と Python 3.14
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /usr/local/bin/
RUN UV_PYTHON_INSTALL_DIR=/opt/uv/python uv python install --no-bin 3.14.11

# 調整 4: 本文の uv pip install が入れるバージョンを、本書の値を採った一覧にそろえる
COPY versions.txt /opt/gpu-sensei/versions.txt
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_PYTHON_DOWNLOADS=never \
    UV_CONSTRAINT=/opt/gpu-sensei/versions.txt \
    UV_LINK_MODE=copy

# 調整 5: ホーム。run.sh がホストの利用者の番号で起動しても書けるようにする
RUN mkdir -m 1777 /home/reader
ENV HOME=/home/reader USER=reader
ENV VIRTUAL_ENV=/home/reader/gpu-sensei-cuTile/.gpu-ai
ENV PATH=/home/reader/gpu-sensei-cuTile/.gpu-ai/bin:$PATH
# Transformers が Hugging Face Hub のカーネル(kernels-community)へ差し替えるのを止める。
# 差し替わると本書の生成文と実行記録の表が変わる(既定は YES)
ENV USE_HUB_KERNELS=NO
# PyTorch 2.16 が実行のたびに出す Triton の警告を止める(1 は既定と同じ値で、計算は変わらない)
ENV TRITON_DEFAULT_FP_FUSION=1
WORKDIR /home/reader/gpu-sensei-cuTile
CMD ["bash"]
