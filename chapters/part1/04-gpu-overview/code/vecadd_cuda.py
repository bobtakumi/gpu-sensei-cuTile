"""ベクトル加算のカーネルをCUDA C++で書き、
NVIDIAのPython向けCUDAライブラリcuda.coreで動かす。"""

import math

import cupy as cp
import numpy as np
from cuda.core import Device, LaunchConfig, Program, launch

# 計算する配列の要素数
# 256の倍数でない1,000にして、はみ出すスレッドが出る場合を見せる
NUM_ELEMENTS = 1_000
# スレッドブロックあたりのスレッド数
# 32の倍数で、上限の1,024スレッド以下
NUM_THREADS_PER_BLOCK = 256

# ベクトル加算カーネルのソースコード
KERNEL_SOURCE = """
__global__ void vecadd_kernel(float *a, float *b, float *out, int n) {
    // a, b: 入力の配列、out: 出力の配列。どれも要素数nのFP32の1次元配列
    // 担当する要素のインデックスを計算する
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // 境界チェック: 要素数nに収まるスレッドだけが計算する
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}
"""


def main():
    # 1. 処理の準備: デバイスの初期化
    device = Device()
    # 以降の処理をこのGPUで行うよう指定する
    device.set_current()
    # GPU上の処理の順序を管理するキュー（ストリーム）
    # CuPyの転送と同じ既定のストリームを使い、転送のあとに起動させる
    stream = device.default_stream

    # 2. カーネルのコンパイル
    program = Program(KERNEL_SOURCE, "c++")
    # cubin（GPUが実行できるバイナリ形式）へコンパイルする
    # name_expressionsにC++の関数名を渡す
    # get_kernelがこの名前でカーネルを取り出せるようにする
    module = program.compile("cubin", name_expressions=("vecadd_kernel",))
    kernel = module.get_kernel("vecadd_kernel")

    # 3. データの準備（ホスト側）
    # 乱数の種を0に固定し、毎回同じ値にする
    rng = np.random.default_rng(0)
    a_host = rng.random(NUM_ELEMENTS, dtype=np.float32)
    b_host = rng.random(NUM_ELEMENTS, dtype=np.float32)

    # 4. データの転送（ホスト → デバイス）
    # CuPyの配列にしてGPUへ送る
    a_device = cp.asarray(a_host)
    b_device = cp.asarray(b_host)
    # 計算結果の格納先（デバイス側に確保だけする）
    out_device = cp.empty_like(a_device)

    # 5. カーネルの起動
    # グリッドサイズ: 要素数をブロックサイズで割って切り上げる
    num_blocks = math.ceil(NUM_ELEMENTS / NUM_THREADS_PER_BLOCK)
    config = LaunchConfig(grid=num_blocks, block=NUM_THREADS_PER_BLOCK)
    # カーネルの引数は、3つの配列の先頭アドレスと要素数
    # 要素数はC++のint（32ビット整数）に合わせてnp.int32で渡す
    launch(
        stream, config, kernel,
        a_device.data.ptr, b_device.data.ptr, out_device.data.ptr,
        np.int32(NUM_ELEMENTS)
    )

    # 6. 結果の転送（デバイス → ホスト）
    # カーネル起動は完了を待たずに戻る
    # cp.asnumpyはカーネルが終わるのを待ってから結果を転送する
    out_host = cp.asnumpy(out_device)

    # 7. CPUの加算と照合する
    # 許容誤差はNumPyの既定（rtol=1e-7、atol=0）を使う
    # 足し算1回なので差は出ない
    # 一致しなければ、ずれた要素の数と最大の差を示す例外で止まる
    np.testing.assert_allclose(out_host, a_host + b_host)
    print(f"要素数 {NUM_ELEMENTS} / CPUの加算と一致")


if __name__ == "__main__":
    main()
