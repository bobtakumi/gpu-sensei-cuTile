"""環境構築の動作確認。
PyTorchがGPUを認識しているか、GPUで行列積を計算できるかを確かめる。
"""

import torch


def main():
    # PyTorchからGPUが使えるかを表示する
    # Falseなら、手元のマシンのドライバのバージョンを確かめる
    # それでも直らなければ、run.shとNVIDIA Container Toolkitの設定を疑う
    print(f"CUDA available : {torch.cuda.is_available()}")
    # GPUの名前とCompute Capabilityを取得して表示する
    cc_major, cc_minor = torch.cuda.get_device_capability()
    print(f"device         : {torch.cuda.get_device_name()}")
    print(
        f"compute cap    : {cc_major}.{cc_minor} "
        f"(sm_{cc_major}{cc_minor})"
    )
    print(f"torch          : {torch.__version__}")

    # 動作確認用の小さな行列（1,024 × 1,024の乱数）をGPUのメモリに作る
    matrix = torch.randn(1_024, 1_024, device="cuda")
    # GPUで行列積を計算する
    product = matrix @ matrix
    # GPUの計算は完了を待たずに次の行へ進む
    # 行列積が最後まで走ったのを待ってからOKと表示する
    torch.cuda.synchronize()
    print(f"matmul on GPU  : OK (result {tuple(product.shape)})")


if __name__ == "__main__":
    main()
