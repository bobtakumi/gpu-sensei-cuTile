# このファイルは写経用で、元のコードは chapters/part2/08-fusion-and-hardware/code/softmax_fused_tile.py です。
# 「# ── 写経 8.4-1 融合した実装: 1行を1枚のタイルで読み、Softmaxを計算してOutへ書く ──」から「# ── 写経 8.4-1 ここまで ──」までが、本文の「# 8.4-1 融合した実装: 1行を1枚のタイルで読み、Softmaxを計算してOutへ書く」を持つ枠にあたります。
# 「pass  # 書いたらこの行を消す」の行を、枠の番号の行の次の行から枠の終わりまでの行で置き換えます。
# 印のあいだに最初から在る行(デコレータ・def の行・docstring・引数の閉じ括弧)と、印の外の行は書きません。
"""融合した実装のSoftmax。1つのカーネルでSoftmaxを計算する。"""

import cuda.tile as ct
import torch


@ct.kernel
def fused_softmax_kernel(X, Out, N: ct.Constant[int]):
    # ── 写経 8.4-1 融合した実装: 1行を1枚のタイルで読み、Softmaxを計算してOutへ書く ──
    pass  # 書いたらこの行を消す
    # ── 写経 8.4-1 ここまで ──


def fused_softmax(X):
    """1つのカーネルを起動し、行ごとにSoftmaxを計算した配列を返す。

    X: 入力行列、shapeは [M, N]（Mは行数、Nは列数かつ2のべき乗）
    戻り値: Xと同じshape・dtypeの配列
    """
    M, N = X.shape
    stream = torch.cuda.current_stream()
    # 1行を1つのブロックで処理するので、グリッドは行数ぶん
    grid = (M,)

    Out = torch.empty_like(X)
    # fused_softmax_kernel()の引数
    kernel_args = (X, Out, N)
    ct.launch(stream, grid, fused_softmax_kernel, kernel_args)
    return Out
