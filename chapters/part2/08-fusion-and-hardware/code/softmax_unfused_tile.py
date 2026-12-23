"""融合なしの実装のSoftmax。3つのカーネルを順に起動する。"""

import cuda.tile as ct
import torch


@ct.kernel
def row_max_kernel(X, X_row_max, N: ct.Constant[int]):
    # 融合なしの実装の1つ目: 行の最大値を求め、X_row_maxへ書く
    # X: 入力行列、shapeは [M, N]
    # X_row_max: 各行の最大値、shapeは [M, 1]
    # N: タイルの幅（列数と同じ2のべき乗）
    # このブロックが処理する行の番号
    row_idx = ct.bid(0)
    # 1行を [1, N] のタイル1枚で読むため、列の方向のタイル番号は0にする
    row = ct.load(X, index=(row_idx, 0), shape=(1, N))
    row_max = ct.max(row, axis=-1, keepdims=True)
    ct.store(X_row_max, index=(row_idx, 0), tile=row_max)


@ct.kernel
def exp_sub_kernel(X, X_row_max, X_exp, N: ct.Constant[int]):
    # 融合なしの実装の2つ目: 最大値を引いた指数をX_expへ書く
    # X・X_exp: 入出力の行列、shapeは [M, N]
    # X_row_max: 各行の最大値、shapeは [M, 1]
    # N: タイルの幅（列数と同じ2のべき乗）
    row_idx = ct.bid(0)
    row = ct.load(X, index=(row_idx, 0), shape=(1, N))
    row_max = ct.load(X_row_max, index=(row_idx, 0), shape=(1, 1))
    exp_tile = ct.exp(row - row_max)
    ct.store(X_exp, index=(row_idx, 0), tile=exp_tile)


@ct.kernel
def sum_and_div_kernel(X_exp, Out, N: ct.Constant[int]):
    # 融合なしの実装の3つ目: X_expを行の総和で割ってOutへ書く
    # X_exp・Out: 入出力の行列、shapeは [M, N]
    # N: タイルの幅（列数と同じ2のべき乗）
    row_idx = ct.bid(0)
    exp_row = ct.load(X_exp, index=(row_idx, 0), shape=(1, N))
    row_sum = ct.sum(exp_row, axis=-1, keepdims=True)
    output_tile = exp_row / row_sum
    ct.store(Out, index=(row_idx, 0), tile=output_tile)


def unfused_softmax(X):
    """3つのカーネルを順に起動し、行ごとにSoftmaxを計算した配列を返す。

    X: 入力行列、shapeは [M, N]（Mは行数、Nは列数かつ2のべき乗）
    戻り値: Xと同じshape・dtypeの配列
    """
    M, N = X.shape
    stream = torch.cuda.current_stream()
    # 1行を1ブロックで処理するので、グリッドは行数ぶん（3カーネル共通）
    grid = (M,)

    # 中間結果（行ごとの最大値と指数）と出力の置き場
    X_row_max = torch.empty((M, 1), dtype=X.dtype, device="cuda")
    X_exp = torch.empty_like(X)
    Out = torch.empty_like(X)

    # 3つのカーネルを同じstreamに順に起動する
    # 前のカーネルが書き終えてから次のカーネルが読む
    # row_max_kernel()の引数
    row_max_args = (X, X_row_max, N)
    ct.launch(stream, grid, row_max_kernel, row_max_args)
    # exp_sub_kernel()の引数
    exp_sub_args = (X, X_row_max, X_exp, N)
    ct.launch(stream, grid, exp_sub_kernel, exp_sub_args)
    # sum_and_div_kernel()の引数
    sum_and_div_args = (X_exp, Out, N)
    ct.launch(stream, grid, sum_and_div_kernel, sum_and_div_args)
    return Out
