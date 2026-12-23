"""融合した実装のSoftmax。1つのカーネルでSoftmaxを計算する。"""

import cuda.tile as ct
import torch


@ct.kernel
def fused_softmax_kernel(X, Out, N: ct.Constant[int]):
    # 8.4-1 融合した実装: 1行を1枚のタイルで読み、Softmaxを計算してOutへ書く
    # X・Out: 2次元の入出力行列、shapeは [M, 列数]
    # N: タイルの幅（列数以上の2のべき乗）

    # このブロックが処理する行の番号
    row_idx = ct.bid(0)

    # 1行を [1, N] のタイル1枚で読むため、列の方向のタイル番号は0にする
    # 列数より広い幅Nが渡されたとき、配列の端からはみ出した分は−∞で埋める
    # exp(-∞) は0なので、埋め値は行の最大値にも指数の総和にも影響しない
    row = ct.load(
        X, index=(row_idx, 0), shape=(1, N),
        padding_mode=ct.PaddingMode.NEG_INF
    )

    # 丸め誤差を抑えるため、入力の型によらず最大値から割り算までFP32で計算する
    row_fp32 = row.astype(ct.float32)

    # 列の軸（axis=-1）で最大値を求め、keepdims=Trueで [1, 1] を保つ
    row_max = ct.max(row_fp32, axis=-1, keepdims=True)
    # 式 (8.1) の分子: 最大値を各要素から引いて指数を取る
    exp_shifted = ct.exp(row_fp32 - row_max)

    # 式 (8.1) の分母: 行ごとの指数の総和を求める
    row_sum = ct.sum(exp_shifted, axis=-1, keepdims=True)
    # 分子をその行の総和で割って正規化する
    output_tile = exp_shifted / row_sum

    # FP32で計算した結果を出力配列Outの型に戻して書き込む
    # ct.storeはFP32より狭い型の配列へ暗黙に変換せずコンパイルで止まる
    ct.store(Out, index=(row_idx, 0), tile=output_tile.astype(Out.dtype))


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
