# このファイルは写経用で、元のコードは chapters/part4/14-flash-attention-idea/code/online_softmax.py です。
# 「# ── 写経 14.3-1 タイルごとに更新する変数を初期化する ──」から「# ── 写経 14.3-1 ここまで ──」までが、本文の「# 14.3-1 タイルごとに更新する変数を初期化する」を持つ枠にあたります。
# 「pass  # 書いたらこの行を消す」の行を、枠の番号の行の次の行から枠の終わりまでの行で置き換えます。
# 印のあいだに最初から在る行(デコレータ・def の行・docstring・引数の閉じ括弧)と、印の外の行は書きません。
"""オンラインSoftmaxの出力がsoftmaxの3つの手順と一致するか確かめる。"""

import numpy as np


def attention_row_three_steps(s, V):
    """softmaxの3つの手順と式 (14.1) で出力を計算して返す。

    s: スコア行列の1行、shapeは [seq_len]
    V: 行列V、shapeは [seq_len, head_dim]
    戻り値: 出力O_i、shapeは [head_dim]
    """
    # 手順1: 行全体のスコアの最大値を求める
    m_row = np.max(s)
    # オーバーフローを防ぐため最大値を引いて指数を計算する（総和で割る前の値）
    p = np.exp(s - m_row)
    # 手順2: 指数の総和を求める
    l_row = np.sum(p)
    # 手順3・式 (14.1): 総和で割って確率を求め、行列Vと掛けて出力を返す
    return (p / l_row) @ V


def online_softmax(s, V, tile_size):
    """sと行列Vをtile_size行ずつ処理し、オンラインSoftmaxで出力を計算する。

    s: スコア行列の1行、shapeは [seq_len]
    V: 行列V、shapeは [seq_len, head_dim]
    tile_size: タイルの行数
    戻り値: 出力O_i、shapeは [head_dim]
    """
    # ── 写経 14.3-1 タイルごとに更新する変数を初期化する ──
    pass  # 書いたらこの行を消す
    # ── 写経 14.3-1 ここまで ──

    # ── 写経 14.3-2 タイルごとに最大値・総和・出力を更新し、最後に総和で割る ──
    pass  # 書いたらこの行を消す
    # ── 写経 14.3-2 ここまで ──


def main():
    # スクリプトを実行するたびに同じ乱数になるよう、乱数の種を固定する
    np.random.seed(42)
    # sと行列Vの系列長（トークン数）を表す
    SEQ_LEN = 4_096
    # 行列Vのヘッド次元（列数）を表す
    HEAD_DIM = 128
    # タイルの行数を表す
    TILE_SIZE = 64

    # 補正の計算を確かめるため、sは標準偏差5の乱数にしてalphaを1から離す
    s = np.random.randn(SEQ_LEN) * 5.0
    # shapeが [SEQ_LEN, HEAD_DIM] の行列Vを生成する
    V = np.random.randn(SEQ_LEN, HEAD_DIM)

    # softmaxの3つの手順と式 (14.1) で計算した出力と比べる
    expected = attention_row_three_steps(s, V)
    actual = online_softmax(s, V, TILE_SIZE)
    # 許容誤差はNumPyの既定（rtol=1e-7）を使う
    np.testing.assert_allclose(actual, expected)
    print("オンラインSoftmaxの出力は、3つの手順の出力と一致しました。")

if __name__ == "__main__":
    main()
