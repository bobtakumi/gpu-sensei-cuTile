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
    # 14.4-1 タイルごとに更新する変数を初期化する
    seq_len, head_dim = V.shape

    # 処理したタイルまでの最大値を保持する
    m_i = -np.inf
    # 処理したタイルまでの指数の総和を保持する
    l_i = 0.0
    # 総和で割る前の出力（長さhead_dimのベクトル）を保持する
    o_i = np.zeros(head_dim)

    # 14.4-2 タイルごとに最大値・総和・出力を更新し、最後に総和で割る
    for tile_start in range(0, seq_len, tile_size):
        # 処理中のタイルbに対応するsと行列Vの行を切り出す
        tile_end = tile_start + tile_size
        s_tile = s[tile_start:tile_end]
        V_tile = V[tile_start:tile_end]

        # 式 (14.6): 処理中のタイルを含めた最大値m_newを求める
        m_new = max(m_i, np.max(s_tile))
        # 式 (14.7)・(14.8): 直前のタイルまでの値に掛ける補正係数alphaを求める
        alpha = np.exp(m_i - m_new)
        # 式 (14.7)・(14.8): 各要素の指数を計算する（shapeは [tile_size]）
        p_tile = np.exp(s_tile - m_new)

        # 式 (14.7): 指数の総和l_iにalphaを掛けてp_tileの和を足す
        l_i = l_i * alpha + np.sum(p_tile)
        # 式 (14.8): 出力o_iにalphaを掛けてp_tileとV_tileの積を足す
        o_i = o_i * alpha + p_tile @ V_tile
        # 次のタイルではm_newを直前の最大値として使う
        m_i = m_new

    # 式 (14.9): 総和で割る前の出力o_iを指数の総和l_iで1回だけ割る
    return o_i / l_i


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
