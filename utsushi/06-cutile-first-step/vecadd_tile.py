# このファイルは写経用で、元のコードは chapters/part2/06-cutile-first-step/code/vecadd_tile.py です。
# 「# ── 写経 6.1-1 ベクトル加算のカーネル: 担当するタイルを読み、足して書き戻す ──」から「# ── 写経 6.1-1 ここまで ──」までが、本文の「# 6.1-1 ベクトル加算のカーネル: 担当するタイルを読み、足して書き戻す」を持つ枠にあたります。
# 「pass  # 書いたらこの行を消す」の行を、枠の番号の行の次の行から枠の終わりまでの行で置き換えます。
# 印のあいだに最初から在る行(デコレータ・def の行・docstring・引数の閉じ括弧)と、印の外の行は書きません。
"""ベクトル加算のカーネルと、グリッドを決めて起動する関数。"""

import argparse
import cuda.tile as ct
import torch

# タイルの大きさの既定値（1タイルあたりの要素数・2のべき乗）
DEFAULT_TILE_SIZE = 256


@ct.kernel
def vector_add(vector_a, vector_b, vector_out, TILE_SIZE: ct.Constant[int]):
    # ── 写経 6.1-1 ベクトル加算のカーネル: 担当するタイルを読み、足して書き戻す ──
    pass  # 書いたらこの行を消す
    # ── 写経 6.1-1 ここまで ──


def vecadd(vector_a, vector_b, tile_size=DEFAULT_TILE_SIZE):
    """vector_aとvector_bを要素ごとに足した配列を返す。

    vector_a・vector_b: 1次元の同じ長さのFP32配列
    tile_size: 1タイルあたりの要素数（2のべき乗）
    戻り値: vector_aと同じshape・dtypeの配列
    """
    # ── 写経 6.1-2 ベクトル加算の起動: グリッドを決めてカーネルを起動する ──
    pass  # 書いたらこの行を消す
    # ── 写経 6.1-2 ここまで ──


def main():
    parser = argparse.ArgumentParser()
    # 配列の要素数の既定値は2の20乗（1,048,576）
    parser.add_argument("--num-elements", type=int, default=1_048_576)
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    args = parser.parse_args()

    # GPU上に入力用の配列を2本作成（既定のFP32）
    vector_a = torch.rand(args.num_elements, device="cuda")
    vector_b = torch.rand(args.num_elements, device="cuda")

    # 自作のカーネルでベクトル加算を実行
    actual = vecadd(vector_a, vector_b, tile_size=args.tile_size)

    # PyTorchの加算結果と照合する
    # 許容誤差はPyTorchのFP32の既定値（rtol=1.3e-6・atol=1e-5）を流用する
    # 誤差が許容誤差を超えると、ずれた要素の数と最大の差を示す例外で止まる
    torch.testing.assert_close(actual, vector_a + vector_b)

    # ブロックの数: 要素数をタイルの大きさで割って切り上げる
    num_tiles = ct.cdiv(args.num_elements, args.tile_size)
    print(
        f"要素数: {args.num_elements} | "
        f"タイルサイズ: {args.tile_size} | "
        f"タイル数: {num_tiles} 枚 | "
        "PyTorchの加算と一致"
    )


if __name__ == "__main__":
    main()
