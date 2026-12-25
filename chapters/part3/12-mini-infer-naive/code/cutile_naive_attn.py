"""Transformersに登録して使う、ナイーブなAttentionのモジュール。

第6章の行列積に行列の枚数の軸を足したカーネルと、
第8章のsoftmaxを並べ、SとPをカーネル起動の境目でグローバルメモリに置く。
"""

# 12.3-1 モジュールとカーネルをimportし、定数の型を定義する
import math

import cuda.tile as ct
import torch

# 第8章の融合したsoftmaxのカーネル
from gpusensei.ch08.softmax_fused_tile import fused_softmax_kernel

# コンパイル時に決まる定数の型
ConstInt = ct.Constant[int]
ConstBool = ct.Constant[bool]

# Sを分割するタイルの行数（Sの行はQのトークン）
TILE_M = 64
# Sを分割するタイルの列数（Sの列はKのトークン）
TILE_N = 64


def attention(Q, K, V):
    """GQAのAttentionを計算してOutを返す。

    Q: shapeは [1, num_q_heads, seq_len_q, head_dim]
    K・V: shapeは [1, num_kv_heads, seq_len_kv, head_dim]
    軸は順に:
      0: バッチ（常に1）
      1: ヘッド（Qはnum_q_heads、K・Vはnum_kv_heads）
      2: トークン（Qはseq_len_q、K・Vはseq_len_kv）
      3: ヘッド次元（head_dim）
    戻り値: Out、shapeは [1, num_q_heads, seq_len_q, head_dim]
    """
    # 12.3-2 S・P・Outを確保し、Q・K・Vとともに行列積に渡すshapeにする

    _, num_q_heads, seq_len_q, head_dim = Q.shape
    _, num_kv_heads, seq_len_kv, _ = K.shape

    # 1/√dの倍率（dはヘッド次元 head_dim）
    qk_scale = 1.0 / math.sqrt(head_dim)

    # 因果マスクを掛けるかどうかのフラグ
    # - prefill（seq_len_q > 1）: Qより後ろのKに因果マスクを掛けるためTrue
    # - decode（seq_len_q == 1）: 最後の1トークンが過去の全Kを参照するためFalse
    is_causal = seq_len_q > 1

    # S（Q Kᵀの結果）とP（softmaxの結果）をbfloat16で確保する
    # バッチの軸を除いた3次元にする
    S = torch.empty((num_q_heads, seq_len_q, seq_len_kv),
                    dtype=Q.dtype, device="cuda")
    P = torch.empty((num_q_heads, seq_len_q, seq_len_kv),
                    dtype=Q.dtype, device="cuda")
    # 出力OutをQと同じshape・型で、並びが詰まった配列として確保する
    # torch.empty_likeを使うとprefillのQの並びを引き継ぎ、Out.viewがエラーになる
    Out = torch.empty(Q.shape, dtype=Q.dtype, device="cuda")

    # K/Vのヘッド1本を共有するQのヘッドの本数（LLM-jp-4.2 8Bでは32 ÷ 8 = 4本）
    query_group_size = num_q_heads // num_kv_heads
    # 共有するQのヘッドを縦に並べたときの行数
    num_grouped_rows = query_group_size * seq_len_q
    # 同じK・Vを共有するQのヘッドを縦に並べる
    # Q_grouped: [num_kv_heads, num_grouped_rows, head_dim]
    Q_grouped = Q.reshape(num_kv_heads, num_grouped_rows, head_dim)

    # Kからバッチの軸を除いた [num_kv_heads, seq_len_kv, head_dim] を作る
    K_heads = K.reshape(num_kv_heads, seq_len_kv, head_dim)
    # Kのトークンとヘッド次元の軸を入れ替えてKᵀを作る（コピーは起きない）
    K_transposed = K_heads.transpose(1, 2)
    # Vからバッチの軸を除いた [num_kv_heads, seq_len_kv, head_dim] を作る
    V_heads = V.reshape(num_kv_heads, seq_len_kv, head_dim)

    # S・P・Outと同じメモリを縦に並べたshapeで見るviewを作る（コピーしない）
    S_grouped = S.view(num_kv_heads, num_grouped_rows, seq_len_kv)
    P_grouped = P.view(num_kv_heads, num_grouped_rows, seq_len_kv)
    Out_grouped = Out.view(num_kv_heads, num_grouped_rows, head_dim)

    # 12.3-3 カーネル起動1: S = Q Kᵀ（batch_matmul_kernel）
    stream = torch.cuda.current_stream()
    # S_groupedの行（num_grouped_rows）をTILE_M行ずつに分割したタイルの数
    num_grouped_row_tiles = ct.cdiv(num_grouped_rows, TILE_M)
    # Sの列（seq_len_kv）をTILE_N列ずつに分割したタイルの数
    num_s_col_tiles = ct.cdiv(seq_len_kv, TILE_N)
    # グリッド: K/Vのヘッド数（行列の枚数） × 行タイル数 × 列タイル数
    qk_matmul_grid = (num_kv_heads, num_grouped_row_tiles, num_s_col_tiles)
    # batch_matmul_kernel()の引数
    # 足し込む軸はヘッド次元（head_dim）の全部なので、TILE_Kにhead_dimを渡す
    qk_matmul_args = (Q_grouped, K_transposed, S_grouped,
                      TILE_M, TILE_N, head_dim)
    ct.launch(stream, qk_matmul_grid, batch_matmul_kernel, qk_matmul_args)

    # 12.3-5 カーネル起動2: Sに1/√dを掛けてマスクする

    # Sの行（seq_len_q）をTILE_M行ずつに分割したタイルの数
    num_s_row_tiles = ct.cdiv(seq_len_q, TILE_M)
    # グリッド: Qのヘッド数 × Sの行タイル数 × Sの列タイル数
    scale_mask_grid = (num_q_heads, num_s_row_tiles, num_s_col_tiles)
    # scale_mask_kernel()の引数
    scale_mask_args = (S, qk_scale, is_causal, TILE_M, TILE_N)
    ct.launch(stream, scale_mask_grid, scale_mask_kernel, scale_mask_args)

    # 12.3-7 カーネル起動3: P = softmax(S′)（配列はS。第8章のsoftmax）

    # 1行を1つのブロックで処理するため、Sの総行数をグリッドの大きさにする
    num_softmax_rows = num_q_heads * seq_len_q
    # タイルの幅は2のべき乗に限られるため、seq_len_kv以上の最小の2のべき乗を使う
    # 行の端からはみ出した分は、fused_softmax_kernelが −∞ で埋めて読む
    softmax_tile_n = 2 ** math.ceil(math.log2(seq_len_kv))
    # SとPを [num_q_heads × seq_len_q, seq_len_kv] の2次元に見せる（view）
    S_rows = S.view(-1, seq_len_kv)
    P_rows = P.view(-1, seq_len_kv)
    softmax_grid = (num_softmax_rows,)
    # fused_softmax_kernel()の引数
    softmax_args = (S_rows, P_rows, softmax_tile_n)
    ct.launch(stream, softmax_grid, fused_softmax_kernel, softmax_args)

    # 12.3-8 カーネル起動4: Out = P V（batch_matmul_kernel）

    # Out_groupedの列（head_dim）を1枚のタイルで処理するため、列タイルの数は1
    num_out_col_tiles = 1
    # グリッド: K/Vのヘッド数 × Out_groupedの行タイル数 × 列タイル数（1）
    pv_matmul_grid = (num_kv_heads, num_grouped_row_tiles, num_out_col_tiles)
    # batch_matmul_kernel()の引数
    # カーネルのTILE_K（足し込むKのトークン軸）にはTILE_Nを渡す
    # カーネルのTILE_N（出力の列軸）にはhead_dimを渡す
    pv_matmul_args = (P_grouped, V_heads, Out_grouped, TILE_M, head_dim, TILE_N)
    ct.launch(stream, pv_matmul_grid, batch_matmul_kernel, pv_matmul_args)
    return Out


@ct.kernel
def scale_mask_kernel(S, qk_scale, CAUSAL: ConstBool,
                      TILE_M: ConstInt, TILE_N: ConstInt):
    # 12.3-6 Sのタイルに1/√dを掛け、因果マスクの位置を −∞ にする

    # S: shapeは [num_q_heads, seq_len_q, seq_len_kv]
    # qk_scale: Pythonのfloat
    # グリッドから、担当するQのヘッド・行タイル・列タイルの番号を取る
    head_idx = ct.bid(0)
    s_row_tile_idx = ct.bid(1)
    s_col_tile_idx = ct.bid(2)
    # Sは3次元のまま、1ヘッド分のタイル [1, TILE_M, TILE_N] を読む
    # 端のタイルがSからはみ出した分は0で埋めて読み、書き戻すときに捨てられる
    s = ct.load(
        S, index=(head_idx, s_row_tile_idx, s_col_tile_idx),
        shape=(1, TILE_M, TILE_N), padding_mode=ct.PaddingMode.ZERO
    )
    # 先頭のQのヘッドの軸（長さ1）を落とし、2次元 [TILE_M, TILE_N] にする
    s = s.reshape((TILE_M, TILE_N))
    # タイルsの各要素に1/√dの倍率を掛ける（結果はFP32になる）
    s = s * qk_scale

    # prefill（CAUSALが真）では、Qより後ろのKのトークンに因果マスクを掛ける
    if CAUSAL:
        # このタイルの先頭の行に対応するQのトークンの番号を求める
        q_token_start = s_row_tile_idx * TILE_M
        # 各行に対応するQのトークンの番号を1次元配列 [TILE_M] で作る
        q_token_idx = ct.arange(TILE_M, dtype=ct.int32, start=q_token_start)
        # Kの番号と要素ごとに比べるため、列の軸を加えて [TILE_M, 1] にする
        q_token_idx = ct.expand_dims(q_token_idx, 1)
        # 横にTILE_N列へ広げて、タイルのshape [TILE_M, TILE_N] にそろえる
        q_token_idx = ct.broadcast_to(q_token_idx, (TILE_M, TILE_N))

        # このタイルの先頭の列に対応するKのトークンの番号を求める
        k_token_start = s_col_tile_idx * TILE_N
        # 各列に対応するKのトークンの番号を1次元配列 [TILE_N] で作る
        k_token_idx = ct.arange(TILE_N, dtype=ct.int32, start=k_token_start)
        # Kの番号にも、Qの番号と比べるため行の軸を加えて [1, TILE_N] にする
        k_token_idx = ct.expand_dims(k_token_idx, 0)
        # 縦にTILE_M行へ広げて、Qと同じshape [TILE_M, TILE_N] にそろえる
        k_token_idx = ct.broadcast_to(k_token_idx, (TILE_M, TILE_N))

        # Qのトークン番号がKのトークン番号以上の位置を残すマスクを作る
        mask = q_token_idx >= k_token_idx
        # 因果マスクを掛ける位置に入れる −∞ のタイルを作る
        neg_inf = ct.full((TILE_M, TILE_N), -math.inf, dtype=s.dtype)
        # 残す位置はsの値、因果マスクの位置は −∞（softmaxで0になる）を選ぶ
        s = ct.where(mask, s, neg_inf)

    # Sと同じ3次元のshape [1, TILE_M, TILE_N] に戻す
    s = s.reshape((1, TILE_M, TILE_N))
    # FP32になった結果をSの型（bfloat16）へ戻し、Sの同じ位置へ書き戻す
    ct.store(S, index=(head_idx, s_row_tile_idx, s_col_tile_idx),
             tile=s.astype(S.dtype))


@ct.kernel
def batch_matmul_kernel(
    A, B, C,
    TILE_M: ct.Constant[int], TILE_N: ct.Constant[int],
    TILE_K: ct.Constant[int]
):
    # 12.3-4 第6章のmatmul_kernelに、行列の枚数の軸を足した行列積

    # A: 入力行列、shapeは [枚数, M, K]
    # B: 入力行列、shapeは [枚数, K, N]
    # C: 出力行列、shapeは [枚数, M, N]

    # --------------------------------------------------
    # 第6章からの変更点:
    # 担当するK/Vのヘッドの行列番号と、Cのタイル位置を取る
    matrix_idx = ct.bid(0)
    c_row_tile_idx = ct.bid(1)
    c_col_tile_idx = ct.bid(2)
    # --------------------------------------------------

    # 積和を累積するFP32のタイルを0で用意する
    acc = ct.full((TILE_M, TILE_N), 0.0, dtype=ct.float32)

    # KをTILE_Kずつに分割したタイルの枚数（ループの回数）
    num_k_tiles = ct.cdiv(A.shape[-1], TILE_K)

    # K方向のループ: AとBのタイルを読み、積和する
    for k in range(num_k_tiles):
        # --------------------------------------------------
        # 第6章からの変更点:
        # ct.mmaに渡すため、AとBを3次元で読み、枚数の軸を落として2次元へ直す

        # 積和の結果を変えないよう、Kの端のはみ出しは0で埋めて読む
        # Aのタイル [1, TILE_M, TILE_K]
        a_tile = ct.load(
            A, index=(matrix_idx, c_row_tile_idx, k),
            shape=(1, TILE_M, TILE_K),
            padding_mode=ct.PaddingMode.ZERO
        )
        a_tile = a_tile.reshape((TILE_M, TILE_K))

        # Bのタイル [1, TILE_K, TILE_N]
        b_tile = ct.load(
            B, index=(matrix_idx, k, c_col_tile_idx),
            shape=(1, TILE_K, TILE_N),
            padding_mode=ct.PaddingMode.ZERO
        )
        b_tile = b_tile.reshape((TILE_K, TILE_N))
        # --------------------------------------------------

        # --------------------------------------------------
        # 第6章からの変更点:
        # bfloat16のままTensor Coreで掛けるため、第6章のTF32への変換を外す
        # --------------------------------------------------

        # a_tileとb_tileの積をaccへ足し込む（Tensor Coreの命令）
        acc = ct.mma(a_tile, b_tile, acc)

    # --------------------------------------------------
    # 第6章からの変更点:
    # 枚数の軸を3次元へ戻し、FP32のaccをCの型（bfloat16）へ変換して書く
    # Cの端からはみ出した要素はct.storeが捨てる
    ct.store(
        C, index=(matrix_idx, c_row_tile_idx, c_col_tile_idx),
        tile=acc.reshape((1, TILE_M, TILE_N)).astype(C.dtype)
    )
    # --------------------------------------------------


def forward(module, query, key, value, attention_mask, **kwargs):
    """TransformersのAttention層から呼ばれるAttention関数。

    引数の並びはTransformersのAttention層が指定する。
    query: Q、shapeは [1, num_q_heads, seq_len_q, head_dim]
    key・value: KとV、shapeは [1, num_kv_heads, seq_len_kv, head_dim]
    attention_mask: カーネル側で因果マスクを掛けるため使わない
    module・**kwargs（dropout・scalingなど）: 使わない
    戻り値: (出力, None)。出力のshapeは [1, seq_len_q, num_q_heads, head_dim]
    """
    # 12.2-2 attentionを呼び、軸を入れ替えて返す
    Out = attention(query, key, value)

    # 第2戻り値（softmaxの結果）は推論で使わないためNoneを返す
    return Out.transpose(1, 2), None


if __name__ == "__main__":
    # 12.4-1 単体の突き合わせ: モデルと同じshapeの乱数でSDPAと比べる
    import torch.nn.functional as F
    from gpusensei.mini_infer import config

    # 何度実行しても同じ入力になるよう、乱数の種を固定する
    torch.manual_seed(0)

    # 確かめる (seq_len_q, seq_len_kv) の4組
    # - (17, 17): prefillでトークン数がタイル1枚（64）に満たない場合
    # - (128, 128): prefillでタイル（64）で割り切れる場合
    # - (4_097, 4_097): prefillで端のタイルがはみ出す場合
    #   （softmaxが読む幅が8,192に切り上がり、約半分が −∞ の埋めになる）
    # - (1, 4_097): decode（Qのトークンが1個）で端のタイルがはみ出す場合
    cases = [(17, 17), (128, 128), (4_097, 4_097), (1, 4_097)]
    for seq_len_q, seq_len_kv in cases:
        # 推論と同じ並びのQ・K・Vをconfig.pyの諸元で乱数生成する
        # - Q: prefillで軸を入れ替えた並びを再現するため、転置してから渡す
        # - K・V: 推論でも並びが詰まっているため、そのままの並びで作る
        Q = torch.randn(1, seq_len_q, config.NUM_Q_HEADS, config.HEAD_DIM,
                        device="cuda", dtype=torch.bfloat16)
        Q = Q.transpose(1, 2)
        K = torch.randn(1, config.NUM_KV_HEADS, seq_len_kv, config.HEAD_DIM,
                        device="cuda", dtype=torch.bfloat16)
        V = torch.randn(1, config.NUM_KV_HEADS, seq_len_kv, config.HEAD_DIM,
                        device="cuda", dtype=torch.bfloat16)

        # 因果マスクの有無を決める（prefillだけTrue、decodeはFalse）
        is_causal = seq_len_q > 1

        # PyTorchの既製のSDPAで参照用の出力を求める
        # enable_gqa=Trueにすると、K/VのヘッドをQのヘッド数まで複製せずに渡せる
        expected = F.scaled_dot_product_attention(
            Q, K, V, is_causal=is_causal, enable_gqa=True)

        # 自作のattentionの出力とSDPAの出力の差が許容誤差に収まるかを確かめる
        # 許容誤差はbfloat16の刻み（値が2〜4のとき2**-6）の3倍にする
        torch.testing.assert_close(attention(Q, K, V), expected,
                                   atol=3 * 2**-6, rtol=0)
        print(f"seq_len_q={seq_len_q:>4} seq_len_kv={seq_len_kv:>4}: "
              "PyTorchのSDPAと一致（許容誤差 atol=3 * 2**-6）")
