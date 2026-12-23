# 第 13 章 推論パイプラインのプロファイリング

- 本文: https://zenn.dev/bobtk/books/gpu-sensei-cutile-python/viewer/infer-profile

## 節

- 13.1 prefillのカーネル時間の内訳
- 13.2 ナイーブなAttentionのDRAMへのリクエスト量
	- 13.2.1 カーネル起動ごとの読み書きの量
	- 13.2.2 SとPの往復が占める割合
	- 13.2.3 カーネル起動ごとの所要時間
- 13.3 decode 1ステップのカーネル時間の内訳
- 13.4 系列長を伸ばしたときの実行時間とメモリ使用量
- 参考文献

## 図

- 図13.1 prefill 1ステップのカーネル時間の内訳（ナイーブな実装）（13.1 prefillのカーネル時間の内訳）
- 図13.2 ナイーブなAttentionの4回のカーネル起動が読み書きする配列と回数（13.2.1 カーネル起動ごとの読み書きの量）
- 図13.3 ナイーブなAttentionの4回のカーネル起動ごとの所要時間（4,096トークン）（13.2.3 カーネル起動ごとの所要時間）
- 図13.4 decode 1ステップのカーネル時間の内訳（ナイーブな実装・4,096トークン）（13.3 decode 1ステップのカーネル時間の内訳）
- 図13.5 sdpaとナイーブな実装のprefillの所要時間（8,192トークン）（13.4 系列長を伸ばしたときの実行時間とメモリ使用量）
- 図13.6 1層分のSとPを合わせた大きさとGB10のメモリ全体（ナイーブな実装）（13.4 系列長を伸ばしたときの実行時間とメモリ使用量）

## 番号つきの枠

| 枠 | 見出し | 掲載コード |
|---|---|---|
| 13.2-1 | ナイーブなAttentionの1回分の呼び出し | `chapters/part4/13-infer-profile/code/naive_attention_once.py` |

## コマンドと出力例

出力例はDGX Sparkのものです。時間や速さの値は環境で変わります。

### 13.1 prefillのカーネル時間の内訳

```bash
cd ~/gpu-sensei-cuTile
python mini-infer/profile_step.py prefill
```

```
Identifier: "BookValues"
DisplayName: "本文で確かめる値"
Header {
  Metrics {
    Label: "時間"
    Name: "gpu__time_duration.sum"
  }
  Metrics {
    Label: "DRAMへのリクエスト量"
    Name: "lts__t_bytes.sum"
  }
}
```

### 13.2.3 カーネル起動ごとの所要時間

```bash
cd ~/gpu-sensei-cuTile/chapters/part4/13-infer-profile/code
ncu --section-folder sections --section BookValues python naive_attention_once.py
```

### 13.3 decode 1ステップのカーネル時間の内訳

```bash
cd ~/gpu-sensei-cuTile
python mini-infer/profile_step.py decode
```

### 13.4 系列長を伸ばしたときの実行時間とメモリ使用量

```bash
free -m
```

### 13.4 系列長を伸ばしたときの実行時間とメモリ使用量

```bash
python mini-infer/bench_speed.py
```
