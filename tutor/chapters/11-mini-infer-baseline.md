# 第 11 章 mini-infer

- 本文: `book/11-mini-infer-baseline.md`（Web: https://zenn.dev/bobtk/books/gpu-sensei-cutile-python/viewer/mini-infer-baseline ）

## 節

- 11.1 mini-inferと推論の速さの測り方
- 11.2 mini-inferの構成と差し替えの位置
- 11.3 差し込むAttentionの要件
- 11.4 既製のSDPAによる基準の計測
- 11.5 カーネルの記録と内訳
- 参考文献

## この章で説明する用語

- mini-infer（11.1 mini-inferと推論の速さの測り方）
- 貪欲法（greedy decoding）（11.1 mini-inferと推論の速さの測り方）
- `torch.profiler`（11.1 mini-inferと推論の速さの測り方）

## 図

- 図11.1 mini-inferが1回の生成で行う処理の全体（11.2 mini-inferの構成と差し替えの位置）
- 図11.3 11.4-1のmeasureが時刻を取る位置（11.4 既製のSDPAによる基準の計測）
- 図11.4 prefillでモデルに渡るテンソルのshapeとKVキャッシュ（11.4-2）（11.4 既製のSDPAによる基準の計測）
- 図11.5 decode_stepの3ステップ目でモデルに渡るテンソルのshapeとKVキャッシュ（11.4-4）（11.4 既製のSDPAによる基準の計測）

## 番号つきの枠

| 枠 | 見出し | 掲載コード |
|---|---|---|
| 11.2-1 | エンジンとpromptを用意し、NUM_REPEATS回測る | `mini-infer/bench_speed.py` |
| 11.2-2 | 使うAttentionとpromptの長さ | `mini-infer/config.py` |
| 11.2-3 | 名前で選んだAttentionで動くモデルをGPUに読み込む | `mini-infer/engine.py` |
| 11.4-1 | prefillの時間（秒）とdecodeの速さ（tokens/sec）を測る | `mini-infer/bench_speed.py` |
| 11.4-2 | prompt全体（prompt_ids）を1回で通し、最初のトークンを選ぶ | `mini-infer/engine.py` |
| 11.4-3 | prefillが選んだトークンに続けてdecode_stepをnum_steps回繰り返す | `mini-infer/engine.py` |
| 11.4-4 | 直前のトークンとKVキャッシュから次のトークンを選ぶ | `mini-infer/engine.py` |
| 11.5-1 | Attentionのカーネルの名前 | `mini-infer/config.py` |
| 11.5-2 | prefillかdecodeの1ステップだけをtorch.profilerで記録する | `mini-infer/profile_step.py` |
| 11.5-3 | 記録したカーネルを名前で3つに分け、時間を合計する | `mini-infer/profile_step.py` |
| 12.2-1 | モジュールを読み込み、forwardをTransformersに登録する | `mini-infer/engine.py` |

## コマンドと出力例

出力例はDGX Sparkのものです。時間や速さの値は環境で変わります。

### 11.4 既製のSDPAによる基準の計測

```bash
cd ~/gpu-sensei-cuTile
python mini-infer/bench_speed.py
```

```
Attention: sdpa / prompt: 6 トークン
Run 1: prefill 0.0761 秒, decode 12.93 tokens/sec
Run 2: prefill 0.0765 秒, decode 12.93 tokens/sec
Run 3: prefill 0.0776 秒, decode 12.90 tokens/sec
広がるのは、

- 静かな湖面に映る山々
- 朝日の光が水面にキラキラと跳ねる様子

です。
…
```

### 11.5 カーネルの記録と内訳

```bash
python mini-infer/profile_step.py decode
```

```
decodeの1ステップ: sdpa / prompt 6 トークン / カーネルの合計 75.411 ms
  Attention: 0.167 ms (0.2%)
  線形層: 73.861 ms (97.9%)
  それ以外: 1.383 ms (1.8%)
```
