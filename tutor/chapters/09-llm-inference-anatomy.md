# 第 9 章 LLM 推論の仕組み

- 本文: `book/09-llm-inference-anatomy.md`（Web: https://zenn.dev/bobtk/books/gpu-sensei-cutile-python/viewer/llm-inference-anatomy ）

## 節

- 9.1 次トークンの予測
- 9.2 トークン1つのAttention
- 9.3 Attentionの行列表現
- 9.4 マルチヘッドとGQA
- 9.5 生成のループとKVキャッシュ
- 9.6 prefillとdecode
- 参考文献

## この章で説明する用語

- 隠れ次元（hidden dimension）（9.1 次トークンの予測）
- ロジット（logits）（9.1 次トークンの予測）
- 射影（projection）（9.2 トークン1つのAttention）
- ヘッド（head）（9.2 トークン1つのAttention）
- スコア行列（score matrix）（9.3 Attentionの行列表現）
- 因果マスク（causal mask）（9.3 Attentionの行列表現）
- 確率行列（probability matrix）（9.3 Attentionの行列表現）
- Multi-Head Attention（MHA）（9.4 マルチヘッドとGQA）
- Grouped-Query Attention（GQA）（9.4 マルチヘッドとGQA）
- KVキャッシュ（KV cache）（9.5 生成のループとKVキャッシュ）
- prefill（9.6 prefillとdecode）
- decode（9.6 prefillとdecode）

## 図

- 図9.1 次トークンの予測の流れ。上から下へ、同じ構成の層を$L$回繰り返して次の1トークンを選ぶ（9.1 次トークンの予測）
- 図9.2 1トークンのqをヘッドに分ける（9.2 トークン1つのAttention）
- 図9.3 1トークンの流れ（9.2 トークン1つのAttention）
- 図9.4 6つの行列とマスク（9.3 Attentionの行列表現）
- 図9.5 ヘッドへの分割と出力の連結（1トークン分）（9.4 マルチヘッドとGQA）
- 図9.6 MHAにおけるQ・K・Vのヘッドの構成。Qのヘッド1本にK・Vのヘッド1本ずつが対応する（9.4 マルチヘッドとGQA）
- 図9.7 GQAにおけるQ・K・Vのヘッドの構成の例。Qのヘッド4本でK・Vのヘッド1本を共有する（9.4 マルチヘッドとGQA）
- 図9.8 KVキャッシュなしでは、ナイーブな生成ループで1トークン進めるときにN+t行すべてを計算し直す（9.5 生成のループとKVキャッシュ）
- 図9.9 KVキャッシュありでは、新しく追加された1トークン分の行だけを計算し、過去の行はキャッシュから読む（9.5 生成のループとKVキャッシュ）
- 図9.10 prefillとdecodeの流れ。prefillはプロンプトを1回で通し、decodeは選んだトークンを次の入力に渡して1トークンずつ繰り返す（9.6 prefillとdecode）
