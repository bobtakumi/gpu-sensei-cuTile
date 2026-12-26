# Part 3 LLM 推論と Attention

Part 3では、LLMの推論が何を計算しているかを、Attentionを中心に数式と計算量の両面から解説します。さらに、Attentionを差し替えられる推論コードを動かし、数式どおりに実装したAttention（以後、ナイーブなAttentionと呼びます）をcuTile Pythonで実装したカーネルを、推論コードに組み込むまでを解説します。
