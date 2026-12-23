"""promptの文をトークン列にする。"""

from pathlib import Path

# promptの文のファイルを置くディレクトリ（このファイルの隣のprompts）
PROMPTS_DIR = Path(__file__).parent / "prompts"


def load_prompt(engine, num_tokens):
    """promptのトークン列 [1, トークン数] を返す。
    num_tokensがNoneならshort.txtの文の全部を、
    整数ならlong.txtの文の先頭からnum_tokens個のトークンを使う。
    """
    if num_tokens is None:
        short_path = PROMPTS_DIR / "short.txt"
        # ファイルの末尾の改行を除く（残すと改行が1トークン増える）
        text = short_path.read_text().strip()
        return engine.text_to_ids(text)
    long_path = PROMPTS_DIR / "long.txt"
    text = long_path.read_text()
    return engine.text_to_ids(text)[:, :num_tokens]
