"""One plain prompt for every item: state, question, lettered options. The answer is read from the letter-token
distribution at the first answer position (one pass), or at the first position after the thought (thinking mode).

Labels: A-Z, then a-z, then 0-9 (up to 62 options).
item = {"state": str, "question": str, "options": [str, ...], "gold": int}
"""
from pipeline.common import LABELS

INSTR = "Answer with the label of the best option."


def user_text(item):
    opts = "\n".join(f"{LABELS[i]}. {o}" for i, o in enumerate(item["options"]))
    state = item["state"].strip()
    head = f"{state}\n\n" if state else ""
    return f"{head}Question: {item['question'].strip()}\n\nOptions:\n{opts}\n\n{INSTR}"


def prefix(tok, item, think):
    """Chat prefix up to the answer (think=False) or up to the start of the thought (think=True)."""
    return tok.apply_chat_template([{"role": "user", "content": user_text(item)}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=think)


def letter_ids(tok, k):
    ids = [tok.encode(LABELS[i], add_special_tokens=False) for i in range(k)]
    assert all(len(x) == 1 for x in ids), "labels must be single tokens"
    return [x[0] for x in ids]
