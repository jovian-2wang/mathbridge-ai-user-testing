"""Small, deterministic helpers for keeping visual requests on the active problem."""

from __future__ import annotations

import re


_VISUAL_REQUEST_LANGUAGE = {
    # Request verbs and visual nouns. These are removed before checking whether
    # a message carries a mathematical problem of its own.
    "can", "could", "would", "will", "please", "you", "me", "show",
    "draw", "plot", "graph", "diagram", "visual", "visualize",
    "visualise", "visualization", "visualisation", "picture", "model",
    "chart", "number", "line", "representation", "make", "create",
    "give", "put", "on", "in", "at", "to", "for", "of", "a", "an",
    "the", "it", "this", "that", "these", "those", "them", "same",
    "again", "another", "different", "new", "one", "some", "me",
    "puedes", "puede", "podrias", "podrías", "por", "favor", "hacer",
    "haz", "muestra", "mostrar", "dibuja", "dibujar", "grafica",
    "gráfica", "diagrama", "imagen", "visual", "modelo", "recta",
    "numero", "número", "linea", "línea", "una", "un", "el", "la",
    "esto", "esta", "este", "eso", "esa", "ese", "lo", "las", "los",
    "請", "请", "問", "问", "可以", "能不能", "能", "幫", "帮", "我", "畫", "画",
    "出", "給", "给", "看", "顯示", "显示", "做", "生成", "一下",
    "這", "这", "個", "个", "張", "张", "圖", "图", "圖形", "图形",
    "圖示", "图示", "圖片", "图片", "數軸", "数轴", "模型", "可視化",
    "可视化", "分數", "分数", "題目", "题目", "嗎", "吗", "呢", "的",
}


def is_visual_only_followup_request(
    user_text: str,
    previous_problem_text: str,
    *,
    explicit_visual_request: bool,
    change_visual_request: bool = False,
) -> bool:
    """Return whether a visual request refers to the existing problem only.

    Generic requests such as “Can you plot?” should not replace the active
    problem just because they contain a question mark. A new equation or
    numeric expression remains eligible for new-problem routing.
    """
    text = str(user_text or "").strip()
    if not text or not str(previous_problem_text or "").strip():
        return False
    if not explicit_visual_request:
        return False

    # A request that includes quantities, an equation, or an arithmetic
    # expression may describe a new math task, so leave it to normal routing.
    if re.search(r"\d|[=+*/÷]", text):
        return False
    if change_visual_request:
        return True

    normalized = text.casefold()
    # Chinese does not use spaces between words. Remove only known request
    # words before tokenization so mathematical nouns and task content remain.
    for word in sorted(_VISUAL_REQUEST_LANGUAGE, key=len, reverse=True):
        if any("\u3400" <= character <= "\u9fff" for character in word):
            normalized = normalized.replace(word, " ")

    tokens = re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)
    remaining = [token for token in tokens if token not in _VISUAL_REQUEST_LANGUAGE]
    return not remaining
