"""
src/preprocessing/sentence_parser.py
─────────────────────────────────────────────────────────────────────────────
解析中文刑期字串，轉換為月數（float）。

支援格式：
  - 有期徒刑 X 年 Y 月   → X*12 + Y
  - 有期徒刑 X 年        → X*12
  - 有期徒刑 X 月        → X
  - 無期徒刑             → 240
  - 死刑                 → 360
  - 無罪 / 免訴 / 不受理 / 免刑 → 0.0
  - 無法判斷             → 0.0

數字系統：支援國字（壹貳參...）、阿拉伯數字、漢字（一二三...）
"""

import re
import logging
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)

DEATH_PENALTY_MONTHS  = 360
LIFE_SENTENCE_MONTHS  = 240

# ─────────────────────────────────────────────
# 數字轉換表
# ─────────────────────────────────────────────

_DIGIT_MAP: dict[str, int] = {
    "零": 0, "○": 0, "〇": 0,
    "一": 1, "壹": 1,
    "二": 2, "貳": 2,
    "三": 3, "參": 3, "叁": 3,
    "四": 4, "肆": 4,
    "五": 5, "伍": 5,
    "六": 6, "陸": 6,
    "七": 7, "柒": 7,
    "八": 8, "捌": 8,
    "九": 9, "玖": 9,
    "十": 10, "拾": 10,
    "百": 100, "佰": 100,
}

_CN_CHARS = "零○〇一壹二貳三參叁四肆五伍六陸七柒八捌九玖十拾百佰"


def _parse_chinese_number(text: str) -> Optional[int]:
    """將中文數字字串解析為整數（支援純阿拉伯、純漢字、混合）。"""
    if not text:
        return None
    text = text.strip()
    if text.isdigit():
        return int(text)

    result = 0
    current = 0
    for ch in text:
        if ch in _DIGIT_MAP:
            val = _DIGIT_MAP[ch]
            if val == 10:
                current = current if current > 0 else 1
                result += current * 10
                current = 0
            elif val == 100:
                current = current if current > 0 else 1
                result += current * 100
                current = 0
            else:
                current = val
        elif ch.isdigit():
            current = int(ch)
    result += current
    return result if result > 0 else None


def parse_sentence(sentence_str: str) -> float:
    """
    解析單一刑期字串，回傳月數（float）。
    無罪/免刑回傳 0.0；無法解析回傳 NaN。
    """
    if not sentence_str or not isinstance(sentence_str, str):
        return float("nan")

    s = sentence_str.strip()

    if "死刑" in s:
        return float(DEATH_PENALTY_MONTHS)
    if "無期徒刑" in s:
        return float(LIFE_SENTENCE_MONTHS)
    if re.search(r"無罪|免訴|不受理|免刑", s):
        return 0.0

    # 拘役/罰金（不含有期徒刑）→ NaN，不混入 sent=0
    if ("拘役" in s or "罰金" in s) and "有期徒刑" not in s:
        return float("nan")

    _NUM = f"[{_CN_CHARS}\\d]+"

    # 有期徒刑 X年Y月
    m = re.search(rf"有期徒刑\s*({_NUM})\s*年\s*({_NUM})\s*月", s)
    if m:
        years  = _parse_chinese_number(m.group(1)) or 0
        months = _parse_chinese_number(m.group(2)) or 0
        return float(years * 12 + months)

    # 有期徒刑 X年
    m = re.search(rf"有期徒刑\s*({_NUM})\s*年", s)
    if m:
        years = _parse_chinese_number(m.group(1)) or 0
        return float(years * 12)

    # 有期徒刑 X月
    m = re.search(rf"有期徒刑\s*({_NUM})\s*月", s)
    if m:
        months = _parse_chinese_number(m.group(1)) or 0
        return float(months)

    return float("nan")


def parse_sentence_list(sentence_list: list) -> float:
    """
    從一個案件的多位被告刑期字串中，取「最高刑期」（月數）。
    - 有任何有期徒刑 → 取最大值
    - 全部 NaN（無法解析/拘役/罰金）→ 回傳 NaN
    - 全部為 0（無罪/免刑）→ 回傳 0.0
    """
    if not sentence_list:
        return float("nan")
    months_list = [parse_sentence(s) for s in sentence_list if s]
    positive = [m for m in months_list if not np.isnan(m) and m > 0]
    if positive:
        return float(max(positive))
    zeros = [m for m in months_list if not np.isnan(m) and m == 0]
    if zeros:
        return 0.0
    return float("nan")
