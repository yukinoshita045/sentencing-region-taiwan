"""
normalize_law_used.py
將 CSV 中 law_used 欄位的 DB 格式統一成標準格式，
讓 analysis.py 的易科罰金標注可以正確解析。

DB 格式(不一致):
  '中華民國刑法第277條'
  '《刑法第309條第1項》'
  '刑法第185條之3第1項'
  '毒品危害防制條例第11條第5項'

目標格式(與法律 CSV 的條號鍵對應):
  法名  第 277 條
  法名  第 309.1 條    （第X項 → X.項號）
  法名  第 185-3.1 條  （之Y → -Y，第Z項 → .Z）
  法名  第 185-3 條

這樣 extract_articles_from_entry 的 regex 就能正確抽出條號。
"""

import re
import ast
import pandas as pd
from pathlib import Path

CSV_PATH = Path("/Users/tommylin/Downloads/跨領域統計_地區性對於刑期的影響/2011_2024_crime_category_v4.1.2_with2022.csv")

# ──────────────────────────────────────────────
# 法律名稱標準化對照（DB 縮寫 → 標準名稱）
# ──────────────────────────────────────────────
LAW_NAME_MAP = [
    # 順序重要：長的先匹配
    (r'中華民國刑法',             '中華民國刑法'),
    (r'刑法',                    '中華民國刑法'),
    (r'毒品危害防制條例',          '毒品危害防制條例'),
    (r'兒童及少年性剝削防制條例',   '兒童及少年性剝削防制條例'),
    (r'兒少性剝削防制條例',         '兒童及少年性剝削防制條例'),
    (r'槍砲彈藥刀械管制條例',       '槍砲彈藥刀械管制條例'),
]

def normalize_law_name(raw: str) -> str:
    """把縮寫法名統一成標準名稱"""
    for pattern, std in LAW_NAME_MAP:
        if re.search(pattern, raw):
            return std
    # 其他法律原樣保留（洗錢防制法等不在四法內，直接保留讓 judge_eligible 回傳 -1）
    return raw.strip()

def parse_article_code(zhi: str, xiang: str) -> str:
    """
    zhi  : '3' 或 '' （條之N 的 N）
    xiang: '1' 或 '' （第N項 的 N）
    回傳條號後綴，如 '-3.1' / '.1' / '-3' / ''
    """
    suffix = ''
    if zhi:
        suffix += f'-{zhi}'
    if xiang:
        suffix += f'.{xiang}'
    return suffix

def normalize_single_entry(entry: str) -> str:
    """
    把一個 list 元素（一條引用）標準化成
    '法律名稱 第 XXX 條' 格式
    """
    s = entry.strip()

    # 去除書名號《》
    s = re.sub(r'[《》]', '', s)
    # 去除尾端冒號/分號
    s = s.rstrip(':：;；').strip()

    # 嘗試匹配主要結構：法名 + 第X條之Y第Z項
    # 例: 中華民國刑法第185條之3第1項
    m = re.search(
        r'(.+?)第\s*(\d+)\s*條(?:之\s*(\d+))?(?:第\s*(\d+)\s*項)?',
        s
    )
    if not m:
        # 無法解析，原樣返回
        return s

    raw_law_name = m.group(1).strip()
    art_base  = m.group(2)          # 主條號，如 185
    art_zhi   = m.group(3) or ''    # 之N，如 3
    art_xiang = m.group(4) or ''    # 第N項，如 1

    std_law = normalize_law_name(raw_law_name)
    art_code = art_base + parse_article_code(art_zhi, art_xiang)

    return f'{std_law} 第 {art_code} 條'

def normalize_law_used(val) -> str:
    """
    處理整個 law_used 欄位值（list repr 字串）
    """
    if not isinstance(val, str) or val.strip() in ('', 'nan', '[]'):
        return val

    try:
        entries = ast.literal_eval(val)
    except Exception:
        entries = [val]

    normalized = [normalize_single_entry(str(e)) for e in entries if str(e).strip()]
    return str(normalized)

# ──────────────────────────────────────────────
# 主程式：只正規化 law_used 沒有「 第 」空格的列
# （即 DB 來源的資料；xlsx 格式本身已有空格）
# ──────────────────────────────────────────────
print("讀取 CSV …")
df = pd.read_csv(CSV_PATH)
print(f"  共 {len(df):,} 列")

# 判斷哪些列的 law_used 是 DB 格式（包含「條」但沒有「 第 」空格）
def is_db_format(val) -> bool:
    if not isinstance(val, str) or val.strip() in ('', 'nan', '[]'):
        return False
    return '條' in val and ' 第 ' not in val

mask = df['law_used'].apply(is_db_format)
print(f"  需要標準化的列數: {mask.sum():,}")

# 抽樣確認 before/after
sample_idx = df[mask].index[:5]
print("\n[Before]")
for i in sample_idx:
    print(f"  {repr(df.at[i, 'law_used'][:120])}")

df.loc[mask, 'law_used'] = df.loc[mask, 'law_used'].apply(normalize_law_used)

print("\n[After]")
for i in sample_idx:
    print(f"  {repr(df.at[i, 'law_used'][:120])}")

# 寫回
print("\n寫回 CSV …")
df.to_csv(CSV_PATH, index=False)
print("完成 ✓")
