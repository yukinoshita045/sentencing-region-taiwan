"""
build_dataset_from_db.py
從 case_laws.db 提取與原始 CSV 相同欄位的資料,
按相同 crime_category 分類,隨機抽樣約 229,766 筆,
輸出為新版 CSV 取代原始資料集。
"""

import sqlite3
import pandas as pd
import numpy as np
import re
import random

# ──────────────────────────────────────────────
# 0. 路徑設定
# ──────────────────────────────────────────────
DB_PATH  = "/Users/tommylin/Downloads/跨領域統計_地區性對於刑期的影響/case_laws.db"
OUT_PATH = "/Users/tommylin/Downloads/跨領域統計_地區性對於刑期的影響/2011_2024_crime_category_v4.1.2_with2022.csv"
TARGET_N = 229_766
SEED     = 42

# ──────────────────────────────────────────────
# 1. JTITLE → crime_category 對應規則
#    優先序:重罪 > 特定罪名 > 通用
# ──────────────────────────────────────────────
def map_crime_category(jtitle) -> str:
    t = str(jtitle) if jtitle and not (isinstance(jtitle, float) and np.isnan(jtitle)) else ""
    # 殺人(含未遂、家暴殺人等)
    if "殺人" in t or "殺害" in t:
        return "殺人"
    # 搶奪暨強盜
    if "強盜" in t or "搶奪" in t:
        return "搶奪暨強盜"
    # 毒品
    if "毒品" in t:
        return "毒品"
    # 槍砲
    if "槍砲" in t:
        return "槍砲"
    # 妨害性自主
    if "性自主" in t or "強制性交" in t or "強制猥褻" in t:
        return "妨害性自主"
    # 肇事逃逸
    if "肇事" in t:
        return "肇事逃逸"
    # 不能安全駕駛(公共危險幾乎都是刑法 185-3 drunk driving)
    if "公共危險" in t:
        return "不能安全駕駛"
    # 傷害(含家暴傷害、過失傷害)
    if "傷害" in t:
        return "傷害"
    # 詐欺(含加重詐欺)
    if "詐欺" in t:
        return "詐欺"
    # 竊盜(含加重竊盜)
    if "竊盜" in t:
        return "竊盜"
    # JTITLE 含「等」且長度 > 4 → 多個類別(粗略)
    if "等" in t and len(t) > 4:
        return "多個類別"
    return "其他"

# ──────────────────────────────────────────────
# 2. defendants.sentence (中文) → sentence_months (數字)
# ──────────────────────────────────────────────
CN_DIGIT = {
    "○": 0, "零": 0,
    "一": 1, "壹": 1,
    "二": 2, "貳": 2,
    "三": 3, "參": 3,
    "四": 4, "肆": 4,
    "五": 5, "伍": 5,
    "六": 6, "陸": 6,
    "七": 7, "柒": 7,
    "八": 8, "捌": 8,
    "九": 9, "玖": 9,
}
CN_UNIT = {"十": 10, "拾": 10, "百": 100, "佰": 100}

def cn_to_int(s: str) -> int:
    """把純中文數字串如「壹拾貳」轉成 12。僅處理 <100 的情形(月/年)。"""
    s = s.strip()
    if not s:
        return 0
    # 先試 Arabic
    if s.isdigit():
        return int(s)
    result = 0
    buf = 0
    for ch in s:
        if ch in CN_DIGIT:
            buf = CN_DIGIT[ch]
        elif ch in CN_UNIT:
            unit = CN_UNIT[ch]
            if unit == 10:
                result += (buf if buf > 0 else 1) * 10
                buf = 0
            elif unit == 100:
                result += (buf if buf > 0 else 1) * 100
                buf = 0
        else:
            pass
    result += buf
    return result

def sentence_to_months(raw: str) -> float:
    """
    '有期徒刑肆月'   → 4
    '有期徒刑壹年陸月' → 18
    '有期徒刑壹年'   → 12
    '無期徒刑'      → 360
    '死刑'          → 360
    '無罪'          → 0
    '拘役...' / '罰金...' → 0  (非有期徒刑,不計月數)
    其他無法解析     → NaN
    """
    if not raw or str(raw) in ("0", "nan", "None", ""):
        return np.nan
    s = str(raw).strip()
    if "無罪" in s:
        return 0.0
    if "無期徒刑" in s or "死刑" in s:
        return 360.0
    # 罰金/拘役 → 0 (不計入有期徒刑月數)
    if "罰金" in s and "有期徒刑" not in s:
        return 0.0
    if "拘役" in s and "有期徒刑" not in s:
        return 0.0
    CN_NUM = r"[○零一壹二貳三參四肆五伍六陸七柒八捌九玖十拾百佰\d]+"
    # 年 + 月
    yr_m = re.search(rf"({CN_NUM})年({CN_NUM})月", s)
    if yr_m:
        months = cn_to_int(yr_m.group(1)) * 12 + cn_to_int(yr_m.group(2))
        return min(float(months), 360.0)
    yr = re.search(rf"({CN_NUM})年", s)
    if yr:
        months = cn_to_int(yr.group(1)) * 12
        return min(float(months), 360.0)
    mo = re.search(rf"({CN_NUM})月", s)
    if mo:
        return min(float(cn_to_int(mo.group(1))), 360.0)
    return np.nan

# ──────────────────────────────────────────────
# 3. 從 DB 取出 case 清單並分配 crime_category
# ──────────────────────────────────────────────
print("連接 DB …")
con = sqlite3.connect(DB_PATH)

print("讀取 cases 表 (DM/EM, judgment_type=0) …")
cases_df = pd.read_sql_query("""
    SELECT JID, Court, JDATE, JTITLE
    FROM cases
    WHERE judgment_type = 0
      AND (JID LIKE '%DM%' OR JID LIKE '%EM%')
""", con)
print(f"  原始筆數: {len(cases_df):,}")

cases_df["crime_category"] = cases_df["JTITLE"].apply(map_crime_category)

# crime_category 分布
print("\ncrime_category 分布 (全 DB):")
print(cases_df["crime_category"].value_counts().to_string())

# ──────────────────────────────────────────────
# 4. 隨機抽樣 case IDs
#    按 crime_category 分層抽樣,維持原始比例
# ──────────────────────────────────────────────
ORIG_DIST = {
    "其他":        85601,
    "毒品":        33609,
    "不能安全駕駛": 22366,
    "多個類別":    21265,
    "傷害":        19039,
    "肇事逃逸":    13754,
    "詐欺":        10260,
    "妨害性自主":   8756,
    "槍砲":         7991,
    "竊盜":         3775,
    "搶奪暨強盜":   1717,
    "殺人":         1633,
}
ORIG_TOTAL = sum(ORIG_DIST.values())  # 229,766

rng = np.random.default_rng(SEED)
sampled_jids = []

for cat, orig_n in ORIG_DIST.items():
    pool = cases_df.loc[cases_df["crime_category"] == cat, "JID"].values
    n_sample = min(orig_n, len(pool))
    if n_sample == 0:
        print(f"  ⚠️  {cat}: 無可用案件")
        continue
    chosen = rng.choice(pool, size=n_sample, replace=False)
    sampled_jids.extend(chosen.tolist())
    print(f"  {cat}: 目標 {orig_n:,}, 抽到 {n_sample:,}")

print(f"\n共抽到 {len(sampled_jids):,} 個 case IDs")

# ──────────────────────────────────────────────
# 5. 以 IN 查詢抓取各子表資料(分批避免 SQL 長度過長)
# ──────────────────────────────────────────────
CHUNK = 5000

def chunked_query(con, jids, query_template, params_fn=None):
    """分批查詢並合併結果 DataFrame。"""
    results = []
    for i in range(0, len(jids), CHUNK):
        batch = jids[i:i+CHUNK]
        placeholders = ",".join("?" * len(batch))
        sql = query_template.format(ph=placeholders)
        results.append(pd.read_sql_query(sql, con, params=batch))
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()

print("\n抓取 defendants …")
defs_df = chunked_query(con, sampled_jids,
    "SELECT case_id, name, sentence FROM defendants WHERE case_id IN ({ph})")

print("抓取 case_judges …")
judges_df = chunked_query(con, sampled_jids,
    "SELECT case_id, name FROM case_judges WHERE case_id IN ({ph})")

print("抓取 case_laws …")
laws_df = chunked_query(con, sampled_jids,
    "SELECT case_id, sentence_law FROM case_laws WHERE case_id IN ({ph})")

print("抓取 prosecutors …")
pros_df = chunked_query(con, sampled_jids,
    "SELECT case_id, name, task FROM prosecutors WHERE case_id IN ({ph})")

con.close()

# ──────────────────────────────────────────────
# 6. 彙整 sub-tables
# ──────────────────────────────────────────────
print("\n彙整 judges …")
judges_agg = (judges_df
    .groupby("case_id")["name"]
    .apply(lambda x: str(list(x.tolist())))
    .reset_index()
    .rename(columns={"name": "jud"}))

print("彙整 laws …")
laws_agg = (laws_df
    .groupby("case_id")["sentence_law"]
    .apply(lambda x: str(list(x.tolist())))
    .reset_index()
    .rename(columns={"sentence_law": "law_used"}))

print("彙整 def_count …")
defcount_agg = (defs_df
    .groupby("case_id")
    .size()
    .reset_index(name="def_count"))

# 每個案件第一個被告 (主要被告)
print("取主被告 …")
first_def = (defs_df
    .groupby("case_id")
    .first()
    .reset_index()
    .rename(columns={"name": "def", "sentence": "sentence_raw"}))

# 檢察官分類
def agg_pros(sub, task_keywords):
    """篩選特定任務的檢察官名字,回傳 list 字串。"""
    matched = sub[sub["task"].str.contains(task_keywords, na=False)]["name"].tolist()
    return str(matched) if matched else "[]"

print("彙整 prosecutors …")
pros_pub   = pros_df.groupby("case_id").apply(
    lambda g: agg_pros(g, "提起公訴|聲請簡易")).reset_index().rename(columns={0: "pros_pubpros"})
pros_joint = pros_df.groupby("case_id").apply(
    lambda g: agg_pros(g, "提起上訴|移送併辦")).reset_index().rename(columns={0: "pros_joint"})
pros_supp  = pros_df.groupby("case_id").apply(
    lambda g: agg_pros(g, "到庭執行|補充")).reset_index().rename(columns={0: "pros_suppros"})

# ──────────────────────────────────────────────
# 7. 組合成最終 DataFrame
# ──────────────────────────────────────────────
print("\n組合 DataFrame …")
# cases 基本資料
cases_sampled = (cases_df[cases_df["JID"].isin(sampled_jids)]
    .copy()
    .rename(columns={"JID": "JID", "Court": "court", "JDATE": "case_date", "JTITLE": "JTITLE"}))

df = cases_sampled.merge(first_def,   left_on="JID", right_on="case_id", how="left")
df = df.merge(defcount_agg,           on="case_id", how="left")
df = df.merge(judges_agg,             on="case_id", how="left")
df = df.merge(laws_agg,               on="case_id", how="left")
df = df.merge(pros_pub,               on="case_id", how="left")
df = df.merge(pros_joint,             on="case_id", how="left")
df = df.merge(pros_supp,              on="case_id", how="left")

# sentence_months: 中文 → 數字
print("轉換 sentence_months …")
df["sentence_months"] = df["sentence_raw"].apply(sentence_to_months)

# link
df["link"] = df["JID"].apply(
    lambda jid: f"https://judgment.judicial.gov.tw/FJUD/data.aspx?ty=JD&id={jid}")

# pros_court: DB 無此欄位,填空
df["pros_court"] = "[]"

# case_label_short = JID
df["case_label_short"] = df["JID"]

# court_level = court (same as original)
df["court_level"] = df["court"]

# ──────────────────────────────────────────────
# 8. 輸出:只保留原始 15 欄
# ──────────────────────────────────────────────
FINAL_COLS = [
    "case_date", "case_label_short", "def", "law_used", "link",
    "sentence_months", "crime_category", "court_level", "jud",
    "def_count", "pros_court", "pros_pubpros", "pros_joint",
    "pros_suppros", "court"
]

out = df[FINAL_COLS].copy()

# 填充缺值
out["law_used"]     = out["law_used"].fillna("[]")
out["jud"]          = out["jud"].fillna("[]")
out["pros_pubpros"] = out["pros_pubpros"].fillna("[]")
out["pros_joint"]   = out["pros_joint"].fillna("[]")
out["pros_suppros"] = out["pros_suppros"].fillna("[]")
out["def_count"]    = out["def_count"].fillna(1).astype(int)

print(f"\n最終筆數: {len(out):,}")
print("crime_category 分布:")
print(out["crime_category"].value_counts().to_string())
print("\nsentence_months 統計:")
print(out["sentence_months"].describe())

print(f"\n寫出 CSV → {OUT_PATH}")
out.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
print("完成 ✓")
