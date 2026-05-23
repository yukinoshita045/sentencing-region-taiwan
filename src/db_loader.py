"""
src/db_loader.py
─────────────────────────────────────────────────────────────────────────────
從 case_laws.db 載入並整合資料，輸出以「案件」為單位的 DataFrame。

篩選條件：
  - judgment_type = 0（判決，非裁定）
  - JID REGEXP '^[A-Z]{2}[DE]M'（地方法院刑事庭）
  - JYEAR = 民國年（例：111 = 西元 2022；113 = 西元 2024）
  - 有至少一位法官（INNER JOIN case_judges）
  - 有至少一位起訴檢察官（INNER JOIN prosecutors）

輸出欄位對齊 main.csv：
  case_date, case_label_short, def, law_used, link, sentence_months,
  crime_category, court_level, jud, def_count,
  pros_court, pros_pubpros, pros_joint, pros_suppros, court, jyear
"""

import re
import sqlite3
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from src.preprocessing.sentence_parser import parse_sentence_list

logger = logging.getLogger(__name__)

PROJECT_ROOT    = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "case_laws.db"
COURT_JID_PATTERN = r"^[A-Z]{2}[DE]M"


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.create_function("REGEXP", 2, lambda p, s: bool(re.search(p, s or "")))
    return conn


def build_case_dataset(
    db_path: Path = DEFAULT_DB_PATH,
    jyears: Optional[list] = None,
) -> pd.DataFrame:
    """
    從 DB 建構以「案件」為單位的 DataFrame，輸出欄位對齊 main.csv。

    Parameters
    ----------
    db_path : SQLite DB 路徑
    jyears  : 民國年列表，例如 [111, 113] 代表 2022+2024。
              None = 不限制年份（載入全部）。

    Returns
    -------
    pd.DataFrame，每列為一個案件。
    """
    conn = _connect(db_path)

    # ── 建構 WHERE 子句 ──────────────────────────────────────────────
    if jyears:
        year_list   = ", ".join(f"'{y}'" for y in jyears)
        year_filter = f"AND c.JYEAR IN ({year_list})"
        inner_year  = f"AND JYEAR IN ({year_list})"
    else:
        year_filter = ""
        inner_year  = ""

    base_filter = f"""
        judgment_type = 0
        AND JID REGEXP '{COURT_JID_PATTERN}'
        {inner_year}
    """

    # ── Step 1: 案件基本資訊 ────────────────────────────────────────
    logger.info("Step 1: Loading cases (jyears=%s) …", jyears)
    SQL_CASES = f"""
        SELECT c.JID    AS case_id,
               c.Court  AS court,
               c.JYEAR  AS jyear,
               c.JDATE  AS jdate,
               c.JTITLE AS crime_category
        FROM   cases c
        WHERE  c.judgment_type = 0
          AND  c.JID REGEXP '{COURT_JID_PATTERN}'
          {year_filter}
    """
    df_cases = pd.read_sql_query(SQL_CASES, conn)
    logger.info("  %d cases loaded", len(df_cases))

    # ── Step 2: 法官（INNER：需有法官）─────────────────────────────
    logger.info("Step 2: Loading judges …")
    SQL_JUDGES = f"""
        SELECT cj.case_id,
               GROUP_CONCAT(cj.name, '|') AS judges
        FROM   case_judges cj
        WHERE  cj.case_id IN (
            SELECT JID FROM cases WHERE {base_filter}
        )
        GROUP  BY cj.case_id
        HAVING COUNT(cj.name) >= 1
    """
    df_judges = pd.read_sql_query(SQL_JUDGES, conn)
    logger.info("  %d cases with judges", len(df_judges))

    # ── Step 3: 檢察官（INNER：需有起訴檢察官）─────────────────────
    logger.info("Step 3: Loading prosecutors …")
    SQL_PROS = f"""
        SELECT p.case_id,
               GROUP_CONCAT(
                   CASE WHEN p.task LIKE '%提起公訴%'
                          OR p.task LIKE '%聲請以簡易判決處刑%'
                          OR p.task LIKE '%聲請簡易判決處刑%'
                          OR p.task LIKE '%偵查起訴%'
                        THEN p.name ELSE NULL END, '|') AS pros_pubpros,
               GROUP_CONCAT(
                   CASE WHEN p.task LIKE '%到庭執行職務%'
                          OR (p.task IS NULL)
                        THEN p.name ELSE NULL END, '|') AS pros_court,
               GROUP_CONCAT(
                   CASE WHEN p.task LIKE '%追加起訴%'
                          AND p.task NOT LIKE '%提起公訴%'
                        THEN p.name ELSE NULL END, '|') AS pros_joint,
               GROUP_CONCAT(
                   CASE WHEN p.task LIKE '%移送併辦%'
                          AND p.task NOT LIKE '%提起公訴%'
                          AND p.task NOT LIKE '%追加起訴%'
                        THEN p.name ELSE NULL END, '|') AS pros_suppros
        FROM   prosecutors p
        WHERE  p.case_id IN (
            SELECT JID FROM cases WHERE {base_filter}
        )
        GROUP  BY p.case_id
        HAVING pros_pubpros IS NOT NULL
    """
    df_pros = pd.read_sql_query(SQL_PROS, conn)
    logger.info("  %d cases with pubpros", len(df_pros))

    # ── Step 4: 被告（LEFT：可能無被告記錄）────────────────────────
    logger.info("Step 4: Loading defendants …")
    SQL_DEFS = f"""
        SELECT d.case_id,
               MIN(CASE WHEN d.is_prosecutor=1 THEN d.name ELSE NULL END) AS def,
               COUNT(CASE WHEN d.is_prosecutor=1 THEN 1 END)              AS def_count,
               GROUP_CONCAT(
                   CASE WHEN d.is_prosecutor=1 THEN d.sentence ELSE NULL END,
                   '|||')                                                  AS sentence_list
        FROM   defendants d
        WHERE  d.case_id IN (
            SELECT JID FROM cases WHERE {base_filter}
        )
        GROUP  BY d.case_id
    """
    df_defs = pd.read_sql_query(SQL_DEFS, conn)
    logger.info("  %d cases with defendants", len(df_defs))

    # ── Step 5: 法條（LEFT：可能無法條記錄）────────────────────────
    logger.info("Step 5: Loading case_laws …")
    SQL_LAWS = f"""
        SELECT cl.case_id,
               GROUP_CONCAT(cl.sentence_law, '|||') AS law_used_raw
        FROM   case_laws cl
        WHERE  cl.case_id IN (
            SELECT JID FROM cases WHERE {base_filter}
        )
        GROUP  BY cl.case_id
    """
    df_laws = pd.read_sql_query(SQL_LAWS, conn)
    logger.info("  %d cases with laws", len(df_laws))

    conn.close()

    # ── Step 6: Merge ────────────────────────────────────────────────
    logger.info("Step 6: Merging …")
    df = df_cases.copy()
    df = df.merge(df_judges, on="case_id", how="inner")   # 需有法官
    df = df.merge(df_pros,   on="case_id", how="inner")   # 需有起訴檢察官
    df = df.merge(df_defs,   on="case_id", how="left")
    df = df.merge(df_laws,   on="case_id", how="left")
    logger.info("  %d cases after 法官+起訴檢察官 filter", len(df))

    # ── Step 7: 解析刑期 ─────────────────────────────────────────────
    logger.info("Step 7: Parsing sentence months …")

    def _parse_row(s):
        if not s or pd.isna(s):
            return float("nan")
        parts = [x.strip() for x in str(s).split("|||") if x.strip()]
        return parse_sentence_list(parts)

    df["sentence_months"] = df["sentence_list"].apply(_parse_row)
    df.drop(columns=["sentence_list"], inplace=True)

    # ── Step 8: 轉換 | / ||| 分隔字串為 Python list ─────────────────
    for col in ["judges", "pros_pubpros", "pros_court", "pros_joint", "pros_suppros"]:
        df[col] = df[col].apply(
            lambda x: [v for v in str(x).split("|") if v]
            if isinstance(x, str) else []
        )

    df["law_used"] = df["law_used_raw"].apply(
        lambda x: [v.strip() for v in str(x).split("|||") if v.strip()]
        if isinstance(x, str) else []
    )
    df.drop(columns=["law_used_raw"], inplace=True)

    # ── Step 9: 補充欄位 ─────────────────────────────────────────────
    df["link"] = (
        "https://judgment.judicial.gov.tw/FJUD/data.aspx?ty=JD&id=" + df["case_id"]
    )

    # ── Step 10: 重命名，對齊 main.csv 欄位 ──────────────────────────
    df = df.rename(columns={
        "case_id":  "case_label_short",
        "jdate":    "case_date",
        "judges":   "jud",
        "court":    "court_level",
    })
    df["court"] = df["court_level"]

    out_cols = [
        "case_date", "case_label_short", "def", "law_used", "link",
        "sentence_months", "crime_category", "court_level", "jud", "def_count",
        "pros_court", "pros_pubpros", "pros_joint", "pros_suppros", "court",
        "jyear",
    ]
    df = df[out_cols]

    logger.info("Done. %d cases in final dataset.", len(df))
    return df
