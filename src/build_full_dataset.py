"""
src/build_full_dataset.py
─────────────────────────────────────────────────────────────────────────────
從兩個來源合併出完整資料集，存為 data/main_full.csv：

  來源 A：data/main.csv（xlsx 版）
           → 保留 2011–2020、2023；移除 2021/2022/2024（改用 DB）

  來源 B：DB（case_laws.db）
           → 民國 110（2021）+ 民國 111（2022）+ 民國 113（2024）
           → 用 build_case_dataset() + 修正版 sentence_parser 重新建構

合併後輸出欄位與 main.csv 完全一致：
  case_date, case_label_short, def, law_used, link, sentence_months,
  crime_category, court_level, jud, def_count,
  pros_court, pros_pubpros, pros_joint, pros_suppros, court
"""

import logging
import pandas as pd
from pathlib import Path

from src.db_loader import build_case_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAIN_CSV     = PROJECT_ROOT / "data" / "main.csv"
OUT_CSV      = PROJECT_ROOT / "data" / "main_full.csv"

OUT_COLS = [
    "case_date", "case_label_short", "def", "law_used", "link",
    "sentence_months", "crime_category", "court_level", "jud", "def_count",
    "pros_court", "pros_pubpros", "pros_joint", "pros_suppros", "court",
]


def main():
    # ── 來源 A：xlsx，移除 2021/2022/2024（改用 DB）──────────────────
    logger.info("Loading main.csv …")
    df_xlsx = pd.read_csv(MAIN_CSV, dtype=str)
    year_col = df_xlsx["case_date"].str[:4]
    df_xlsx = df_xlsx[~year_col.isin(["2021", "2022", "2024"])].copy()
    df_xlsx["sentence_months"] = pd.to_numeric(df_xlsx["sentence_months"], errors="coerce")
    df_xlsx["def_count"]       = pd.to_numeric(df_xlsx["def_count"],       errors="coerce")
    logger.info("  xlsx rows (excl. 2021/2022/2024): %d", len(df_xlsx))
    logger.info("  years: %s", sorted(df_xlsx["case_date"].str[:4].unique()))

    # ── 來源 B：DB 民國110(2021) + 111(2022) + 113(2024) ─────────────
    logger.info("Building DB dataset for jyears=[110, 111, 113] …")
    df_db = build_case_dataset(jyears=[110, 111, 113])

    # 轉換 list 欄位為字串（對齊 main.csv 儲存格式）
    for col in ["law_used", "jud", "pros_court", "pros_pubpros", "pros_joint", "pros_suppros"]:
        df_db[col] = df_db[col].apply(
            lambda x: str(x) if not isinstance(x, str) else x
        )

    df_db["case_date"]  = df_db["case_date"].astype(str)
    df_db["def_count"]  = pd.to_numeric(df_db["def_count"], errors="coerce")
    df_db = df_db[OUT_COLS].copy()

    yr_db = df_db["case_date"].str[:4]
    logger.info("  DB rows: %d", len(df_db))
    for yr in sorted(yr_db.unique()):
        sub = df_db[yr_db == yr]
        s   = sub["sentence_months"]
        logger.info(
            "    %s: n=%d  sent>0=%d  sent=0=%d  sent=NaN=%d  mean=%.1f",
            yr, len(sub),
            (s > 0).sum(), (s == 0).sum(), s.isna().sum(),
            s[s > 0].mean() if (s > 0).any() else 0,
        )

    # ── 合併 ─────────────────────────────────────────────────────────
    logger.info("Concatenating …")
    df_full = pd.concat([df_xlsx, df_db], ignore_index=True)
    df_full = df_full.sort_values("case_date").reset_index(drop=True)

    # ── 摘要 ─────────────────────────────────────────────────────────
    logger.info("=" * 50)
    logger.info("Final dataset: %d rows", len(df_full))
    yr_full = df_full["case_date"].astype(str).str[:4]
    for yr in sorted(yr_full.unique()):
        sub = df_full[yr_full == yr]
        s   = sub["sentence_months"]
        logger.info(
            "  %s: n=%6d  sent>0=%6d  nan=%6d  mean=%.1f mo",
            yr, len(sub), (s > 0).sum(), s.isna().sum(),
            s[s > 0].mean() if (s > 0).any() else 0,
        )

    # ── 輸出 ─────────────────────────────────────────────────────────
    df_full[OUT_COLS].to_csv(OUT_CSV, index=False)
    logger.info("Saved → %s", OUT_CSV)


if __name__ == "__main__":
    main()
