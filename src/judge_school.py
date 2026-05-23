"""
src/judge_school.py
═══════════════════════════════════════════════════════════════
法官學校比對模組

功能：
  1. build_judge_school_dict()  → 從名錄 CSV 建立 {姓名: {ntu,nccu,soochow}} 字典
  2. add_judge_features(df, jdict) → 在 df 上新增
       any_ntu      (0/1)  = 案件中至少一位法官畢業自台大
       any_nccu     (0/1)  = 案件中至少一位法官畢業自政大
       any_soochow  (0/1)  = 案件中至少一位法官畢業自東吳
       school_match (0/1)  = 至少一位法官在名錄中找到學校資料
       panel_dummy  (0/1)  = 合議庭（案件中法官人數 ≥ 3）
"""

import ast
import re
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
JUDGE_CSV    = PROJECT_ROOT / "法官 律師 教授 名錄_新.csv"

# 學校關鍵字對應
_SCHOOL_MAP = {
    "ntu":     ["國立臺灣大學", "台灣大學", "臺灣大學", "NTU"],
    "nccu":    ["國立政治大學", "政治大學", "NCCU"],
    "soochow": ["東吳大學", "Soochow"],
}


def _classify_school(school_str: str) -> dict:
    """給定一個研究所名稱字串，回傳 {ntu, nccu, soochow} 各 0/1。"""
    s = str(school_str) if school_str and not pd.isna(school_str) else ""
    return {
        "ntu":     int(any(kw in s for kw in _SCHOOL_MAP["ntu"])),
        "nccu":    int(any(kw in s for kw in _SCHOOL_MAP["nccu"])),
        "soochow": int(any(kw in s for kw in _SCHOOL_MAP["soochow"])),
    }


def build_judge_school_dict() -> dict:
    """
    讀取法官名錄 CSV，回傳：
    {
      '法官姓名': {'ntu': 0/1, 'nccu': 0/1, 'soochow': 0/1},
      ...
    }
    """
    if not JUDGE_CSV.exists():
        print(f"  ⚠ 找不到法官名錄：{JUDGE_CSV}，學校欄位將全為 0")
        return {}

    df = pd.read_csv(JUDGE_CSV, dtype=str)
    # 只取法官身份
    df = df[df["身份"].str.contains("法官", na=False)].copy()
    jdict = {}
    for _, row in df.iterrows():
        name = str(row.get("姓名", "")).strip()
        if not name:
            continue
        school_raw = str(row.get("碩士研究所名稱", ""))
        jdict[name] = _classify_school(school_raw)
    print(f"  法官名錄：載入 {len(jdict):,} 位法官學校資料")
    return jdict


def _parse_judge_list(val) -> list[str]:
    """從 jud 欄位（list repr 或字串）解析法官姓名列表。"""
    if pd.isna(val) or str(val).strip() in ("", "[]", "nan"):
        return []
    s = str(val).strip()
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, list):
            return [str(n).strip() for n in parsed if str(n).strip()]
    except Exception:
        pass
    # fallback：用逗號或頓號分割，移除括號
    s = re.sub(r"[\[\]'\"]", "", s)
    return [n.strip() for n in re.split(r"[,，、]", s) if n.strip()]


def add_judge_features(df: pd.DataFrame, jdict: dict) -> pd.DataFrame:
    """
    在 df 上新增法官學校特徵欄位（in-place 修改複本）。
    需要 df 有 'jud' 欄位（法官清單）。

    新增欄位：
        panel_dummy  0/1  (合議庭 = 法官數 ≥ 3)
        school_match 0/1  (至少一位法官有學校記錄)
        any_ntu      0/1
        any_nccu     0/1
        any_soochow  0/1
    """
    df = df.copy()

    # 若無 jud 欄位，全部設 0
    if "jud" not in df.columns:
        for col in ["panel_dummy", "school_match", "any_ntu", "any_nccu", "any_soochow"]:
            df[col] = 0
        return df

    def _feats(val):
        names = _parse_judge_list(val)
        n_judges = len(names)
        panel = 1 if n_judges >= 3 else 0
        any_ntu = any_nccu = any_soo = school_match = 0
        for name in names:
            info = jdict.get(name)
            if info is not None:
                # school_match = 1 只有當此法官有明確三校之一的記錄
                if info["ntu"] or info["nccu"] or info["soochow"]:
                    school_match = 1
                any_ntu     = max(any_ntu,  info["ntu"])
                any_nccu    = max(any_nccu, info["nccu"])
                any_soo     = max(any_soo,  info["soochow"])
        return panel, school_match, any_ntu, any_nccu, any_soo

    results = df["jud"].apply(_feats)
    df["panel_dummy"]  = results.apply(lambda x: x[0]).astype(int)
    df["school_match"] = results.apply(lambda x: x[1]).astype(int)
    df["any_ntu"]      = results.apply(lambda x: x[2]).astype(int)
    df["any_nccu"]     = results.apply(lambda x: x[3]).astype(int)
    df["any_soochow"]  = results.apply(lambda x: x[4]).astype(int)

    n_match = df["school_match"].sum()
    print(f"  school_match: {n_match:,} / {len(df):,} ({n_match/len(df)*100:.1f}%)")
    print(f"  any_ntu={df['any_ntu'].sum():,}  any_nccu={df['any_nccu'].sum():,}"
          f"  any_soochow={df['any_soochow'].sum():,}")
    return df
