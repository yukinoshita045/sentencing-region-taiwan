"""
src/shared.py
共用函數：易科罰金標注、法院地區分類
供 notebook 和 .py 腳本 import
"""

import re
import ast
import numpy as np
import pandas as pd
from pathlib import Path

# ──────────────────────────────────────────────
# 路徑常數（相對於專案根目錄）
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "data"
LAW_DIR      = DATA_DIR / "law_tables"
MAIN_CSV     = DATA_DIR / "main_full.csv"
FIG_DIR      = PROJECT_ROOT / "output" / "figures"
TBL_DIR      = PROJECT_ROOT / "output" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TBL_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# 易科罰金 (Eligible for Fine Conversion)
# ──────────────────────────────────────────────
_LAW_FILES = {
    '中華民國刑法':              LAW_DIR / '刑法_整理後.csv',
    '毒品危害防制條例':           LAW_DIR / '毒品危害防制條例_整理後.csv',
    '兒童及少年性剝削防制條例':    LAW_DIR / '兒少性剝削防制條例_整理後.csv',
    '槍砲彈藥刀械管制條例':        LAW_DIR / '槍砲彈藥刀械管制條例_整理後.csv',
}

_LAW_KEYWORD_MAP = {
    '中華民國刑法':              ['中華民國刑法', '刑法'],
    '毒品危害防制條例':           ['毒品危害防制條例', '毒品'],
    '兒童及少年性剝削防制條例':    ['兒童及少年性剝削防制條例', '兒少性剝削'],
    '槍砲彈藥刀械管制條例':        ['槍砲彈藥刀械管制條例', '槍砲'],
}

def _load_law_dicts():
    dicts = {}
    for name, p in _LAW_FILES.items():
        if p.exists():
            ldf = pd.read_csv(p, dtype=str).fillna('')
            dicts[name] = ldf.drop_duplicates('法').set_index('法')['可易科罰金'].to_dict()
    return dicts

_LAW_DICTS = _load_law_dicts()

def _lookup(mapping, art):
    v = mapping.get(art)
    if v is not None: return v
    base = re.sub(r'\.\d+$', '', art)  # fallback: drop 項 suffix
    return mapping.get(base) if base != art else None

def _extract_articles(entry):
    results = []
    for std_name, keywords in _LAW_KEYWORD_MAP.items():
        if not any(kw in entry for kw in keywords): continue
        m = re.search(r'第\s*([\d\-\.、，,\s]+)條', entry)
        if not m: continue
        for a in re.split(r'[、，,\s]+', m.group(1).strip()):
            a = a.strip()
            if a: results.append((std_name, a))
    return results

def judge_eligible(val) -> int:
    """
    回傳:
      1  = 可易科罰金 (eligible)
      0  = 不可易科罰金 (ineligible)
     -1  = 無法判斷 (law_used 缺失或無四法引用)
    """
    if not isinstance(val, str) or val.strip() in ('', 'nan', '[]'):
        return -1
    try: entries = ast.literal_eval(val)
    except: entries = [val]
    found_any = False
    for entry in entries:
        for (law_name, art) in _extract_articles(str(entry)):
            v = _lookup(_LAW_DICTS.get(law_name, {}), art)
            if v is None: continue
            found_any = True
            if str(v) == '0': return 0
    return 1 if found_any else -1

# ──────────────────────────────────────────────
# 法院 → 地區分類
# ──────────────────────────────────────────────
_COURT_STD_MAP = {
    # 去除 '刑事' 後綴和簡易庭 → 標準院名
}

_REGION_MAP = {
    '臺灣臺北地方法院':   'SixCities',
    '臺灣新北地方法院':   'SixCities',
    '臺灣士林地方法院':   'SixCities',
    '臺灣板橋地方法院':   'SixCities',
    '臺灣桃園地方法院':   'SixCities',
    '臺灣臺中地方法院':   'SixCities',
    '臺灣臺南地方法院':   'SixCities',
    '臺灣高雄地方法院':   'SixCities',
    '臺灣橋頭地方法院':   'SixCities',
    '臺灣基隆地方法院':   'North_NonSix',
    '臺灣新竹地方法院':   'North_NonSix',
    '臺灣苗栗地方法院':   'North_NonSix',
    '臺灣宜蘭地方法院':   'North_NonSix',
    '竹北簡易庭(含竹東)': 'North_NonSix',
    '臺灣南投地方法院':   'Central_NonSix',
    '臺灣彰化地方法院':   'Central_NonSix',
    '臺灣雲林地方法院':   'Central_NonSix',
    '豐原簡易庭':         'Central_NonSix',
    '沙鹿簡易庭':         'Central_NonSix',
    '臺灣嘉義地方法院':   'South_NonSix',
    '臺灣屏東地方法院':   'South_NonSix',
    '臺灣花蓮地方法院':   'East',
    '臺灣臺東地方法院':   'East',
    '臺灣澎湖地方法院':   'Islands',
    '福建金門地方法院':   'Islands',
    '福建連江地方法院':   'Islands',
    '馬公簡易庭':         'Islands',
    '金城簡易庭':         'Islands',
    '士林簡易庭':         'SixCities',
    '內湖簡易庭':         'SixCities',
}

_REGION_ORDER = ['SixCities', 'North_NonSix', 'Central_NonSix', 'South_NonSix', 'East', 'Islands']

_REGION_LABEL = {
    'SixCities':      '六都',
    'North_NonSix':   '北部非六都',
    'Central_NonSix': '中部非六都',
    'South_NonSix':   '南部非六都',
    'East':           '東部',
    'Islands':        '離島',
}

def normalize_court(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r'刑事$', '', s).strip()
    return s

def get_region(court_raw: str) -> str | None:
    return _REGION_MAP.get(normalize_court(court_raw))

# ──────────────────────────────────────────────
# 資料載入 + 清理 (一站式)
# ──────────────────────────────────────────────
def _is_procedural_case(law_str: str) -> bool:
    """判斷是否為程序性終結案件（不受理/免訴/無罪/撤回），應排除於刑期分析。
    支援兩種格式：
      - 個別條文：'刑事訴訟法 第 303 條'
      - 多條合列：'刑事訴訟法 第 7、265、303、307 條'
    """
    if not isinstance(law_str, str):
        return False
    PROCEDURAL_ARTS = {'303', '307', '301', '238'}
    # 找所有「刑事訴訟法 第 ... 條」片段，再從中拆出條號
    for block in re.findall(r'刑事訴訟法\s*第\s*([\d\-\.、，,\s]+)條', law_str):
        arts = set(re.split(r'[、，,\s]+', block.strip()))
        if arts & PROCEDURAL_ARTS:
            return True
    return False

def _get_case_type(label: str) -> str:
    """從案號字號（如 TPDM,111,訴,354,...）取出字號欄位。"""
    if not isinstance(label, str):
        return ''
    parts = label.split(',')
    return parts[2] if len(parts) > 2 else ''

# 通常程序字號：排除交通（含「交」）、簡易庭（含「簡」）、金融（含「金」）
def _is_trial_case(case_type: str) -> bool:
    """True = 通常刑事程序（訴/易字）；False = 簡易庭、交通、金融案件。"""
    if not isinstance(case_type, str) or case_type == '':
        return False
    return (('訴' in case_type or '易' in case_type)
            and '交' not in case_type
            and '簡' not in case_type
            and '金' not in case_type)

def load_data(drop_unknown_eligible: bool = True,
              exclude_procedural: bool = False,
              trial_only: bool = False,
              keep_zero_sent: bool = False) -> tuple[pd.DataFrame, dict]:
    """
    載入 main.csv，加入衍生欄位。

    Parameters
    ----------
    drop_unknown_eligible : bool
        排除 eligible==-1 的列（迴歸用，預設 True）
    exclude_procedural : bool
        排除刑訴 303/307/301/238 程序性終結案件（預設 False）
    trial_only : bool
        僅保留通常刑事程序「訴字」案件，剔除簡易庭與交通案件（預設 False）
    keep_zero_sent : bool
        保留 sent==0 的案件（預設 False）。設為 True 時 log_sent = log(sent+1)

    回傳 (df, sample_counts)
    """
    df = pd.read_csv(MAIN_CSV)
    df['year'] = df['case_date'].astype(str).str[:4].astype(int)
    df['sent'] = pd.to_numeric(df['sentence_months'], errors='coerce')
    # log_sent：若保留 sent=0 用 log(sent+1)，否則用 log(sent)
    df['log_sent'] = np.log(df['sent'].clip(lower=0) + 1)

    counts = {'raw': len(df)}

    # 易科罰金
    df['eligible'] = df['law_used'].apply(judge_eligible)

    # 法院地區
    df['court_std'] = df['court'].apply(normalize_court)
    df['region'] = df['court'].apply(get_region)

    # 分析用欄位
    df['post2021'] = (df['year'] >= 2021).astype(int)
    df['year_str'] = df['year'].astype(str)

    # 案號字號
    df['case_type'] = df['case_label_short'].apply(_get_case_type)

    counts['after_region'] = len(df[df['region'].notna()])

    # Drop sent <= 0（除非 keep_zero_sent=True）
    if keep_zero_sent:
        df_valid = df[df['sent'].notna() & (df['sent'] >= 0)].copy()
        counts['after_sent_filter'] = len(df_valid)
        counts['n_dropped_sent'] = counts['raw'] - counts['after_sent_filter']
    else:
        df_valid = df[df['sent'] > 0].copy()
        counts['after_sent_filter'] = len(df_valid)
        counts['n_dropped_sent'] = counts['raw'] - counts['after_sent_filter']

    # 排除程序性案件（303/307/301/238）
    if exclude_procedural:
        before = len(df_valid)
        df_valid = df_valid[~df_valid['law_used'].apply(_is_procedural_case)].copy()
        counts['n_dropped_procedural'] = before - len(df_valid)
    else:
        counts['n_dropped_procedural'] = 0

    # 僅保留通常程序（訴字）
    if trial_only:
        before = len(df_valid)
        df_valid = df_valid[df_valid['case_type'].apply(_is_trial_case)].copy()
        counts['n_dropped_nontrial'] = before - len(df_valid)
    else:
        counts['n_dropped_nontrial'] = 0

    # 易字降採樣：讓 2022/2024 的易字比例對齊 xlsx 年份（~13%）
    _DB_YEARS = {2022, 2024}
    _ref = df_valid[~df_valid['year'].isin(_DB_YEARS)]
    _ref_yi_rate = (_ref['case_type'].str.contains('易', na=False)).mean() if len(_ref) > 0 else 0.13
    dropped_yi = 0
    keep_parts = []
    for yr in _DB_YEARS:
        _yr_df = df_valid[df_valid['year'] == yr]
        if len(_yr_df) == 0:
            continue
        _yi     = _yr_df[ _yr_df['case_type'].str.contains('易', na=False)]
        _non_yi = _yr_df[~_yr_df['case_type'].str.contains('易', na=False)]
        n_yi_target = int(round(len(_non_yi) * _ref_yi_rate / max(1 - _ref_yi_rate, 1e-9)))
        n_yi_target = min(n_yi_target, len(_yi))
        keep_parts.append(pd.concat([_non_yi, _yi.sample(n=n_yi_target, random_state=42)]))
        dropped_yi += len(_yi) - n_yi_target
    if keep_parts:
        _other = df_valid[~df_valid['year'].isin(_DB_YEARS)]
        df_valid = pd.concat([_other] + keep_parts).sort_index().reset_index(drop=True)
    counts['n_dropped_yi_resample'] = dropped_yi

    if drop_unknown_eligible:
        df_valid = df_valid[df_valid['eligible'] != -1].copy()
        counts['after_eligible_filter'] = len(df_valid)
    else:
        counts['after_eligible_filter'] = None

    counts['final'] = len(df_valid)
    counts['n_dropped_sent']     = counts['raw'] - counts['after_sent_filter']
    counts['n_dropped_eligible'] = (counts['after_sent_filter'] - counts['final']
                                    if drop_unknown_eligible else 0)

    return df_valid, counts

def print_sample_counts(counts: dict):
    print(f"{'='*55}")
    print("樣本篩選（Footnote 用）")
    print(f"{'='*55}")
    print(f"  原始資料              {counts['raw']:>8,}")
    print(f"  排除 sent ≤ 0/NaN    -{counts['n_dropped_sent']:>7,}  → {counts['after_sent_filter']:>8,}")
    if counts.get('n_dropped_procedural'):
        after_p = counts['after_sent_filter'] - counts['n_dropped_procedural']
        print(f"  排除程序性案件        -{counts['n_dropped_procedural']:>7,}  → {after_p:>8,}")
    if counts.get('n_dropped_nontrial'):
        after_t = counts['after_sent_filter'] - counts.get('n_dropped_procedural',0) - counts['n_dropped_nontrial']
        print(f"  排除簡易/交通案件     -{counts['n_dropped_nontrial']:>7,}  → {after_t:>8,}")
    if counts['n_dropped_eligible']:
        print(f"  排除 eligible == -1  -{counts['n_dropped_eligible']:>7,}  → {counts['final']:>8,}")
    print(f"  最終分析 N =          {counts['final']:>8,}")
    print(f"{'='*55}")
