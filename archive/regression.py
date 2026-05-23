"""
regression.py
迴歸分析：地區差異對量刑的影響
- OLS with Cluster SE (by court)
- Model 1: Pooled (Region + Crime FE + Year FE)
- Model 2: By crime category (Region + Year FE)
- Model 3: DID — eligible × post2021 (Region + Crime FE + Year FE)

Drop policy:
  - sent <= 0 or NaN
  - eligible == -1 (law_used 缺失，無法判斷易科罰金資格)
  報告 footnote 用的 N 數字在最後印出。
"""

import re
import ast
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from pathlib import Path

warnings.filterwarnings('ignore')

BASE    = Path("/Users/tommylin/Downloads/跨領域統計_地區性對於刑期的影響")
MAIN    = BASE / "2011_2024_crime_category_v4.1.2_with2022.csv"
LAW_DIR = BASE / "code 2/code/data"
OUTDIR  = BASE / "output_png"
OUTDIR.mkdir(exist_ok=True)

# ──────────────────────────────────────────────
# 1. 讀資料 + 易科罰金標注
# ──────────────────────────────────────────────
print("讀資料 …")
df = pd.read_csv(MAIN)
df['year'] = df['case_date'].astype(str).str[:4].astype(int)
df['sent'] = pd.to_numeric(df['sentence_months'], errors='coerce')

# ── 易科罰金 lookup ──
LAW_FILES = {
    '中華民國刑法':              LAW_DIR / '刑法_整理後.csv',
    '毒品危害防制條例':           LAW_DIR / '毒品危害防制條例_整理後.csv',
    '兒童及少年性剝削防制條例':    LAW_DIR / '兒少性剝削防制條例_整理後.csv',
    '槍砲彈藥刀械管制條例':        LAW_DIR / '槍砲彈藥刀械管制條例_整理後.csv',
}
law_dicts = {}
for name, p in LAW_FILES.items():
    if p.exists():
        ldf = pd.read_csv(p, dtype=str).fillna('')
        law_dicts[name] = ldf.drop_duplicates('法').set_index('法')['可易科罰金'].to_dict()

LAW_KEYWORD_MAP = {
    '中華民國刑法':              ['中華民國刑法', '刑法'],
    '毒品危害防制條例':           ['毒品危害防制條例', '毒品'],
    '兒童及少年性剝削防制條例':    ['兒童及少年性剝削防制條例', '兒少性剝削'],
    '槍砲彈藥刀械管制條例':        ['槍砲彈藥刀械管制條例', '槍砲'],
}

def lookup_article(mapping, art):
    v = mapping.get(art)
    if v is not None: return v
    base = re.sub(r'\.\d+$', '', art)
    return mapping.get(base) if base != art else None

def extract_articles(entry):
    results = []
    for std_name, keywords in LAW_KEYWORD_MAP.items():
        if not any(kw in entry for kw in keywords): continue
        m = re.search(r'第\s*([\d\-\.、，,\s]+)條', entry)
        if not m: continue
        for a in re.split(r'[、，,\s]+', m.group(1).strip()):
            a = a.strip()
            if a: results.append((std_name, a))
    return results

def judge_eligible(val):
    if not isinstance(val, str) or val.strip() in ('', 'nan', '[]'): return -1
    try: entries = ast.literal_eval(val)
    except: entries = [val]
    found_any = False
    for entry in entries:
        for (law_name, art) in extract_articles(str(entry)):
            v = lookup_article(law_dicts.get(law_name, {}), art)
            if v is None: continue
            found_any = True
            if str(v) == '0': return 0
    return 1 if found_any else -1

print("標注易科罰金 …")
df['eligible'] = df['law_used'].apply(judge_eligible)

# ──────────────────────────────────────────────
# 2. Court → 標準法院名稱 + Region 分類
# ──────────────────────────────────────────────
def normalize_court(s):
    """去除 '刑事' 後綴和簡易庭，取標準法院名"""
    s = str(s).strip()
    s = re.sub(r'刑事$', '', s).strip()
    return s

df['court_std'] = df['court'].apply(normalize_court)

# 地區分類（六都 vs 非六都）
REGION_MAP = {
    # 六都（基準組）
    '臺灣臺北地方法院':   'Taipei',
    '臺灣新北地方法院':   'NewTaipei',
    '臺灣士林地方法院':   'Taipei',        # 台北市
    '臺灣板橋地方法院':   'NewTaipei',     # 新北市（舊名）
    '臺灣桃園地方法院':   'Taoyuan',
    '臺灣臺中地方法院':   'Taichung',
    '臺灣臺南地方法院':   'Tainan',
    '臺灣高雄地方法院':   'Kaohsiung',
    '臺灣橋頭地方法院':   'Kaohsiung',     # 高雄市
    # 北部非六都
    '臺灣基隆地方法院':   'North_NonSix',
    '臺灣新竹地方法院':   'North_NonSix',
    '臺灣苗栗地方法院':   'North_NonSix',
    '臺灣宜蘭地方法院':   'North_NonSix',
    '竹北簡易庭(含竹東)': 'North_NonSix',
    # 中部非六都
    '臺灣南投地方法院':   'Central_NonSix',
    '臺灣彰化地方法院':   'Central_NonSix',
    '臺灣雲林地方法院':   'Central_NonSix',
    '豐原簡易庭':         'Central_NonSix',
    '沙鹿簡易庭':         'Central_NonSix',
    # 南部非六都
    '臺灣嘉義地方法院':   'South_NonSix',
    '臺灣屏東地方法院':   'South_NonSix',
    # 東部
    '臺灣花蓮地方法院':   'East',
    '臺灣臺東地方法院':   'East',
    # 離島
    '臺灣澎湖地方法院':   'Islands',
    '福建金門地方法院':   'Islands',
    '福建連江地方法院':   'Islands',
    '馬公簡易庭':         'Islands',
    '金城簡易庭':         'Islands',
    # 士林簡易庭 / 內湖簡易庭 → 台北
    '士林簡易庭':         'Taipei',
    '內湖簡易庭':         'Taipei',
}

SIX_CITIES = {'Taipei', 'NewTaipei', 'Taoyuan', 'Taichung', 'Tainan', 'Kaohsiung'}

def get_region(court_std):
    reg = REGION_MAP.get(court_std)
    if reg is None: return None
    if reg in SIX_CITIES: return 'SixCities'
    return reg

df['region'] = df['court_std'].apply(get_region)
unmapped = df[df['region'].isna()]['court_std'].value_counts()
if len(unmapped):
    print(f"⚠️  未對應的法院 (將被 drop):")
    print(unmapped.to_string())

# ──────────────────────────────────────────────
# 3. 樣本篩選（記錄每步 N，供 footnote 使用）
# ──────────────────────────────────────────────
n_raw = len(df)

df = df[df['sent'] > 0]
n_after_sent = len(df)

df = df[df['eligible'] != -1]
n_after_eligible = len(df)

df = df[df['region'].notna()]
n_final = len(df)

print(f"\n{'='*60}")
print(f"樣本篩選（供 footnote）")
print(f"{'='*60}")
print(f"  原始資料:              {n_raw:>8,}")
print(f"  排除 sent ≤ 0 / NaN:  {n_raw - n_after_sent:>8,}  → 剩 {n_after_sent:>8,}")
print(f"  排除 eligible == -1:  {n_after_sent - n_after_eligible:>8,}  → 剩 {n_after_eligible:>8,}")
print(f"  排除法院對應不到:      {n_after_eligible - n_final:>8,}  → 剩 {n_final:>8,}")
print(f"  最終迴歸樣本 N =       {n_final:>8,}")
print()

# ──────────────────────────────────────────────
# 4. 建立迴歸變數
# ──────────────────────────────────────────────
df['log_sent'] = np.log(df['sent'] + 1)
df['post2021'] = (df['year'] >= 2021).astype(int)
df['year_str'] = df['year'].astype(str)   # 當 categorical FE 用
df['region_f'] = pd.Categorical(df['region'], categories=[
    'SixCities','North_NonSix','Central_NonSix','South_NonSix','East','Islands'])
df['crime_f']  = pd.Categorical(df['crime_category'])
df['court_id'] = pd.Categorical(df['court_std'])   # cluster 用

# ──────────────────────────────────────────────
# 5. 迴歸函數（OLS + Cluster SE by court）
# ──────────────────────────────────────────────
def run_ols(formula, data, cluster_var='court_std', label=''):
    res = smf.ols(formula, data=data).fit(
        cov_type='cluster',
        cov_kwds={'groups': data[cluster_var]}
    )
    print(f"\n{'─'*60}")
    print(f"Model: {label}")
    print(f"N = {int(res.nobs):,}   R² = {res.rsquared:.4f}   Adj-R² = {res.rsquared_adj:.4f}")
    print(f"{'─'*60}")
    # 只印 region 係數
    params = res.params
    pvals  = res.pvalues
    cis    = res.conf_int()
    for var in params.index:
        if not any(x in var for x in ['region_f','eligible','post2021','Intercept']): continue
        stars = '***' if pvals[var]<0.01 else '**' if pvals[var]<0.05 else '*' if pvals[var]<0.1 else ''
        print(f"  {var:<45} {params[var]:>8.3f}{stars:<4} "
              f"[{cis.loc[var,0]:>7.3f}, {cis.loc[var,1]:>7.3f}]  p={pvals[var]:.3f}")
    return res

# ──────────────────────────────────────────────
# 6. Model 1 — Pooled: Region + Crime FE + Year FE
# ──────────────────────────────────────────────
print("\n" + "="*60)
print("MODEL 1 — Pooled OLS (Region + Crime FE + Year FE)")
print("DV: log(sentence_months + 1),  Cluster SE by court")
print("="*60)

m1 = run_ols(
    formula = "log_sent ~ C(region_f, Treatment('SixCities')) + C(crime_f) + C(year_str)",
    data    = df,
    label   = "Pooled"
)

# ──────────────────────────────────────────────
# 7. Model 2 — By Crime Category
# ──────────────────────────────────────────────
print("\n" + "="*60)
print("MODEL 2 — By Crime Category (Region + Year FE, Cluster SE by court)")
print("="*60)

crime_results = {}
for cat in sorted(df['crime_category'].unique()):
    sub = df[df['crime_category'] == cat]
    if len(sub) < 500:
        print(f"  SKIP {cat} (N={len(sub):,}, 太少)")
        continue
    try:
        res = smf.ols(
            "log_sent ~ C(region_f, Treatment('SixCities')) + C(year_str)",
            data=sub
        ).fit(cov_type='cluster', cov_kwds={'groups': sub['court_std']})
        crime_results[cat] = res

        print(f"\n  [{cat}] N={int(res.nobs):,}  R²={res.rsquared:.3f}")
        for var in res.params.index:
            if 'region_f' not in var: continue
            p = res.pvalues[var]; c = res.params[var]
            stars = '***' if p<0.01 else '**' if p<0.05 else '*' if p<0.1 else ''
            if abs(c) > 0.05 or p < 0.15:   # 只印有點意思的
                ci = res.conf_int()
                print(f"    {var:<45} {c:>8.3f}{stars:<4} p={p:.3f}")
    except Exception as e:
        print(f"  ERROR {cat}: {e}")

# ──────────────────────────────────────────────
# 8. Model 3 — DID: eligible × post2021
#    控制 Region + Crime FE + Year FE
# ──────────────────────────────────────────────
print("\n" + "="*60)
print("MODEL 3 — DID: eligible × post2021")
print("DV: log(sentence_months + 1),  Cluster SE by court")
print("eligible=1: 可易科罰金;  post2021=1: 2021年後")
print("="*60)

m3 = run_ols(
    formula = ("log_sent ~ eligible + eligible:post2021 "
               "+ C(region_f, Treatment('SixCities')) "
               "+ C(crime_f) + C(year_str)"),
    data    = df,
    label   = "DID: eligible × post2021"
)
# 注意：post2021 主效果已由 year FE 吸收，故不放進公式
# eligible 主效果 = 兩組在 pre-period 的水準差異
# eligible:post2021 = DID 估計量（我們真正關心的）

# DID 交互項詳細
print(f"\n  [DID 核心解讀]")
coef_did = m3.params.get('eligible:post2021', np.nan)
pval_did = m3.pvalues.get('eligible:post2021', np.nan)
ci_did   = m3.conf_int().loc['eligible:post2021'] if 'eligible:post2021' in m3.params.index else [np.nan, np.nan]
stars    = '***' if pval_did<0.01 else '**' if pval_did<0.05 else '*' if pval_did<0.1 else '(ns)'
print(f"  eligible × post2021 = {coef_did:.4f} {stars}  [{ci_did[0]:.4f}, {ci_did[1]:.4f}]  p={pval_did:.4f}")
print(f"  → 可易科罰金案件在 2021 後，相對不可易科罰金案件，")
print(f"    log刑期多變化 {coef_did:.4f}（約 {np.expm1(coef_did)*100:.1f}%）")

# ──────────────────────────────────────────────
# 9. Footnote 用數字彙整
# ──────────────────────────────────────────────
n_dropped_eligible = n_after_sent - n_after_eligible
print(f"""
{'='*60}
FOOTNOTE 用數字
{'='*60}
原始資料共 {n_raw:,} 筆（2011–2024 台灣地方法院第一審刑事判決）。
排除刑期為零或缺失者 {n_raw - n_after_sent:,} 筆，
排除 law_used 缺失導致易科罰金資格無法判定者 {n_dropped_eligible:,} 筆
（主要集中於 2022/2024 年，占該兩年案件之 32%，
 係資料庫上游 GPT 法條萃取未完整執行所致），
最終分析樣本 N = {n_final:,}。
""")
