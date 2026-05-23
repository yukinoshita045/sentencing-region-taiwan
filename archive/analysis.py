"""
analysis.py
完整描述性統計 + 易科罰金標注 + 圖表輸出
輸出到 output_png/
"""

import pandas as pd
import numpy as np
import re
import ast
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ──────────────────────────────────────────────
# 0. 路徑
# ──────────────────────────────────────────────
BASE   = Path("/Users/tommylin/Downloads/跨領域統計_地區性對於刑期的影響")
MAIN   = BASE / "2011_2024_crime_category_v4.1.2_with2022.csv"
LAW_DIR = BASE / "code 2/code/data"
OUTDIR  = BASE / "output_png"
OUTDIR.mkdir(exist_ok=True)

# ──────────────────────────────────────────────
# 1. 字型設定（PingFang 或 Heiti）
# ──────────────────────────────────────────────
CJK_PREF = ['PingFang TC', 'PingFang SC', 'Heiti TC', 'STHeiti',
             'Noto Sans CJK TC', 'Noto Sans TC', 'Arial Unicode MS']
available = {f.name for f in fm.fontManager.ttflist}
font_name = next((f for f in CJK_PREF if f in available), None)
if font_name:
    plt.rcParams['font.family'] = font_name
else:
    # fallback: 找任何含 CJK/TC/zh 的字型
    for f in fm.fontManager.ttflist:
        if any(k in f.name for k in ['CJK','TC','SC','zh','Heiti','Hei']):
            plt.rcParams['font.family'] = f.name
            font_name = f.name
            break
plt.rcParams['axes.unicode_minus'] = False
print(f"使用字型: {plt.rcParams['font.family']}")

COLORS = {
    'eligible':   '#2196F3',
    'ineligible': '#F44336',
    'neutral':    '#607D8B',
    'highlight':  '#FF9800',
}

# ──────────────────────────────────────────────
# 2. 讀主資料
# ──────────────────────────────────────────────
print("讀資料 …")
df = pd.read_csv(MAIN)
df['year'] = df['case_date'].astype(str).str[:4].astype(int)

# sent > 0 只用有效刑期
df['sent'] = pd.to_numeric(df['sentence_months'], errors='coerce')

print(f"  總筆數: {len(df):,}  年份: {df['year'].min()}–{df['year'].max()}")

# ──────────────────────────────────────────────
# 3. 易科罰金 eligibility 標注
#    邏輯：從 law_used 提取引用條號 → 查四部法律字典
#          任何一條 可易科罰金==0 → ineligible
# ──────────────────────────────────────────────
print("建立易科罰金字典 …")

LAW_FILES = {
    '中華民國刑法':         '刑法_整理後.csv',
    '毒品危害防制條例':      '毒品危害防制條例_整理後.csv',
    '兒童及少年性剝削防制條例': '兒少性剝削防制條例_整理後.csv',
    '槍砲彈藥刀械管制條例':  '槍砲彈藥刀械管制條例_整理後.csv',
}

law_dicts = {}
for name, fname in LAW_FILES.items():
    p = LAW_DIR / fname
    if p.exists():
        ldf = pd.read_csv(p, dtype=str).fillna('')
        law_dicts[name] = (
            ldf.drop_duplicates('法')
               .set_index('法')['可易科罰金']
               .to_dict()
        )
    else:
        print(f"  ⚠️  找不到: {p}")
        law_dicts[name] = {}

# law_used 欄位格式: "['刑法 第 41、47 條...', '毒品 第 2、10 條...']"
LAW_KEYWORD_MAP = {
    '中華民國刑法': ['中華民國刑法', '刑法'],
    '毒品危害防制條例': ['毒品危害防制條例', '毒品'],
    '兒童及少年性剝削防制條例': ['兒童及少年性剝削防制條例', '兒少性剝削'],
    '槍砲彈藥刀械管制條例': ['槍砲彈藥刀械管制條例', '槍砲'],
}

def extract_articles_from_entry(entry: str) -> list[tuple[str, str]]:
    """
    從單一 law_used list 項目如
    '中華民國刑法 第 41、47 條（105.11.30）'
    提取 [(law_name, article), ...]
    """
    results = []
    for std_name, keywords in LAW_KEYWORD_MAP.items():
        if not any(kw in entry for kw in keywords):
            continue
        # 提取 第 X 條 中的條號
        # 格式可能: 第 41、47 條 / 第 41.1 條 / 第 47 條
        art_part = re.search(r'第\s*([\d\-\.、，,\s]+)條', entry)
        if not art_part:
            continue
        raw = art_part.group(1)
        # 拆分條號（頓號、逗號、空白分隔）
        arts = re.split(r'[、，,\s]+', raw.strip())
        for a in arts:
            a = a.strip().replace('．', '.')
            if a:
                results.append((std_name, a))
    return results

def lookup_article(mapping: dict, art: str):
    """
    查詢條號，支援 fallback：
    1. 先查精確 key（如 '309.1'）
    2. 找不到時，去掉「項」後綴（'309.1' → '309'）再查
       （之條號 '-N' 保留，因 CSV 有逐之拆分）
    """
    val = mapping.get(art)
    if val is not None:
        return val
    # fallback: 去掉 .項 後綴，保留 -之 部分
    base = re.sub(r'\.\d+$', '', art)
    if base != art:
        return mapping.get(base)
    return None

def judge_eligible(law_used_str) -> int:
    """
    回傳 1(eligible) / 0(ineligible) / -1(unknown, 無法判斷)
    規則: 任何一條查到 可易科罰金=='0' → 0
          所有查到的條號均為 '1' → 1
          完全沒查到任何對應條號 → -1
    """
    if not isinstance(law_used_str, str) or law_used_str in ('', 'nan', '[]'):
        return -1
    try:
        entries = ast.literal_eval(law_used_str)
    except Exception:
        entries = [law_used_str]

    found_any = False
    for entry in entries:
        for (law_name, art) in extract_articles_from_entry(str(entry)):
            mapping = law_dicts.get(law_name, {})
            val = lookup_article(mapping, art)
            if val is None:
                continue
            found_any = True
            if str(val) == '0':
                return 0   # ineligible
    if found_any:
        return 1   # all checked → eligible
    return -1       # unknown

print("標注易科罰金 eligibility（全資料，需要一點時間）…")
df['eligible'] = df['law_used'].apply(judge_eligible)

elig_counts = df['eligible'].value_counts()
print(f"  eligible(1):  {elig_counts.get(1,0):,}")
print(f"  ineligible(0):{elig_counts.get(0,0):,}")
print(f"  unknown(-1):  {elig_counts.get(-1,0):,}")

# ──────────────────────────────────────────────
# 4. 描述統計列印
# ──────────────────────────────────────────────
print("\n" + "="*70)
print("描述統計")
print("="*70)

# 4.1 每年
print("\n[每年 N & 刑期（sent>0）]")
hdr = f"{'year':>6} {'N':>8} {'sent>0':>8} {'%':>5} {'mean':>7} {'median':>6} {'p25':>5} {'p75':>6}"
print(hdr); print("-"*55)
for yr in sorted(df['year'].unique()):
    sub = df[df['year']==yr]
    s = sub.loc[sub['sent']>0, 'sent']
    n = len(sub); p = len(s)
    print(f"{yr:>6} {n:>8,} {p:>8,} {p/n:>5.0%} {s.mean():>7.1f} {s.median():>6.1f} {s.quantile(.25):>5.1f} {s.quantile(.75):>6.1f}")

# 4.2 每罪名
print("\n[各 crime_category 描述統計（sent>0，全年份）]")
cats_order = ['其他','毒品','不能安全駕駛','多個類別','傷害',
              '肇事逃逸','詐欺','妨害性自主','槍砲','竊盜','搶奪暨強盜','殺人']
hdr2 = f"{'category':<12} {'N':>8} {'sent>0':>8} {'mean':>7} {'median':>7} {'p25':>5} {'p75':>6} {'p95':>6}"
print(hdr2); print("-"*65)
for cat in cats_order:
    sub = df[df['crime_category']==cat]
    s = sub.loc[sub['sent']>0, 'sent']
    n = len(sub); p = len(s)
    if p == 0:
        print(f"{cat:<12} {n:>8,} {p:>8,}  —")
        continue
    print(f"{cat:<12} {n:>8,} {p:>8,} {s.mean():>7.1f} {s.median():>7.1f} {s.quantile(.25):>5.1f} {s.quantile(.75):>6.1f} {s.quantile(.95):>6.1f}")

# 4.3 易科罰金
print("\n[易科罰金 eligibility × 年份（筆數）]")
piv = df.groupby(['year','eligible']).size().unstack(fill_value=0)
piv = piv.rename(columns={1:'eligible', 0:'ineligible', -1:'unknown'})
print(piv.to_string())

# ──────────────────────────────────────────────
# 5. 圖表
# ──────────────────────────────────────────────
valid = df[df['sent'] > 0].copy()
years = sorted(df['year'].unique())

def savefig(name):
    path = OUTDIR / name
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {path.name}")

print("\n圖表輸出 …")

# ── 圖1: 每年平均刑期趨勢（全罪名）──
fig, ax = plt.subplots(figsize=(10, 5))
yr_mean = valid.groupby('year')['sent'].mean()
yr_median = valid.groupby('year')['sent'].median()
ax.plot(yr_mean.index, yr_mean.values, 'o-', color=COLORS['eligible'], lw=2, label='平均刑期')
ax.plot(yr_median.index, yr_median.values, 's--', color=COLORS['neutral'], lw=1.5, label='中位數')
ax.axvline(2021, color=COLORS['highlight'], lw=1.5, ls=':', alpha=0.8, label='2021 斷點')
ax.set_title('每年平均 / 中位數刑期（sent > 0）', fontsize=14)
ax.set_xlabel('年份'); ax.set_ylabel('刑期（月）')
ax.legend(); ax.grid(axis='y', alpha=0.3)
ax.set_xticks(years)
savefig('fig1_yearly_sentence_trend.png')

# ── 圖2: 各罪名每年平均刑期（折線，分兩組以免太擠）──
heavy = ['殺人','搶奪暨強盜','槍砲','妨害性自主','毒品']
light = ['其他','不能安全駕駛','多個類別','傷害','肇事逃逸','詐欺','竊盜']

for group_name, cats in [('重罪', heavy), ('輕罪', light)]:
    fig, ax = plt.subplots(figsize=(11, 6))
    palette = plt.cm.tab10.colors
    for i, cat in enumerate(cats):
        sub = valid[valid['crime_category']==cat].groupby('year')['sent'].mean()
        if sub.empty: continue
        ax.plot(sub.index, sub.values, 'o-', lw=1.8, label=cat, color=palette[i])
    ax.axvline(2021, color=COLORS['highlight'], lw=1.5, ls=':', alpha=0.8, label='2021')
    ax.set_title(f'各罪名每年平均刑期 — {group_name}（sent > 0）', fontsize=13)
    ax.set_xlabel('年份'); ax.set_ylabel('刑期（月）')
    ax.legend(loc='upper right', fontsize=9); ax.grid(axis='y', alpha=0.3)
    ax.set_xticks(years)
    savefig(f'fig2_{group_name}_crime_trend.png')

# ── 圖3: 罪名分布（案件數，stacked bar by year）──
fig, ax = plt.subplots(figsize=(12, 6))
cat_yr = df.groupby(['year','crime_category']).size().unstack(fill_value=0)
cat_yr = cat_yr.reindex(columns=cats_order, fill_value=0)
palette12 = plt.cm.Set3.colors
cat_yr.plot(kind='bar', stacked=True, ax=ax, color=palette12[:len(cats_order)], width=0.75)
ax.set_title('每年案件數（依罪名分類）', fontsize=13)
ax.set_xlabel('年份'); ax.set_ylabel('案件數')
ax.legend(loc='upper left', fontsize=8, ncol=2)
ax.set_xticklabels(years, rotation=0)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{int(x):,}'))
savefig('fig3_crime_distribution_stacked.png')

# ── 圖4: 易科罰金 eligible vs ineligible 每年筆數 ──
fig, ax = plt.subplots(figsize=(10, 5))
e1 = df[df['eligible']==1].groupby('year').size()
e0 = df[df['eligible']==0].groupby('year').size()
eu = df[df['eligible']==-1].groupby('year').size()
width = 0.28
x = np.arange(len(years))
ax.bar(x - width, [e1.get(y,0) for y in years], width, label='可易科罰金', color=COLORS['eligible'], alpha=0.85)
ax.bar(x,         [e0.get(y,0) for y in years], width, label='不可易科罰金', color=COLORS['ineligible'], alpha=0.85)
ax.bar(x + width, [eu.get(y,0) for y in years], width, label='無法判斷', color=COLORS['neutral'], alpha=0.6)
ax.set_title('每年案件數：易科罰金 Eligibility 分布', fontsize=13)
ax.set_xlabel('年份'); ax.set_ylabel('案件數')
ax.set_xticks(x); ax.set_xticklabels(years)
ax.legend(); ax.grid(axis='y', alpha=0.3)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{int(x):,}'))
savefig('fig4_eligible_distribution.png')

# ── 圖5: 易科罰金 — eligible vs ineligible 每年平均刑期趨勢（原版三張圖的重製）──
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('易科罰金 Eligibility 比較：三項指標（sent > 0）', fontsize=13)

e1v = df[(df['eligible']==1) & (df['sent']>0)]
e0v = df[(df['eligible']==0) & (df['sent']>0)]

# Panel A: 刑期 < 6 月的比例
ax = axes[0]
for grp, label, color in [(e1v, '可易科罰金', COLORS['eligible']),
                           (e0v, '不可易科罰金', COLORS['ineligible'])]:
    prop = grp.groupby('year').apply(lambda g: (g['sent'] < 6).mean())
    ax.plot(prop.index, prop.values, 'o-', label=label, color=color, lw=2)
ax.axvline(2021, color=COLORS['highlight'], lw=1.2, ls=':', alpha=0.8)
ax.set_title('刑期 < 6 月 比例')
ax.set_xlabel('年份'); ax.set_ylabel('比例')
ax.set_xticks(years); ax.set_xticklabels(years, rotation=45, fontsize=8)
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# Panel B: 平均 log(sent)
ax = axes[1]
for grp, label, color in [(e1v, '可易科罰金', COLORS['eligible']),
                           (e0v, '不可易科罰金', COLORS['ineligible'])]:
    log_mean = grp.groupby('year')['sent'].apply(lambda x: np.log(x+1).mean())
    ax.plot(log_mean.index, log_mean.values, 'o-', label=label, color=color, lw=2)
ax.axvline(2021, color=COLORS['highlight'], lw=1.2, ls=':', alpha=0.8)
ax.set_title('平均 log(刑期 + 1)')
ax.set_xlabel('年份'); ax.set_ylabel('log(月 + 1)')
ax.set_xticks(years); ax.set_xticklabels(years, rotation=45, fontsize=8)
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# Panel C: 平均刑期（月，raw）
ax = axes[2]
for grp, label, color in [(e1v, '可易科罰金', COLORS['eligible']),
                           (e0v, '不可易科罰金', COLORS['ineligible'])]:
    raw_mean = grp.groupby('year')['sent'].mean()
    ax.plot(raw_mean.index, raw_mean.values, 'o-', label=label, color=color, lw=2)
ax.axvline(2021, color=COLORS['highlight'], lw=1.2, ls=':', alpha=0.8)
ax.set_title('平均刑期（月，raw）')
ax.set_xlabel('年份'); ax.set_ylabel('月')
ax.set_xticks(years); ax.set_xticklabels(years, rotation=45, fontsize=8)
ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
savefig('fig5_eligible_vs_ineligible_3panels.png')

# ── 圖6: 易科罰金 eligible 比率逐年變化（折線）──
fig, ax = plt.subplots(figsize=(10, 5))
total_yr = df.groupby('year').size()
elig_yr  = df[df['eligible']==1].groupby('year').size()
inelig_yr= df[df['eligible']==0].groupby('year').size()
ax.plot(years, [elig_yr.get(y,0)/total_yr.get(y,1) for y in years],
        'o-', color=COLORS['eligible'], lw=2, label='可易科罰金 比率')
ax.plot(years, [inelig_yr.get(y,0)/total_yr.get(y,1) for y in years],
        's-', color=COLORS['ineligible'], lw=2, label='不可易科罰金 比率')
ax.axvline(2021, color=COLORS['highlight'], lw=1.5, ls=':', alpha=0.8, label='2021')
ax.set_title('易科罰金 Eligibility 比率逐年趨勢', fontsize=13)
ax.set_xlabel('年份'); ax.set_ylabel('佔當年總案件比率')
ax.set_xticks(years); ax.legend(); ax.grid(axis='y', alpha=0.3)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))
savefig('fig6_eligible_rate_trend.png')

print("\n全部完成 ✓")
print(f"圖檔位置: {OUTDIR}")
