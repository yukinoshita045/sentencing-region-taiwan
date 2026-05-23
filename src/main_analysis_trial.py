"""
src/main_analysis_trial.py
══════════════════════════════════════════════════════════════════════════════
主分析（通常程序版本）

篩選條件：
  • 排除刑訴 303/307/301/238 程序性終結案件
  • 僅保留「訴字」通常刑事程序（剔除簡易庭/交通）
  • 保留 sent=0（log_sent = log(sent+1)）

包含三大分析：
  A. 地區性量刑差異（M1 Pooled + M2 By-Crime Heatmap）
  B. 政策斷點 DID（M3 + Event Study）
  C. 法官學校中介（M4 Extended + M5 School + M6 Mediation）

輸出目錄：output_trial/figures/  output_trial/tables/

【跑法】
    python -m src.main_analysis_trial
"""

import sys, json, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams.update({"font.family": "Heiti TC", "axes.unicode_minus": False})

from src.shared import (
    load_data, print_sample_counts,
    _REGION_ORDER, _REGION_LABEL, PROJECT_ROOT,
)
from src.judge_school import build_judge_school_dict, add_judge_features

# ── 輸出目錄 ────────────────────────────────────────────────────────────────
FIG_DIR = PROJECT_ROOT / "output_trial" / "figures"
TBL_DIR = PROJECT_ROOT / "output_trial" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TBL_DIR.mkdir(parents=True, exist_ok=True)

REGION_ORDER  = _REGION_ORDER
REGION_NONREF = REGION_ORDER[1:]
REGION_LABELS = [_REGION_LABEL[r] for r in REGION_ORDER]

CRIMES = ["殺人","槍砲","毒品","妨害性自主","詐欺","傷害",
          "搶奪暨強盜","竊盜","肇事逃逸","不能安全駕駛"]

# ══════════════════════════════════════════════════════════════════════════════
# 0. 載入資料
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("【主分析】通常程序（訴字）版本  — log(sent+1)")
print("=" * 65)

df_raw, counts = load_data(
    drop_unknown_eligible=False,
    exclude_procedural=True,
    trial_only=True,
    keep_zero_sent=True,
)
print_sample_counts(counts)

# 有地區資訊；排除「多個類別」；排除 2025（資料年份超出標題範圍 2011–2024）
df_full = df_raw[
    (df_raw["region"].notna()) &
    (df_raw["crime_category"] != "多個類別") &
    (df_raw["year"] <= 2024)
].copy()
print(f"\n  排除「多個類別」+2025 後 N = {len(df_full):,}")

# log_sent = log(sent+1)  ← 已在 load_data 計算
# 確認欄位
df_full["region_f"] = pd.Categorical(df_full["region"], categories=REGION_ORDER, ordered=False)
df_full["crime_f"]  = df_full["crime_category"].astype(str)
df_full["year_str"] = df_full["year"].astype(str)
df_full["def_count"] = pd.to_numeric(
    df_full.get("def_count", pd.Series(1, index=df_full.index)),
    errors="coerce").fillna(1).clip(1, 20)

# 法官學校
jdict   = build_judge_school_dict()
df_full = add_judge_features(df_full, jdict)

# DID 樣本（eligible 已知）
df_did = df_full[df_full["eligible"] != -1].copy()
df_did["post2021"]    = (df_did["year"] >= 2021).astype(int)
df_did["elig_x_post"] = df_did["eligible"] * df_did["post2021"]

# School 樣本
df_school = df_full[df_full["school_match"] == 1].copy()

print(f"\n  df_full  N = {len(df_full):,}  (sent≥0，通常程序)")
print(f"  df_did   N = {len(df_did):,}  (eligible 已知)")
print(f"  df_school N = {len(df_school):,}  (school match)")
print(f"\n  sent=0 筆數: {(df_full['sent']==0).sum():,}  ({(df_full['sent']==0).mean()*100:.1f}%)")
print(f"  sent>0 筆數: {(df_full['sent']>0).sum():,}")

# ── 工具函數 ────────────────────────────────────────────────────────────────
def stars(p):
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.1:  return "*"
    return ""

def region_key(reg):
    return f"C(region_f, Treatment('SixCities'))[T.{reg}]"

def extract_region_coefs(mod):
    out = {"SixCities": {"coef": 0.0, "se": 0.0, "p": float("nan"), "stars": "(ref)"}}
    for reg in REGION_NONREF:
        k = region_key(reg)
        if k in mod.params:
            out[reg] = {"coef": mod.params[k], "se": mod.bse[k],
                        "p": mod.pvalues[k], "stars": stars(mod.pvalues[k])}
    return out

def forest_plot(coef_dict, title, fname, subtitle=""):
    rows = [(REGION_LABELS[REGION_ORDER.index(r)], v)
            for r, v in coef_dict.items() if r in REGION_ORDER]
    labels = [r[0] for r in rows]
    vals   = np.array([r[1]["coef"] for r in rows])
    ses    = np.array([r[1]["se"]   for r in rows])
    pvals  = [r[1]["p"]             for r in rows]
    colors = ["#d62728" if (not np.isnan(p) and p < 0.05) else "#888888" for p in pvals]

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.errorbar(vals, range(len(labels)), xerr=1.96*ses,
                fmt="none", ecolor="#aaaaaa", capsize=4, linewidth=1.2)
    for i, (v, c, p) in enumerate(zip(vals, colors, pvals)):
        ax.scatter(v, i, color=c, s=70, zorder=4)
        st = stars(p)
        if st:
            ax.text(v + 1.96*ses[i] + 0.005, i, st, va="center", fontsize=8, color="#d62728")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("係數（log(sent+1)，相對六都）", fontsize=9)
    ax.set_title(title + (f"\n{subtitle}" if subtitle else ""), fontsize=9, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  圖: {fname}")

# ══════════════════════════════════════════════════════════════════════════════
# A1. M1  Pooled Baseline（地區效應）
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*65)
print("【M1】Pooled Baseline — 地區效應")
print("─"*65)

m1 = smf.ols(
    "log_sent ~ C(region_f, Treatment('SixCities')) + C(crime_f) + C(year_str)",
    data=df_full
).fit(cov_type="cluster", cov_kwds={"groups": df_full["court"]})

m1_coefs = extract_region_coefs(m1)
print(f"  N={len(df_full):,}  R²={m1.rsquared:.3f}  (dep var = log(sent+1))")
for reg in REGION_ORDER:
    v = m1_coefs[reg]
    print(f"    {_REGION_LABEL[reg]:10s}  {v['coef']:+.4f}  se={v['se']:.4f}  {v['stars']}")

forest_plot(m1_coefs, "M1 地區效應（通常程序）",
            "m1_region_forest.png",
            f"N={len(df_full):,}  R²={m1.rsquared:.3f}  dep=log(sent+1)  Cluster SE by court")

# 年趨勢（全樣本）
trend_all = df_full.groupby("year")["sent"].agg(["mean","median","count"])
trend_all.to_csv(TBL_DIR / "yearly_trend_trial.csv")

# 重罪/輕罪分組趨勢
_heavy = ['殺人','妨害性自主','毒品','槍砲','傷害']
df_full["_crime_group"] = df_full["crime_category"].apply(
    lambda x: "重罪" if any(k in str(x) for k in _heavy) else "輕罪"
)
trend_heavy = df_full[df_full["_crime_group"]=="重罪"].groupby("year")["sent"].mean()
trend_light = df_full[df_full["_crime_group"]=="輕罪"].groupby("year")["sent"].mean()

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(trend_all.index, trend_all["mean"],   "k-o",  lw=2, ms=5, label="全體平均")
ax.plot(trend_all.index, trend_all["median"], "k--s", lw=1.5, ms=4, label="全體中位數")
ax.plot(trend_heavy.index, trend_heavy.values, "r-^", lw=1.5, ms=5, label="重罪平均")
ax.plot(trend_light.index, trend_light.values, "b-v", lw=1.5, ms=5, label="輕罪平均")
ax.set_xlabel("年份"); ax.set_ylabel("刑期（月）")
ax.set_title("通常程序：歷年平均刑期趨勢（含無罪/免刑，sent=0）")
ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.4)
plt.tight_layout()
fig.savefig(FIG_DIR / "t1_yearly_sent_trend.png", dpi=150); plt.close(fig)
print("  圖: t1_yearly_sent_trend.png")

# ══════════════════════════════════════════════════════════════════════════════
# A2. M2  By-Crime Heatmap
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*65)
print("【M2】各罪名地區效應 Heatmap")
print("─"*65)

COL_LABELS = [_REGION_LABEL[r] for r in REGION_NONREF]
heat_coef = pd.DataFrame(index=CRIMES, columns=COL_LABELS, dtype=float)
heat_p    = pd.DataFrame(index=CRIMES, columns=COL_LABELS, dtype=float)
heat_n    = pd.DataFrame(index=CRIMES, columns=COL_LABELS, dtype=float)  # N per cell

# 每罪每區的 N（六都作基準）
N_MIN_CELL = 50  # 低於此數的 cell 灰掉

for crime in CRIMES:
    sub = df_full[df_full["crime_f"] == crime]
    if len(sub) < 50:
        print(f"  skip {crime}: N={len(sub)}")
        continue
    try:
        mod = smf.ols(
            "log_sent ~ C(region_f, Treatment('SixCities')) + C(year_str)",
            data=sub
        ).fit(cov_type="cluster", cov_kwds={"groups": sub["court"]})
    except Exception as e:
        print(f"  skip {crime}: {e}"); continue
    # 各區 N
    n_by_reg = sub.groupby("region").size()
    for reg in REGION_NONREF:
        k = region_key(reg)
        col = _REGION_LABEL[reg]
        n_cell = n_by_reg.get(reg, 0)
        heat_n.loc[crime, col] = n_cell
        if k in mod.params:
            heat_coef.loc[crime, col] = mod.params[k]
            heat_p.loc[crime, col]    = mod.pvalues[k]
    n_crime = len(sub)
    print(f"  {crime:10s}  N={n_crime:6,}")

heat_coef.to_csv(TBL_DIR / "m2_heatmap_coefs.csv")
heat_n.to_csv(TBL_DIR / "m2_heatmap_n.csv")

# ── 精簡版 heatmap：只保留「可解讀」的罪名 × 地區 ──────────────────────────
# 刪掉：肇事逃逸（全NaN）、不能安全駕駛（N全<50）、離島欄（N幾乎全<50）
CRIMES_PLOT   = ["殺人","槍砲","毒品","妨害性自主","詐欺","傷害","搶奪暨強盜","竊盜"]
REGIONS_PLOT  = ["North_NonSix", "Central_NonSix", "South_NonSix", "East"]
COL_PLOT      = [_REGION_LABEL[r] for r in REGIONS_PLOT]

hc = heat_coef.loc[CRIMES_PLOT, COL_PLOT].astype(float)
hn = heat_n.loc[CRIMES_PLOT, COL_PLOT].astype(float)
hp = heat_p.loc[CRIMES_PLOT, COL_PLOT].astype(float)

hvals_p    = hc.values
nvals_p    = hn.values
pvals_p    = hp.values
vmax_p     = np.nanpercentile(np.abs(hvals_p[~np.isnan(hvals_p)]), 95)  # robust vmax

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(hvals_p, cmap="RdBu_r", aspect="auto",
               vmin=-vmax_p, vmax=vmax_p)
plt.colorbar(im, ax=ax, label="係數（log(sent+1)，vs 六都）", shrink=0.75)
ax.set_xticks(range(len(COL_PLOT)))
ax.set_xticklabels(COL_PLOT, fontsize=10)
ax.set_yticks(range(len(CRIMES_PLOT)))
ax.set_yticklabels(CRIMES_PLOT, fontsize=10)
ax.set_title("M2：各罪名地區效應\n（vs 六都基準；灰叉 = N<50）", fontsize=10)

for i, crime in enumerate(CRIMES_PLOT):
    for j, col in enumerate(COL_PLOT):
        c = hvals_p[i, j]; p = pvals_p[i, j]; n = nvals_p[i, j]
        if np.isnan(c):
            ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1,
                         fill=True, color="#dddddd", zorder=3))
            ax.text(j, i, "—", ha="center", va="center", fontsize=10, color="gray", zorder=4)
            continue
        fc = "white" if abs(c) > vmax_p * 0.55 else "black"
        if not np.isnan(n) and n < N_MIN_CELL:
            ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1,
                         fill=True, color="#cccccc", alpha=0.75, zorder=3))
            ax.text(j, i, "✕", ha="center", va="center", fontsize=12,
                    color="#888888", zorder=4)
            ax.text(j, i+0.35, f"N={int(n)}", ha="center", va="center",
                    fontsize=7, color="#888888", zorder=4)
        else:
            st = stars(p) if not np.isnan(p) else ""
            n_str = f"N={int(n)}" if not np.isnan(n) else ""
            ax.text(j, i - 0.18, f"{c:+.2f}{st}", ha="center", va="center",
                    fontsize=9, color=fc, fontweight="bold" if st else "normal")
            ax.text(j, i + 0.28, n_str, ha="center", va="center",
                    fontsize=7, color=fc)

ax.set_xlim(-0.5, len(COL_PLOT) - 0.5)
ax.set_ylim(-0.5, len(CRIMES_PLOT) - 0.5)
# 分隔線
for x in np.arange(0.5, len(COL_PLOT), 1):
    ax.axvline(x, color="white", lw=0.8)
for y in np.arange(0.5, len(CRIMES_PLOT), 1):
    ax.axhline(y, color="white", lw=0.8)

plt.tight_layout()
fig.savefig(FIG_DIR / "m2_crime_region_heatmap.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("  圖: m2_crime_region_heatmap.png（精簡：8罪 × 4地區，去除離島/肇逃/酒駕）")

# ── 「裁量空間 → 地區離散度」散布圖 ────────────────────────────────────────
print("  [裁量空間散布圖]")
# 各罪名地區最大絕對偏離（相對六都）
dispersion_rows = []
for crime in CRIMES:
    sub = df_full[df_full["crime_f"] == crime]
    if len(sub) < 50:
        continue
    # 六都基準平均刑期
    baseline_mean = sub[sub["region"] == "SixCities"]["sent"].mean()
    baseline_med  = sub[sub["region"] == "SixCities"]["sent"].median()
    # 各地區平均偏離（月）
    region_means = sub.groupby("region")["sent"].mean()
    deviations = (region_means - baseline_mean).drop("SixCities", errors="ignore").abs()
    max_dev = deviations.max() if len(deviations) > 0 else np.nan
    dispersion_rows.append({
        "crime": crime,
        "baseline_mean": round(baseline_mean, 1),
        "baseline_median": round(baseline_med, 1),
        "max_abs_dev_months": round(max_dev, 1),
        "N": len(sub),
    })

disp_df = pd.DataFrame(dispersion_rows).dropna(subset=["max_abs_dev_months"])
disp_df.to_csv(TBL_DIR / "crime_dispersion.csv", index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(disp_df["baseline_mean"], disp_df["max_abs_dev_months"],
           s=disp_df["N"] / disp_df["N"].max() * 400 + 40,
           color="#1f77b4", alpha=0.7, edgecolors="white", linewidth=0.8)
for _, row in disp_df.iterrows():
    ax.annotate(row["crime"], (row["baseline_mean"], row["max_abs_dev_months"]),
                fontsize=8.5, ha="left", va="bottom",
                xytext=(4, 3), textcoords="offset points")
# 趨勢線
from numpy.polynomial import polynomial as P
if len(disp_df) >= 3:
    x = disp_df["baseline_mean"].values
    y = disp_df["max_abs_dev_months"].values
    mask = ~(np.isnan(x) | np.isnan(y))
    c = np.polyfit(x[mask], y[mask], 1)
    xline = np.linspace(x[mask].min(), x[mask].max(), 100)
    ax.plot(xline, np.polyval(c, xline), "r--", lw=1.2, alpha=0.6, label="趨勢線")
ax.set_xlabel("六都基準平均刑期（月）", fontsize=10)
ax.set_ylabel("各地區最大偏離（月，絕對值）", fontsize=10)
ax.set_title("裁量空間假說：重罪 → 地區離散度大\n（點大小 = 樣本數）", fontsize=10)
ax.legend(fontsize=9); ax.grid(alpha=0.3)
plt.tight_layout()
fig.savefig(FIG_DIR / "m2_dispersion_scatter.png", dpi=150); plt.close(fig)
print("  圖: m2_dispersion_scatter.png")

# ══════════════════════════════════════════════════════════════════════════════
# B. M3  DID（政策效果：2021 易科罰金擴大）
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*65)
print("【M3】DID — 2021 易科罰金政策斷點")
print("─"*65)

m3 = smf.ols(
    "log_sent ~ eligible + elig_x_post"
    " + C(region_f, Treatment('SixCities'))"
    " + C(crime_f) + C(year_str)",
    data=df_did
).fit(cov_type="cluster", cov_kwds={"groups": df_did["court"]})

m3_coefs  = extract_region_coefs(m3)
m3_elig   = m3.params["eligible"]
m3_elig_p = m3.pvalues["eligible"]
m3_did    = m3.params["elig_x_post"]
m3_did_p  = m3.pvalues["elig_x_post"]
m3_did_se = m3.bse["elig_x_post"]
m3_did_lo = m3_did - 1.96 * m3_did_se
m3_did_hi = m3_did + 1.96 * m3_did_se
m3_did_pct = (np.exp(m3_did) - 1) * 100

print(f"  N={len(df_did):,}  R²={m3.rsquared:.3f}")
print(f"  eligible（主效果）  : {m3_elig:+.4f}  ({stars(m3_elig_p)})")
print(f"  elig × post2021    : {m3_did:+.4f}  [{m3_did_lo:.3f}, {m3_did_hi:.3f}]  ({stars(m3_did_p)})")
print(f"  百分比效應          : {m3_did_pct:+.1f}%")

# 趨勢圖
trend_did = df_did.groupby(["year","eligible"])["sent"].mean().reset_index()
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

ax = axes[0]
for elig, lbl, clr, ls in [(1,"可易科罰金（Treatment）","#1f77b4","-"),
                            (0,"不可易科罰金（Control）","#d62728","--")]:
    g = trend_did[trend_did["eligible"] == elig]
    ax.plot(g["year"], g["sent"], marker="o", color=clr, label=lbl, lw=2, ls=ls)
ax.axvspan(2020.5, 2024.5, alpha=0.07, color="green")
ax.axvline(2020.5, color="gray", ls=":", lw=1.2, label="2021 政策斷點")
for yr in [2022, 2024]:
    ax.axvspan(yr-0.4, yr+0.4, alpha=0.12, color="orange",
               label="DB 年份" if yr==2022 else "")
ax.set_xlabel("年份"); ax.set_ylabel("平均刑期（月）")
ax.set_title("DID：兩組趨勢（通常程序）"); ax.legend(fontsize=8.5); ax.grid(alpha=0.3)

ax = axes[1]
ax.axhline(0, color="gray", lw=0.8, ls="--")
ax.errorbar([0], [m3_did], yerr=[[m3_did - m3_did_lo],[m3_did_hi - m3_did]],
            fmt="o", color="#d62728", capsize=8, ms=10, lw=2)
ax.set_xticks([0]); ax.set_xticklabels(["eligible × post2021"])
ax.set_ylabel("DID 係數（log(sent+1)）")
ax.set_title(f"M3 DID 估計量\n{m3_did:+.4f} {stars(m3_did_p)}"
             f"  ({m3_did_pct:+.1f}%)\n95% CI [{m3_did_lo:.3f}, {m3_did_hi:.3f}]",
             fontsize=10, fontweight="bold")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
fig.savefig(FIG_DIR / "m3_did.png", dpi=150); plt.close(fig)
print("  圖: m3_did.png")

# ── Event Study ──────────────────────────────────────────────────────────────
print("\n  [Event Study]")
BASE_YEAR = 2020
years_es = [y for y in sorted(df_did["year"].unique()) if y != BASE_YEAR]

es_rows = []
for yr in years_es:
    df_did[f"elig_yr_{yr}"] = (
        df_did["eligible"] * (df_did["year"] == yr).astype(int)
    )

yr_terms  = " + ".join([f"elig_yr_{y}" for y in years_es])
es_formula = (
    f"log_sent ~ eligible + {yr_terms}"
    f" + C(region_f, Treatment('SixCities'))"
    f" + C(crime_f) + C(year_str)"
)
m_es = smf.ols(es_formula, data=df_did).fit(
    cov_type="cluster", cov_kwds={"groups": df_did["court"]}
)

for yr in years_es:
    k = f"elig_yr_{yr}"
    if k in m_es.params:
        c = m_es.params[k]; se = m_es.bse[k]; p = m_es.pvalues[k]
        es_rows.append({"year": yr, "coef": c, "se": se, "p": p,
                        "ci_lo": c-1.96*se, "ci_hi": c+1.96*se})
        print(f"    {yr}:  {c:+.3f}  [{c-1.96*se:.3f}, {c+1.96*se:.3f}]  {stars(p)}")
es_rows.append({"year": BASE_YEAR, "coef": 0., "se": 0., "p": float("nan"),
                "ci_lo": 0., "ci_hi": 0.})
es_df = pd.DataFrame(es_rows).sort_values("year")
es_df.to_csv(TBL_DIR / "event_study_trial.csv", index=False)

fig, ax = plt.subplots(figsize=(10, 5))
ax.axhline(0, color="gray", lw=0.8, ls="--")
ax.axvline(BASE_YEAR + 0.5, color="green", ls=":", lw=1.5, label="2021 政策斷點")
ax.fill_between(es_df["year"], es_df["ci_lo"], es_df["ci_hi"], alpha=0.15, color="steelblue")
ax.plot(es_df["year"], es_df["coef"], "o-", color="steelblue", lw=2, ms=6)
# 前期（pre-2021）顯著係數：紅色標記
pre_sig = es_df[(es_df["year"] < 2021) & (es_df["p"] < 0.05)]
post_sig = es_df[(es_df["year"] >= 2021) & (es_df["p"] < 0.05)]
ax.scatter(pre_sig["year"], pre_sig["coef"], color="#d62728", zorder=5, s=80,
           label="前期顯著（⚠ 平行趨勢違反）")
ax.scatter(post_sig["year"], post_sig["coef"], color="orange", zorder=5, s=80,
           label="後期顯著")
for _, row in es_df.iterrows():
    st = stars(row["p"])
    if st:
        color = "#d62728" if row["year"] < 2021 else "darkorange"
        ax.text(row["year"], row["ci_hi"] + 0.02, st, ha="center", fontsize=9,
                color=color, fontweight="bold")
# 前期趨勢擬合線
pre_df = es_df[es_df["year"] < 2021].dropna(subset=["coef"])
if len(pre_df) >= 2:
    xp = pre_df["year"].values; yp = pre_df["coef"].values
    c_pre = np.polyfit(xp, yp, 1)
    xfit = np.linspace(xp.min(), BASE_YEAR, 100)
    ax.plot(xfit, np.polyval(c_pre, xfit), "r--", lw=1.5, alpha=0.7,
            label="前期趨勢擬合線（既有下降）")
for yr in [2022, 2024]:
    ax.axvspan(yr-0.4, yr+0.4, alpha=0.12, color="orange",
               label="DB 年份" if yr==2022 else "")
ax.set_xlabel("年份"); ax.set_ylabel("eligible × year 係數")
ax.set_title(
    "Event Study（通常程序）基準年=2020\n"
    "⚠ 2011–2018 前期係數顯著 → 平行趨勢不成立 → DID 因果解讀失效",
    fontsize=9, color="#333333"
)
ax.legend(fontsize=8.5, loc="upper right"); ax.grid(axis="y", alpha=0.4)
plt.tight_layout()
fig.savefig(FIG_DIR / "m3_event_study.png", dpi=150); plt.close(fig)
print("  圖: m3_event_study.png")

# ══════════════════════════════════════════════════════════════════════════════
# C1. M4  Extended Controls
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*65)
print("【M4】Extended Controls（加 def_count + panel_dummy）")
print("─"*65)

m4 = smf.ols(
    "log_sent ~ C(region_f, Treatment('SixCities'))"
    " + C(crime_f) + C(year_str)"
    " + def_count + panel_dummy",
    data=df_full
).fit(cov_type="cluster", cov_kwds={"groups": df_full["court"]})

m4_coefs      = extract_region_coefs(m4)
m4_defcount   = m4.params["def_count"];   m4_defcount_p   = m4.pvalues["def_count"]
m4_panel      = m4.params["panel_dummy"]; m4_panel_p      = m4.pvalues["panel_dummy"]

print(f"  N={len(df_full):,}  R²={m4.rsquared:.3f}")
print(f"  def_count  : {m4_defcount:+.4f}  ({stars(m4_defcount_p)})")
print(f"  panel_dummy: {m4_panel:+.4f}  ({stars(m4_panel_p)})")
for reg in REGION_NONREF:
    v = m4_coefs.get(reg, {})
    print(f"    {_REGION_LABEL[reg]:10s}  M1={m1_coefs.get(reg,{}).get('coef',float('nan')):+.4f}"
          f"  M4={v.get('coef',float('nan')):+.4f}  ({v.get('stars','')})")

# ══════════════════════════════════════════════════════════════════════════════
# C2. M5  School Dummy
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*65)
print("【M5】School Dummy（法官學校）")
print("─"*65)

m5 = smf.ols(
    "log_sent ~ C(region_f, Treatment('SixCities'))"
    " + C(crime_f) + C(year_str)"
    " + def_count + panel_dummy"
    " + any_ntu + any_nccu + any_soochow",
    data=df_school
).fit(cov_type="cluster", cov_kwds={"groups": df_school["court"]})

m5_coefs  = extract_region_coefs(m5)
m5_ntu    = m5.params.get("any_ntu",  float("nan"))
m5_nccu   = m5.params.get("any_nccu", float("nan"))
m5_soo    = m5.params.get("any_soochow", float("nan"))
m5_ntu_p  = m5.pvalues.get("any_ntu",  float("nan"))
m5_nccu_p = m5.pvalues.get("any_nccu", float("nan"))
m5_soo_p  = m5.pvalues.get("any_soochow", float("nan"))

print(f"  N={len(df_school):,}  R²={m5.rsquared:.3f}")
print(f"  any_ntu    : {m5_ntu:+.4f}  ({stars(m5_ntu_p)})")
print(f"  any_nccu   : {m5_nccu:+.4f}  ({stars(m5_nccu_p)})")
print(f"  any_soochow: {m5_soo:+.4f}  ({stars(m5_soo_p)})")

# 學校比例 × 地區
school_region = df_school.groupby("region")[["any_ntu","any_nccu","any_soochow"]].mean() * 100
print("\n  各地區法官學校比例（%）：")
print(school_region.rename(index=_REGION_LABEL).round(1).to_string())
school_region.rename(index=_REGION_LABEL).round(2).to_csv(TBL_DIR / "school_by_region_trial.csv")

# 圖：學校比例 heatmap
fig, ax = plt.subplots(figsize=(6, 4))
tbl_plot = school_region.reindex([r for r in REGION_ORDER if r in school_region.index])
tbl_plot = tbl_plot.rename(index=_REGION_LABEL)
im = ax.imshow(tbl_plot.values.T, cmap="YlOrRd", aspect="auto")
plt.colorbar(im, ax=ax, label="%")
ax.set_xticks(range(len(tbl_plot))); ax.set_xticklabels(tbl_plot.index, rotation=20, ha="right")
ax.set_yticks(range(3)); ax.set_yticklabels(["台大","政大","東吳"])
for i, r in enumerate(tbl_plot.index):
    for j, c in enumerate(tbl_plot.columns):
        ax.text(i, j, f"{tbl_plot.iloc[i,j]:.1f}%", ha="center", va="center", fontsize=8)
ax.set_title("各地區法官學校比例（通常程序）")
plt.tight_layout()
fig.savefig(FIG_DIR / "m5_school_by_region.png", dpi=150); plt.close(fig)
print("  圖: m5_school_by_region.png")

# ══════════════════════════════════════════════════════════════════════════════
# C3. M6  Mediation Test
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*65)
print("【M6】Mediation Test（學校中介地區效應）")
print("─"*65)

m4_school = smf.ols(
    "log_sent ~ C(region_f, Treatment('SixCities'))"
    " + C(crime_f) + C(year_str)"
    " + def_count + panel_dummy",
    data=df_school
).fit(cov_type="cluster", cov_kwds={"groups": df_school["court"]})
m4s_coefs = extract_region_coefs(m4_school)

med_rows = []
print(f"  {'地區':10s}  {'M4_school':>10s}  {'M5_school':>10s}  {'Δ':>7s}  {'% change':>9s}")
for reg in REGION_NONREF:
    c4 = m4s_coefs.get(reg, {}).get("coef", float("nan"))
    c5 = m5_coefs.get(reg, {}).get("coef", float("nan"))
    delta = c5 - c4 if not (np.isnan(c4) or np.isnan(c5)) else float("nan")
    pct   = delta / abs(c4) * 100 if (not np.isnan(delta) and c4 != 0) else float("nan")
    st4   = m4s_coefs.get(reg, {}).get("stars", "")
    st5   = m5_coefs.get(reg, {}).get("stars", "")
    print(f"  {_REGION_LABEL[reg]:10s}  {c4:+10.4f}{st4:3s}  {c5:+10.4f}{st5:3s}  "
          f"{delta:+7.4f}  {pct:+8.1f}%")
    med_rows.append({"region": _REGION_LABEL[reg], "M4s_coef": c4, "M5_coef": c5,
                     "delta": delta, "pct_change": pct})

med_df = pd.DataFrame(med_rows).dropna(subset=["M4s_coef","M5_coef"])
med_df.to_csv(TBL_DIR / "m6_mediation_trial.csv", index=False)

fig, ax = plt.subplots(figsize=(6.5, 4))
y = np.arange(len(med_df))
ax.axvline(0, color="gray", lw=0.8, ls="--")
ax.scatter(med_df["M4s_coef"], y - 0.15, color="#1f77b4", s=60, zorder=4, label="M4（無學校）")
ax.scatter(med_df["M5_coef"],  y + 0.15, color="#d62728", s=60, zorder=4, label="M5（加學校）")
for _, row in med_df.iterrows():
    i = list(med_df.index).index(_)
    ax.plot([row["M4s_coef"], row["M5_coef"]], [i-0.15, i+0.15],
            color="gray", lw=0.8, ls="--", alpha=0.6)
ax.set_yticks(y); ax.set_yticklabels(med_df["region"], fontsize=9)
ax.set_xlabel("係數（log(sent+1)，相對六都）", fontsize=9)
ax.set_title("M6 中介檢驗（通常程序）\n藍=M4無學校，紅=M5加學校", fontsize=9, fontweight="bold")
ax.legend(fontsize=9); ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
fig.savefig(FIG_DIR / "m6_mediation.png", dpi=150); plt.close(fig)
print("  圖: m6_mediation.png")

# ══════════════════════════════════════════════════════════════════════════════
# 彙整輸出
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*65)
print("彙整表格輸出")

# 迴歸彙整表（M1/M4/M5）
summary_rows = []
for reg in REGION_ORDER:
    lbl = _REGION_LABEL[reg]
    def g(d, k): return round(d.get(k, float("nan")), 4) if d else float("nan")
    summary_rows.append({
        "region":    lbl,
        "M1_coef":   g(m1_coefs.get(reg), "coef"),
        "M1_stars":  m1_coefs.get(reg, {}).get("stars",""),
        "M4_coef":   g(m4_coefs.get(reg), "coef"),
        "M4_stars":  m4_coefs.get(reg, {}).get("stars",""),
        "M5_coef":   g(m5_coefs.get(reg), "coef"),
        "M5_stars":  m5_coefs.get(reg, {}).get("stars",""),
    })
pd.DataFrame(summary_rows).to_csv(TBL_DIR / "reg_summary_trial.csv",
                                   index=False, encoding="utf-8-sig")
print("  表: reg_summary_trial.csv")

# JSON
all_results = {
    "sample": "通常程序（訴字），排除程序性，保留 sent=0，dep=log(sent+1)",
    "N_full": len(df_full), "N_did": len(df_did), "N_school": len(df_school),
    "M1": {"n": len(df_full), "r2": round(m1.rsquared, 4),
           "coefs": {r: {"coef": round(v["coef"],4),
                         "p": round(v["p"],4) if not np.isnan(v["p"]) else None,
                         "stars": v["stars"]} for r, v in m1_coefs.items()}},
    "M3": {"n": len(df_did), "r2": round(m3.rsquared, 4),
           "eligible_main": round(m3_elig, 4), "eligible_main_p": round(m3_elig_p, 4),
           "did_coef": round(m3_did, 4), "did_p": round(m3_did_p, 4),
           "did_ci": [round(m3_did_lo, 4), round(m3_did_hi, 4)],
           "did_pct": round(m3_did_pct, 1)},
    "M4": {"n": len(df_full), "r2": round(m4.rsquared, 4),
           "def_count": round(m4_defcount,4), "def_count_p": round(m4_defcount_p,4),
           "panel_dummy": round(m4_panel,4), "panel_dummy_p": round(m4_panel_p,4)},
    "M5": {"n": len(df_school), "r2": round(m5.rsquared, 4),
           "any_ntu": round(m5_ntu,4), "any_ntu_p": round(m5_ntu_p,4),
           "any_nccu": round(m5_nccu,4), "any_nccu_p": round(m5_nccu_p,4),
           "any_soochow": round(m5_soo,4), "any_soochow_p": round(m5_soo_p,4)},
}
with open(TBL_DIR / "reg_results_trial.json", "w", encoding="utf-8") as f:
    json.dump(all_results, f, ensure_ascii=False, indent=2)
print("  JSON: reg_results_trial.json")

print(f"\n✅  完成！輸出在: output_trial/")
print(f"    figures/: {len(list(FIG_DIR.glob('*.png')))} 張圖")
print(f"    tables/ : {len(list(TBL_DIR.glob('*.*')))} 個表")
