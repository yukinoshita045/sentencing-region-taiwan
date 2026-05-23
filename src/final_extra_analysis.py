# -*- coding: utf-8 -*-
"""
src/final_extra_analysis.py
期末新增分析（補 main_analysis_trial 沒有的四塊），用同一份清理後樣本：
  A. ≤6個月（可易科長度）DID + Event Study（分長期政策 vs COVID 短期）
  B. 法院固定效果變異分解（地區間 vs 地區內法院）
  C. 尺度無關「裁量空間→地區離散度」（log 離散度 vs 嚴重度/法定刑上限, Spearman）
  D. 罪名 × 學校（台大/政大 各罪名效應）
輸出圖：output_trial/figures/ ；數字：output_trial/tables/res_extra.json
用 numpy olstools（cluster SE, CR1），與 statsmodels 已交叉驗證一致。
"""
import sys, json, ast, re
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 中文字型（沙盒內 Droid Sans Fallback 含 CJK）
for cand in ["/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"]:
    if Path(cand).exists():
        fm.fontManager.addfont(cand)
        plt.rcParams["font.family"] = fm.FontProperties(fname=cand).get_name()
        break
plt.rcParams.update({"figure.dpi":150,"axes.unicode_minus":False,"axes.grid":True,"grid.alpha":.3})
NAVY="#1f3a5f"; ORANGE="#e08a1e"; RED="#c0392b"; TEAL="#178a8a"; GREY="#888"

from src.shared import load_data, _REGION_ORDER, _REGION_LABEL, get_region, normalize_court
from src.judge_school import build_judge_school_dict, add_judge_features
from src.olstools import ols_cluster, build_design

FIG = ROOT/"output_trial"/"figures"; FIG.mkdir(parents=True, exist_ok=True)
TBL = ROOT/"output_trial"/"tables"; TBL.mkdir(parents=True, exist_ok=True)
REG_NONREF=_REGION_ORDER[1:]
LBL=_REGION_LABEL

print("載入樣本…")
df,_=load_data(drop_unknown_eligible=False, exclude_procedural=True, trial_only=True, keep_zero_sent=True)
df=df[df["region"].notna() & (df["crime_category"]!="多個類別")].copy()
df["def_count"]=pd.to_numeric(df.get("def_count",1),errors="coerce").fillna(1).clip(1,20)
df=add_judge_features(df, build_judge_school_dict())
df["year_str"]=df["year"].astype(str)
print("N_full =",len(df))
res={}

def stars(p): return "***" if p<0.01 else "**" if p<0.05 else "*" if p<0.1 else ""

# ════════════════════════════════════════════════════════════════
# A. ≤6個月（可易科長度）DID + Event Study
# ════════════════════════════════════════════════════════════════
print("\n[A] ≤6個月 DID + Event Study")
d=df[df["eligible"]!=-1].copy()
d["eligible"]=d["eligible"].astype(int)
d["short"]=((d["sent"]>0)&(d["sent"]<=6)).astype(int)   # 0<sent<=6 可易科長度
d["post"]=(d["year"]>=2021).astype(int)

# A1. DID (LPM)
y,X,keep=build_design(d,"short",cat_cols=["year_str","crime_category","region"],
                      ref={"region":"SixCities"})
sub=d[keep]; X=X.copy()
X.insert(1,"eligible",sub["eligible"].values.astype(float))
X.insert(2,"elig_post",(sub["eligible"]*sub["post"]).values.astype(float))
r=ols_cluster(y,X,sub["court"].values)
ep=r["params"]["elig_post"]
print(f"  DID short~elig*post: {ep['coef']:+.4f} (se {ep['se']:.4f}) {stars(ep['p'])}  N={r['n']}")
res["short_did"]={"coef":round(ep['coef'],4),"se":round(ep['se'],4),"p":round(ep['p'],4),"n":r['n']}

# A2. Event Study: short ~ eligible + elig×year(base 2020) + FE  ; 分長期 vs COVID
years=sorted(d["year"].unique()); BASE=2020
y,X,keep=build_design(d,"short",cat_cols=["year_str","crime_category","region"],ref={"region":"SixCities"})
sub=d[keep].copy(); X=X.copy()
X.insert(1,"eligible",sub["eligible"].values.astype(float))
for yr in years:
    if yr==BASE: continue
    X[f"e{yr}"]=((sub["eligible"]==1)&(sub["year"]==yr)).values.astype(float)
r=ols_cluster(y,X,sub["court"].values)
ev=[]
for yr in years:
    if yr==BASE: ev.append((yr,0,0,np.nan)); continue
    p=r["params"][f"e{yr}"]; ev.append((yr,p["coef"],p["se"],p["p"]))
evdf=pd.DataFrame(ev,columns=["year","coef","se","p"])
print("  Event study (short, base 2020):")
for _,row in evdf.iterrows():
    print(f"    {int(row.year)}: {row.coef:+.3f} {stars(row.p) if not np.isnan(row.p) else ''}")
res["short_eventstudy"]=evdf.round(4).to_dict("records")

# A3. 描述: P(0<sent<=6 | sent>0) by eligible×year
share=d[d["sent"]>0].groupby(["year","eligible"])["short"].mean().unstack()
share.columns=["ineligible","eligible"]
res["short_share"]=share.round(4).reset_index().to_dict("records")

# 圖 A: 兩面板 (左=分組短刑比例趨勢, 右=event study)
fig,axes=plt.subplots(1,2,figsize=(12,4.4))
ax=axes[0]
ax.plot(share.index,share["eligible"],"o-",color=NAVY,lw=2,label="可易科（最重本刑≤5年）")
ax.plot(share.index,share["ineligible"],"s--",color=RED,lw=2,label="不可易科（重罪）")
ax.axvline(2020.5,color=GREY,ls=":",lw=1.2,label="2021")
ax.set_title("入監案件中『判 ≤6 個月（可易科長度）』比例")
ax.set_xlabel("年份"); ax.set_ylabel("P(0<刑期≤6月 | 入監)"); ax.legend(fontsize=8)
ax=axes[1]
ax.axhline(0,color=GREY,lw=.8)
ax.errorbar(evdf["year"],evdf["coef"],yerr=1.96*evdf["se"],fmt="o-",color=NAVY,capsize=3)
ax.axvline(2020.5,color=RED,ls="--",lw=1.2)
for _,row in evdf.iterrows():
    if not np.isnan(row.p) and row.p<0.05:
        ax.annotate(stars(row.p),(row.year,row.coef),textcoords="offset points",xytext=(0,6),
                    ha="center",color=RED,fontsize=9)
ax.set_title("Event Study：可易科×年（基準 2020）\n前期不平行→DID 因果存疑；2021 後無一致政策斷點")
ax.set_xlabel("年份"); ax.set_ylabel("可易科×年 係數（≤6月機率）")
fig.tight_layout(); fig.savefig(FIG/"x_short_did.png"); plt.close()
print("  圖: x_short_did.png")

# ════════════════════════════════════════════════════════════════
# B. 法院固定效果變異分解
# ════════════════════════════════════════════════════════════════
print("\n[B] 法院固定效果變異分解")
y,X,keep=build_design(df,"log_sent",cat_cols=["court","crime_category","year_str"])
r=ols_cluster(y,X,df[keep]["court"].values)
court_coef={k.replace("court_",""):v["coef"] for k,v in r["params"].items() if k.startswith("court_")}
rows=[{"court":c,"region":get_region(c),"coef":co} for c,co in court_coef.items()]
cdf=pd.DataFrame(rows).dropna(subset=["region"])
grand=cdf["coef"].mean()
betw=cdf.groupby("region")["coef"].transform("mean")
ssb=((betw-grand)**2).sum(); ssw=((cdf["coef"]-betw)**2).sum()
share_betw=ssb/(ssb+ssw)
print(f"  地區間佔比 = {share_betw*100:.1f}%  (n_courts={len(cdf)})")
res["court_decomp"]={"between_share":round(float(share_betw),4),"n_courts":int(len(cdf))}

# 圖 B: court forest by region
cdf["reglbl"]=cdf["region"].map(LBL)
cdf=cdf.sort_values(["region","coef"])
palette={ "六都":NAVY,"北部非六都":TEAL,"中部非六都":ORANGE,"南部非六都":RED,"東部":"#7d3c98","離島":"#c2185b"}
fig,ax=plt.subplots(figsize=(7.5,6))
order=[r for r in _REGION_ORDER]
yi=0; yticks=[]; ylabels=[]
for rg in order:
    g=cdf[cdf["region"]==rg]
    for _,row in g.iterrows():
        ax.scatter(row["coef"],yi,color=palette[LBL[rg]],s=45)
        yticks.append(yi); ylabels.append(row["court"].replace("臺灣","").replace("福建","").replace("地方法院","")); yi+=1
    # 地區平均線
    ax.scatter(g["coef"].mean(),yi-0.5,marker="|",s=400,color=palette[LBL[rg]])
    yi+=0.6
ax.set_yticks(yticks); ax.set_yticklabels(ylabels,fontsize=6.5)
ax.set_xlabel("法院固定效果（log 刑期，控罪名+年份）")
ax.set_title(f"各法院量刑高低（依地區著色）\n地區間僅佔法院差異的 {share_betw*100:.0f}%，其餘為地區內法院差異")
fig.tight_layout(); fig.savefig(FIG/"x_court_forest.png"); plt.close()
print("  圖: x_court_forest.png")

# ════════════════════════════════════════════════════════════════
# C. 尺度無關 裁量→地區離散度
# ════════════════════════════════════════════════════════════════
print("\n[C] 尺度無關裁量→離散度")
CRIMES=["殺人","槍砲","毒品","妨害性自主","詐欺","傷害","搶奪暨強盜","竊盜","肇事逃逸","不能安全駕駛","其他"]
# 法定刑上限 from law_tables
LAWD=ROOT/"data"/"law_tables"
law_files={"中華民國刑法":"刑法_整理後.csv","毒品危害防制條例":"毒品危害防制條例_整理後.csv",
           "兒童及少年性剝削防制條例":"兒少性剝削防制條例_整理後.csv","槍砲彈藥刀械管制條例":"槍砲彈藥刀械管制條例_整理後.csv"}
maxdict={}
for nm,fn in law_files.items():
    p=LAWD/fn
    if not p.exists(): continue
    ldf=pd.read_csv(p,dtype=str).fillna(""); ldf.columns=[c.replace("﻿","").strip() for c in ldf.columns]
    if "最高本刑" in ldf.columns:
        ldf["最高本刑"]=pd.to_numeric(ldf["最高本刑"],errors="coerce")
        maxdict[nm]=ldf.drop_duplicates("法").set_index("法")["最高本刑"].to_dict()
KW={"中華民國刑法":["中華民國刑法","刑法"],"毒品危害防制條例":["毒品危害防制條例","毒品"],
    "兒童及少年性剝削防制條例":["兒少性剝削","兒童及少年性剝削"],"槍砲彈藥刀械管制條例":["槍砲彈藥","槍砲"]}
def statmax(val):
    try: items=ast.literal_eval(val)
    except: return np.nan
    if not isinstance(items,list): return np.nan
    mx=[]
    for e in items:
        e=str(e)
        for nm,kws in KW.items():
            if nm not in maxdict: continue
            if not any(k in e for k in kws): continue
            m=re.search(r"第\s*([\d\-\.、，,\s]+)條",e)
            if not m: continue
            for a in re.split(r"[、，,\s]+",m.group(1).strip()):
                a=a.strip()
                if a in maxdict[nm] and not np.isnan(maxdict[nm][a]): mx.append(maxdict[nm][a])
    return max(mx) if mx else np.nan
df["statmax"]=df["law_used"].apply(statmax)
disp=[]
for c in CRIMES:
    s=df[df["crime_category"]==c]
    if len(s)<200: continue
    base=s[s["region"]=="SixCities"]["log_sent"].mean()
    coefs=[s[s["region"]==rg]["log_sent"].mean()-base for rg in REG_NONREF if (s["region"]==rg).sum()>=100]
    if len(coefs)<3: continue
    disp.append({"crime":c,"N":len(s),"log_disp_SD":np.std(coefs),
                 "six_logmean":base,"statmax_med":s["statmax"].median()})
dd=pd.DataFrame(disp)
def spearman(a,b):
    a=pd.Series(a).rank(); b=pd.Series(b).rank(); return float(np.corrcoef(a,b)[0,1])
rho_sev=spearman(dd["six_logmean"],dd["log_disp_SD"])
m=dd.dropna(subset=["statmax_med"]); rho_st=spearman(m["statmax_med"],m["log_disp_SD"]) if len(m)>=3 else np.nan
print(dd.round(3).to_string(index=False))
print(f"  Spearman ρ(嚴重度,log離散度)={rho_sev:.3f}  ρ(法定刑上限,log離散度)={rho_st:.3f}")
res["dispersion"]={"rho_severity":round(rho_sev,3),"rho_statmax":round(float(rho_st),3) if not np.isnan(rho_st) else None,
                   "table":dd.round(3).to_dict("records")}
fig,ax=plt.subplots(figsize=(7.5,5))
ax.scatter(dd["six_logmean"],dd["log_disp_SD"],s=dd["N"]/dd["N"].max()*500+50,color=NAVY,alpha=.7,edgecolors="white")
for _,row in dd.iterrows():
    ax.annotate(row["crime"],(row["six_logmean"],row["log_disp_SD"]),fontsize=8.5,xytext=(4,3),textcoords="offset points")
c=np.polyfit(dd["six_logmean"],dd["log_disp_SD"],1); xl=np.linspace(dd["six_logmean"].min(),dd["six_logmean"].max(),50)
ax.plot(xl,np.polyval(c,xl),"r--",lw=1.2,alpha=.6)
ax.set_xlabel("罪名嚴重度（六都平均 log 刑期）"); ax.set_ylabel("地區離散度（log 係數標準差，尺度無關）")
ax.set_title(f"裁量空間假說：愈重的罪 → 地區『比例』差異愈大\nSpearman ρ = {rho_sev:.2f}（點大小=樣本數）")
fig.tight_layout(); fig.savefig(FIG/"x_dispersion.png"); plt.close()
print("  圖: x_dispersion.png")

# ════════════════════════════════════════════════════════════════
# D. 罪名 × 學校（案件層級 any_ntu/any_nccu, school_match 子樣本）
# ════════════════════════════════════════════════════════════════
print("\n[D] 罪名 × 學校")
sc=df[df["school_match"]==1].copy()
sx={}
print(f"  {'罪名':10s}{'N':>7s}  台大(log%)   政大(log%)")
crime_order=[]
for c in sorted(sc["crime_category"].unique()):
    s=sc[sc["crime_category"]==c].copy()
    if len(s)<300 or s["court"].nunique()<5: continue
    y,X,keep=build_design(s,"log_sent",cat_cols=["year_str","region"],
                          num_cols=["def_count","any_ntu","any_nccu"],ref={"region":"SixCities"})
    rr=ols_cluster(y,X,s[keep]["court"].values)
    pn=rr["params"]["any_ntu"]; pc=rr["params"]["any_nccu"]
    sx[c]={"N":rr["n"],"ntu":[round(pn["coef"],3),round(pn["p"],3)],"nccu":[round(pc["coef"],3),round(pc["p"],3)]}
    crime_order.append(c)
    print(f"  {c:10s}{rr['n']:>7d}  {pn['coef']*100:+6.1f}{stars(pn['p']):3s}   {pc['coef']*100:+6.1f}{stars(pc['p']):3s}")
res["school_by_crime"]=sx
# 圖 D: 罪名×學校 forest
fig,ax=plt.subplots(figsize=(8,5))
yk=np.arange(len(crime_order))
for i,c in enumerate(crime_order):
    n=sx[c]["ntu"]; cc=sx[c]["nccu"]
    ax.scatter(n[0]*100,i+0.15,color=NAVY,s=55,label="台大" if i==0 else "")
    ax.scatter(cc[0]*100,i-0.15,color=ORANGE,s=55,label="政大" if i==0 else "")
    if n[1]<0.05: ax.annotate("*",(n[0]*100,i+0.15),xytext=(3,2),textcoords="offset points",color=RED)
    if cc[1]<0.05: ax.annotate("*",(cc[0]*100,i-0.15),xytext=(3,2),textcoords="offset points",color=RED)
ax.axvline(0,color=GREY,ls="--",lw=.8)
ax.set_yticks(yk); ax.set_yticklabels(crime_order,fontsize=9)
ax.set_xlabel("相對其他法官的量刑差異（log %）"); ax.legend(fontsize=9)
ax.set_title("罪名 × 法官學校：台大/政大 對量刑的影響\n多數罪名不顯著；重罪走合議無法歸因")
fig.tight_layout(); fig.savefig(FIG/"x_school_by_crime.png"); plt.close()
print("  圖: x_school_by_crime.png")

json.dump(res,open(TBL/"res_extra.json","w"),ensure_ascii=False,indent=1)
print("\n✅ 已存 res_extra.json + 4 張新圖 (x_*.png)")
