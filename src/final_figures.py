# -*- coding: utf-8 -*-
"""
src/final_figures.py
期末新增分析 + 圖（罪名跨源歸一化、英文標籤版；在 Mac 可改 font 為 Heiti TC 重產中文版）。
產出 output_trial/figures/x_*.png + tables/res_extra.json
跑法：python -m src.final_figures
"""
import sys, json, ast, re
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent; sys.path.insert(0,str(ROOT))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 字型：Mac 上若有 Heiti TC/PingFang 用中文；否則(沙盒)用 DejaVu 英文
CJK=None
for name in ["Heiti TC","PingFang TC","Noto Sans CJK TC"]:
    try:
        p=fm.findfont(name, fallback_to_default=False)
        if p: CJK=name; break
    except Exception: pass
plt.rcParams["font.sans-serif"]=[CJK] if CJK else ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False
plt.rcParams.update({"figure.dpi":150,"axes.grid":True,"grid.alpha":.3})
ZH = CJK is not None
def T(zh,en): return zh if ZH else en   # 標籤雙語切換

NAVY="#1f3a5f"; ORANGE="#e08a1e"; RED="#c0392b"; TEAL="#178a8a"; GREY="#888"
from src.shared import load_data, _REGION_ORDER, _REGION_LABEL, get_region
from src.judge_school import build_judge_school_dict, add_judge_features
from src.olstools import ols_cluster, build_design
FIG=ROOT/"output_trial"/"figures"; TBL=ROOT/"output_trial"/"tables"
REGN=_REGION_ORDER[1:]
REN={'SixCities':'SixCities','North_NonSix':'North','Central_NonSix':'Central',
     'South_NonSix':'South','East':'East','Islands':'Islands'}
def rlbl(r): return _REGION_LABEL[r] if ZH else REN[r]

df,_=load_data(drop_unknown_eligible=False, exclude_procedural=True, trial_only=True, keep_zero_sent=True)
df=df[df["region"].notna()].copy()
df["def_count"]=pd.to_numeric(df.get("def_count",1),errors="coerce").fillna(1).clip(1,20)
df["year_str"]=df["year"].astype(str)
df=add_judge_features(df, build_judge_school_dict())
def harmonize(c):
    c=str(c)
    if '毒品' in c: return '毒品'
    if '詐欺' in c: return '詐欺'
    if '竊盜' in c: return '竊盜'
    if '殺人' in c and '過失' not in c: return '殺人'
    if '槍砲' in c: return '槍砲'
    if '妨害性自主' in c: return '妨害性自主'
    if ('搶奪' in c) or ('強盜' in c): return '搶奪暨強盜'
    if c in ('傷害','傷害等'): return '傷害'
    return None
df["crime_h"]=df["crime_category"].apply(harmonize)
CR=['殺人','搶奪暨強盜','槍砲','妨害性自主','毒品','詐欺','傷害','竊盜']
CREN={'殺人':'Homicide','搶奪暨強盜':'Robbery','槍砲':'Firearms','妨害性自主':'SexOff',
      '毒品':'Drugs','詐欺':'Fraud','傷害':'Assault','竊盜':'Theft'}
def clbl(c): return c if ZH else CREN[c]
def stars(p): return "***" if p<0.01 else "**" if p<0.05 else "*" if p<0.1 else ""
res={}

# ───────── A. ≤6個月 DID + Event study ─────────
d=df[df["eligible"]!=-1].copy(); d["eligible"]=d["eligible"].astype(int)
d["short"]=((d["sent"]>0)&(d["sent"]<=6)).astype(int); d["post"]=(d["year"]>=2021).astype(int)
y,X,keep=build_design(d,"short",cat_cols=["year_str","crime_category","region"],ref={"region":"SixCities"})
sub=d[keep]; X=X.copy()
X.insert(1,"eligible",sub["eligible"].values.astype(float))
X.insert(2,"ep",(sub["eligible"]*sub["post"]).values.astype(float))
r=ols_cluster(y,X,sub["court"].values); ep=r["params"]["ep"]
res["short_did"]={"coef":round(ep["coef"],4),"se":round(ep["se"],4),"p":round(ep["p"],4),"n":r["n"]}
# event study
yrs=sorted(d["year"].unique()); BASE=2020
y,X,keep=build_design(d,"short",cat_cols=["year_str","crime_category","region"],ref={"region":"SixCities"})
sub=d[keep].copy(); X=X.copy(); X.insert(1,"eligible",sub["eligible"].values.astype(float))
for yr in yrs:
    if yr!=BASE: X[f"e{yr}"]=((sub["eligible"]==1)&(sub["year"]==yr)).values.astype(float)
r=ols_cluster(y,X,sub["court"].values)
ev=[(yr,0,0,np.nan) if yr==BASE else (yr,r["params"][f"e{yr}"]["coef"],r["params"][f"e{yr}"]["se"],r["params"][f"e{yr}"]["p"]) for yr in yrs]
evdf=pd.DataFrame(ev,columns=["year","coef","se","p"])
res["short_eventstudy"]=evdf.round(4).to_dict("records")
share=d[d["sent"]>0].groupby(["year","eligible"])["short"].mean().unstack(); share.columns=["inel","el"]
fig,axes=plt.subplots(1,2,figsize=(12,4.4))
ax=axes[0]
ax.plot(share.index,share["el"],"o-",color=NAVY,lw=2,label=T("可易科（最重本刑≤5年）","Eligible (≤5yr statutory)"))
ax.plot(share.index,share["inel"],"s--",color=RED,lw=2,label=T("不可易科（重罪）","Ineligible (heavy)"))
ax.axvline(2020.5,color=GREY,ls=":",lw=1.2)
ax.set_title(T("入監案件中『判≤6個月(可易科長度)』比例","Share of prison cases sentenced ≤6 months"))
ax.set_xlabel(T("年份","Year")); ax.set_ylabel(T("P(刑期≤6月|入監)","P(sent≤6 | imprisoned)")); ax.legend(fontsize=8)
ax=axes[1]; ax.axhline(0,color=GREY,lw=.8)
ax.errorbar(evdf["year"],evdf["coef"],yerr=1.96*evdf["se"],fmt="o-",color=NAVY,capsize=3)
ax.axvline(2020.5,color=RED,ls="--",lw=1.2)
for _,row in evdf.iterrows():
    if not np.isnan(row.p) and row.p<0.05:
        ax.annotate(stars(row.p),(row.year,row.coef),textcoords="offset points",xytext=(0,6),ha="center",color=RED)
ax.set_title(T("事件研究：可易科×年(基準2020)\n前期不平行；2021後上升但非單調","Event study: eligible×year (base 2020)"))
ax.set_xlabel(T("年份","Year")); ax.set_ylabel(T("可易科×年係數","eligible×year coef"))
fig.tight_layout(); fig.savefig(FIG/"x_short_did.png"); plt.close()
print("x_short_did.png  DID short elig×post =",res["short_did"])

# ───────── B. 法院固定效果分解 ─────────
y,X,keep=build_design(df,"log_sent",cat_cols=["court","crime_category","year_str"])
r=ols_cluster(y,X,df[keep]["court"].values)
cc={k.replace("court_",""):v["coef"] for k,v in r["params"].items() if k.startswith("court_")}
cdf=pd.DataFrame([{"court":c,"region":get_region(c),"coef":v} for c,v in cc.items()]).dropna(subset=["region"])
grand=cdf["coef"].mean(); betw=cdf.groupby("region")["coef"].transform("mean")
ssb=((betw-grand)**2).sum(); ssw=((cdf["coef"]-betw)**2).sum(); bshare=ssb/(ssb+ssw)
res["court_decomp"]={"between_share":round(float(bshare),4),"n_courts":int(len(cdf))}
pal={'SixCities':NAVY,'North_NonSix':TEAL,'Central_NonSix':ORANGE,'South_NonSix':RED,'East':"#7d3c98",'Islands':"#c2185b"}
cdf["ro"]=cdf["region"].map({r:i for i,r in enumerate(_REGION_ORDER)})
cdf=cdf.sort_values(["ro","coef"]); fig,ax=plt.subplots(figsize=(7.5,6)); yi=0; yt=[]; yl=[]
for rg in _REGION_ORDER:
    g=cdf[cdf["region"]==rg]
    for _,row in g.iterrows():
        ax.scatter(row["coef"],yi,color=pal[rg],s=42)
        yt.append(yi); yl.append(row["court"].replace("臺灣","").replace("福建","").replace("地方法院","")); yi+=1
    ax.scatter(g["coef"].mean(),yi-0.5,marker="|",s=350,color=pal[rg]); yi+=0.7
ax.set_yticks(yt); ax.set_yticklabels(yl,fontsize=6.5)
ax.set_xlabel(T("法院固定效果(對數刑期,控罪名+年份)","Court FE (log sentence, crime+year ctrl)"))
ax.set_title(T(f"各法院量刑(依地區著色)：地區間僅佔{bshare*100:.0f}%",
               f"Court-level sentencing by region: between-region only {bshare*100:.0f}%"))
fig.tight_layout(); fig.savefig(FIG/"x_court_forest.png"); plt.close()
print(f"x_court_forest.png  between-region share={bshare*100:.1f}% n_courts={len(cdf)}")

# ───────── C. 罪名地區效應 heatmap (harmonized) ─────────
COL=[rlbl(r) for r in REGN]; coef=pd.DataFrame(index=CR,columns=COL,dtype=float); pv=coef.copy()
hrows=[]
for c in CR:
    s=df[df["crime_h"]==c].copy()
    if len(s)<200: continue
    y,X,keep=build_design(s,"log_sent",cat_cols=["region","year_str"],ref={"region":"SixCities"})
    rr=ols_cluster(y,X,s[keep]["court"].values)
    row={"crime":c,"N":len(s)}
    for rg in REGN:
        k=f"region_{rg}"; col=rlbl(rg); n=(s["region"]==rg).sum()
        if k in rr["params"] and n>=30:
            coef.loc[c,col]=rr["params"][k]["coef"]; pv.loc[c,col]=rr["params"][k]["p"]; row[REN[rg]]=round(rr["params"][k]["coef"],3)
    hrows.append(row)
res["crime_heatmap"]=hrows
V=coef.astype(float).values; vmax=np.nanmax(np.abs(V))
fig,ax=plt.subplots(figsize=(7.5,6)); im=ax.imshow(V,cmap="RdBu_r",aspect="auto",vmin=-vmax,vmax=vmax)
plt.colorbar(im,ax=ax,label=T("係數(對數刑期,相對六都)","coef (log sent, vs SixCities)"),shrink=.8)
ax.set_xticks(range(len(COL))); ax.set_xticklabels(COL,fontsize=9)
ax.set_yticks(range(len(CR))); ax.set_yticklabels([clbl(c) for c in CR],fontsize=10)
ax.set_title(T("各罪名地區效應(跨源歸一化) ●p<0.05","Regional effect by crime (harmonized) ●p<0.05"))
for i,c in enumerate(CR):
    for j,col in enumerate(COL):
        v=coef.iloc[i,j]; p=pv.iloc[i,j]
        if pd.isna(v): ax.text(j,i,"-",ha="center",va="center",color="#999"); continue
        fc="white" if abs(v)>vmax*.55 else "black"
        if not pd.isna(p) and p<0.05: ax.text(j,i-0.16,"*",ha="center",va="center",color=fc,fontsize=14)
        ax.text(j,i+0.2,f"{v:+.2f}",ha="center",va="center",color=fc,fontsize=7)
fig.tight_layout(); fig.savefig(FIG/"x_crime_heatmap.png"); plt.close()
print("x_crime_heatmap.png")

# ───────── D. 尺度無關 裁量→離散度 ─────────
disp=[]
for c in CR:
    s=df[df["crime_h"]==c]
    if len(s)<200: continue
    base=s[s["region"]=="SixCities"]["log_sent"].mean()
    coefs=[s[s["region"]==rg]["log_sent"].mean()-base for rg in REGN if (s["region"]==rg).sum()>=100]
    if len(coefs)<3: continue
    disp.append({"crime":c,"N":len(s),"sd":round(float(np.std(coefs)),3),"sev":round(float(base),3)})
dd=pd.DataFrame(disp)
def sp(a,b): a=pd.Series(a).rank(); b=pd.Series(b).rank(); return float(np.corrcoef(a,b)[0,1])
rho=sp(dd["sev"],dd["sd"]); res["dispersion"]={"rho_severity":round(rho,3),"table":dd.to_dict("records")}
fig,ax=plt.subplots(figsize=(7,5))
ax.scatter(dd["sev"],dd["sd"],s=dd["N"]/dd["N"].max()*450+50,color=NAVY,alpha=.7,edgecolors="white")
for _,row in dd.iterrows(): ax.annotate(clbl(row["crime"]),(row["sev"],row["sd"]),fontsize=8.5,xytext=(4,3),textcoords="offset points")
ax.set_xlabel(T("罪名嚴重度(六都平均對數刑期)","Severity (SixCities mean log sent)"))
ax.set_ylabel(T("地區離散度(對數係數SD,尺度無關)","Regional dispersion (SD of log effects)"))
ax.set_title(T(f"嚴重度與地區離散度：無系統關係 (Spearman ρ={rho:.2f})",
               f"Severity vs regional dispersion: NO clear link (ρ={rho:.2f})"))
fig.tight_layout(); fig.savefig(FIG/"x_dispersion.png"); plt.close()
print(f"x_dispersion.png  rho={rho:.3f}")

# ───────── E. 罪名×學校 (harmonized, school_match) ─────────
sc=df[(df["school_match"]==1)&(df["crime_h"].notna())]; sx={}; order=[]
for c in CR:
    s=sc[sc["crime_h"]==c].copy()
    if len(s)<300 or s["court"].nunique()<5: continue
    y,X,keep=build_design(s,"log_sent",cat_cols=["year_str","region"],num_cols=["def_count","any_ntu","any_nccu"],ref={"region":"SixCities"})
    rr=ols_cluster(y,X,s[keep]["court"].values)
    pn=rr["params"]["any_ntu"]; pc=rr["params"]["any_nccu"]
    sx[c]={"N":rr["n"],"ntu":[round(pn["coef"],3),round(pn["p"],3)],"nccu":[round(pc["coef"],3),round(pc["p"],3)]}; order.append(c)
res["school_by_crime"]=sx
fig,ax=plt.subplots(figsize=(8,5)); yk=np.arange(len(order))
for i,c in enumerate(order):
    n=sx[c]["ntu"]; cc2=sx[c]["nccu"]
    ax.scatter(n[0]*100,i+0.15,color=NAVY,s=55,label=T("台大","NTU") if i==0 else "")
    ax.scatter(cc2[0]*100,i-0.15,color=ORANGE,s=55,label=T("政大","NCCU") if i==0 else "")
    if n[1]<0.05: ax.annotate("*",(n[0]*100,i+0.15),xytext=(3,2),textcoords="offset points",color=RED)
    if cc2[1]<0.05: ax.annotate("*",(cc2[0]*100,i-0.15),xytext=(3,2),textcoords="offset points",color=RED)
ax.axvline(0,color=GREY,ls="--",lw=.8); ax.set_yticks(yk); ax.set_yticklabels([clbl(c) for c in order],fontsize=9)
ax.set_xlabel(T("相對其他法官的量刑差異(對數%)","Diff vs other judges (log %)")); ax.legend(fontsize=9)
ax.set_title(T("罪名×法官學校：方向不一致、與法院共線\n總體M5不顯著→非地區差異機制",
               "Crime × judge school: incoherent, confounded with court"))
fig.tight_layout(); fig.savefig(FIG/"x_school_by_crime.png"); plt.close()
print("x_school_by_crime.png")

json.dump(res,open(TBL/"res_extra.json","w"),ensure_ascii=False,indent=1)
print("\n字型:",("中文 "+CJK) if ZH else "英文(DejaVu)","| 已存 res_extra.json")
