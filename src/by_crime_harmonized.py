# -*- coding: utf-8 -*-
"""罪名歸一化後的 by-crime 地區效應 heatmap（跨資料源一致），含 N 與顯著性。
輸出 output_trial/figures/x_crime_heatmap.png + tables/crime_region_harmonized.csv"""
import sys; from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent; sys.path.insert(0,str(ROOT))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
fp="/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
fm.fontManager.addfont(fp); plt.rcParams["font.family"]=fm.FontProperties(fname=fp).get_name()
plt.rcParams["axes.unicode_minus"]=False
from src.shared import load_data, _REGION_ORDER, _REGION_LABEL
from src.olstools import ols_cluster, build_design

df,_=load_data(drop_unknown_eligible=False, exclude_procedural=True, trial_only=True, keep_zero_sent=True)
df=df[df["region"].notna()].copy()
df["year_str"]=df["year"].astype(str)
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
REGN=_REGION_ORDER[1:]; COL=[_REGION_LABEL[r] for r in REGN]
coef=pd.DataFrame(index=CR,columns=COL,dtype=float)
pval=pd.DataFrame(index=CR,columns=COL,dtype=float)
N=pd.DataFrame(index=CR,columns=COL,dtype=float)
rows=[]
for c in CR:
    s=df[df['crime_h']==c].copy()
    if len(s)<200: continue
    y,X,keep=build_design(s,'log_sent',cat_cols=['region','year_str'],ref={'region':'SixCities'})
    r=ols_cluster(y,X,s[keep]['court'].values)
    for rg in REGN:
        k=f'region_{rg}'; col=_REGION_LABEL[rg]
        nrg=(s['region']==rg).sum(); N.loc[c,col]=nrg
        if k in r['params'] and nrg>=30:
            coef.loc[c,col]=r['params'][k]['coef']; pval.loc[c,col]=r['params'][k]['p']
    rows.append({'crime':c,'N':len(s),**{_REGION_LABEL[rg]:round(coef.loc[c,_REGION_LABEL[rg]],3) if not pd.isna(coef.loc[c,_REGION_LABEL[rg]]) else None for rg in REGN}})
pd.DataFrame(rows).to_csv(ROOT/"output_trial"/"tables"/"crime_region_harmonized.csv",index=False,encoding="utf-8-sig")

V=coef.astype(float).values; vmax=np.nanmax(np.abs(V))
fig,ax=plt.subplots(figsize=(7.5,6))
im=ax.imshow(V,cmap="RdBu_r",aspect="auto",vmin=-vmax,vmax=vmax)
plt.colorbar(im,ax=ax,label="係數（log 刑期，相對六都）",shrink=0.8)
ax.set_xticks(range(len(COL))); ax.set_xticklabels(COL,fontsize=9)
ax.set_yticks(range(len(CR))); ax.set_yticklabels(CR,fontsize=10)
ax.set_title("各罪名地區效應（罪名已跨源歸一化）\n● p<0.05；數字=係數；灰=樣本<30",fontsize=10)
for i,c in enumerate(CR):
    for j,col in enumerate(COL):
        v=coef.iloc[i,j]; p=pval.iloc[i,j]
        if pd.isna(v):
            ax.text(j,i,"—",ha="center",va="center",color="#999",fontsize=9); continue
        fc="white" if abs(v)>vmax*0.55 else "black"
        mk="●" if (not pd.isna(p) and p<0.05) else ""
        ax.text(j,i-0.16,mk,ha="center",va="center",color=fc,fontsize=11)
        ax.text(j,i+0.22,f"{v:+.2f}",ha="center",va="center",color=fc,fontsize=7)
plt.tight_layout(); fig.savefig(ROOT/"output_trial"/"figures"/"x_crime_heatmap.png",dpi=150); plt.close()
print("圖: x_crime_heatmap.png")
print(pd.DataFrame(rows).to_string(index=False))
