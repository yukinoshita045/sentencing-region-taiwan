# -*- coding: utf-8 -*-
"""v3 三個新方向的實證支撐:
1. ≤6個月易科框架: P(0<sent<=6) by eligible×year (extensive/intensive margin)
2. 罪名 × 學校 (solo, 控制後 台大/政大 各罪名效應)
3. 尺度無關的「裁量→地區離散度」: log離散度 vs 法定刑上限 (Spearman)
"""
import pandas as pd, numpy as np, json, re, ast
from pathlib import Path
from itertools import combinations
from olstools import ols_cluster, build_design
PROJ=Path("/sessions/jolly-amazing-babbage/mnt/跨領域統計_地區性對於刑期的影響")
OUT=Path("/sessions/jolly-amazing-babbage/mnt/outputs")
DATA=PROJ/"code 2/code/data"
ana=pd.read_pickle(OUT/"analysis.pkl")
full=pd.read_pickle(OUT/"full_built.pkl")
res={}

def src(y): return 'DB' if y in (2022,2024) else 'xlsx'

# ════════════════════════════════════════════════
# 1. ≤6個月 易科框架
# ════════════════════════════════════════════════
print("="*60); print("【1】≤6個月 易科罰金框架"); print("="*60)
f=full[full['eligible'].notna()].copy()
f['eligible']=f['eligible'].astype(int)
f['imprison']=(f['sent']>0).astype(int)               # 是否實際入監(有刑期月數)
f['short']=((f['sent']>0)&(f['sent']<=6)).astype(int)  # 0<sent<=6 (可易科長度)
# 各年各組: P(sent=0)無監禁, P(0<sent<=6)短刑, 及短刑佔「有刑期」比例
print("\n年 來源 | elig | N | P(sent=0) | P(0<s<=6) | 短刑佔入監%")
rows=[]
for (yr,el),g in f.groupby(['year','eligible']):
    n=len(g); p0=(g['sent']==0).mean(); psh=g['short'].mean()
    share_in=g['short'].sum()/max((g['sent']>0).sum(),1)
    rows.append(dict(year=yr,eligible=el,N=n,p_zero=round(p0,3),
                     p_short=round(psh,3),short_of_imprison=round(share_in,3),src=src(yr)))
rd=pd.DataFrame(rows)
# 印 eligible=1 vs 0 短刑佔入監比例 對照
piv=rd.pivot(index='year',columns='eligible',values='short_of_imprison')
piv.columns=['ineligible','eligible']
piv['src']=[src(y) for y in piv.index]
print("\n短刑(0<s<=6)佔『入監案件』比例, by year:")
print(piv.to_string())
res['short_share_of_imprison']=piv.reset_index().to_dict(orient='records')

# 也報 P(0<sent<=6) 佔全部
piv2=rd.pivot(index='year',columns='eligible',values='p_short')
piv2.columns=['ineligible','eligible']; piv2['src']=[src(y) for y in piv2.index]
print("\nP(0<sent<=6) 佔全部案件, by year:")
print(piv2.round(3).to_string())
res['p_short_all']=piv2.reset_index().round(4).to_dict(orient='records')

# 簡單 LPM DID: short ~ eligible*post2021 + crime + year + region (sent>0 子樣本 -> intensive)
g=ana[ana['eligible'].notna()].copy(); g['eligible']=g['eligible'].astype(int)
g['short']=((g['sent']>0)&(g['sent']<=6)).astype(int)
g['post']=(g['year']>=2021).astype(int); g['yearstr']=g['year'].astype(str)
y,X,keep=build_design(g,'short',cat_cols=['yearstr','crime_category','region'],
                      ref={'region':'SixCities','yearstr':'2011'})
sub=g[keep]; X=X.copy()
X.insert(1,'eligible',sub['eligible'].values.astype(float))
X.insert(2,'elig_post',(sub['eligible']*sub['post']).values.astype(float))
r=ols_cluster(y,X,sub['court'].values)
ep=r['params']['elig_post']
print(f"\nLPM DID (outcome=P(0<sent<=6), sent>0樣本): elig×post2021 = {ep['coef']:+.4f} (se {ep['se']:.4f}, p {ep['p']:.4f})")
res['short_did']=[round(ep['coef'],4),round(ep['se'],4),round(ep['p'],4),r['n']]

# ════════════════════════════════════════════════
# 2. 罪名 × 學校 (solo, 控制 year+region+def_count)
# ════════════════════════════════════════════════
print("\n"+"="*60); print("【2】罪名 × 學校 (獨任, 台大/政大 vs 其他校)"); print("="*60)
solo=ana[(ana['solo']==1)&ana['solo_school'].notna()].copy()
solo['yearstr']=solo['year'].astype(str); solo['logsent']=np.log(solo['sent'])
solo['def_count']=pd.to_numeric(solo['def_count'],errors='coerce').fillna(1)
sx={}
print(f"\n{'罪名':10s}{'N':>6s}{'N台大':>6s} 台大(log%)      政大(log%)")
for crime in sorted(solo['crime_category'].unique()):
    s=solo[solo['crime_category']==crime].copy()
    if len(s)<300 or s['court'].nunique()<5: continue
    s['is_ntu']=(s['solo_school']=='台大').astype(float)
    s['is_nccu']=(s['solo_school']=='政大').astype(float)
    y,X,keep=build_design(s,'logsent',cat_cols=['yearstr','region'],
                          num_cols=['def_count','is_ntu','is_nccu'],
                          ref={'region':'SixCities','yearstr':str(s['year'].min())})
    rr=ols_cluster(y,X,s[keep]['court'].values)
    pn=rr['params']['is_ntu']; pc=rr['params']['is_nccu']
    def st(p): return '***' if p<0.01 else '**' if p<0.05 else '*' if p<0.1 else ''
    sx[crime]={'N':rr['n'],'N_ntu':int((s['solo_school']=='台大').sum()),
               'ntu':[round(pn['coef'],3),round(pn['p'],3)],'nccu':[round(pc['coef'],3),round(pc['p'],3)]}
    print(f"{crime:10s}{rr['n']:>6d}{sx[crime]['N_ntu']:>6d}  {pn['coef']*100:+6.1f}{st(pn['p']):3s}      {pc['coef']*100:+6.1f}{st(pc['p']):3s}")
res['school_by_crime']=sx

# ════════════════════════════════════════════════
# 3. 尺度無關 裁量→地區離散度
# ════════════════════════════════════════════════
print("\n"+"="*60); print("【3】尺度無關: log地區離散度 vs 法定刑上限"); print("="*60)
# 3a. 各罪名 log 地區係數的離散度 (只用 N>=100 的可靠地區), sent>0
ana['logsent']=np.log(ana['sent'])
REG=['North_NonSix','Central_NonSix','South_NonSix','East','Islands']
disp=[]
for crime in sorted(ana['crime_category'].unique()):
    s=ana[ana['crime_category']==crime]
    base=s[s['region']=='SixCities']['logsent'].mean()
    coefs=[]
    for rg in REG:
        sr=s[s['region']==rg]
        if len(sr)>=100:
            coefs.append(sr['logsent'].mean()-base)
    if len(coefs)>=3:
        disp.append({'crime':crime,'N':len(s),
                     'log_dispersion_SD':round(np.std(coefs),4),
                     'log_range':round(max(coefs)-min(coefs),4),
                     'six_median':s[s['region']=='SixCities']['sent'].median(),
                     'six_logmean':round(base,3)})
dd=pd.DataFrame(disp)

# 3b. 法定刑上限 proxy: 各案 cited articles 的 max(最高本刑), 再取各罪名中位數
law_files={"中華民國刑法":"刑法_整理後.csv","毒品危害防制條例":"毒品危害防制條例_整理後.csv",
           "兒童及少年性剝削防制條例":"兒少性剝削防制條例_整理後.csv","槍砲彈藥刀械管制條例":"槍砲彈藥刀械管制條例_整理後.csv"}
maxdict={}
for name,fn in law_files.items():
    ldf=pd.read_csv(DATA/fn,dtype=str).fillna("")
    ldf.columns=[c.replace('﻿','').strip() for c in ldf.columns]
    ldf['法']=ldf['法'].str.strip(); ldf['最高本刑']=pd.to_numeric(ldf['最高本刑'],errors='coerce')
    maxdict[name]=ldf.drop_duplicates('法').set_index('法')['最高本刑'].to_dict()
def case_statmax(s):
    try: items=ast.literal_eval(s)
    except: return np.nan
    if not isinstance(items,list): return np.nan
    mx=[]
    for e in items:
        e=str(e); pre=e.split(' 第')[0].strip()
        if pre not in maxdict: continue
        m=re.search(r'第\s*([^條]+?)\s*條',e)
        if not m: continue
        for a in re.split(r'[、\s,，]+',m.group(1)):
            a=a.strip()
            if a in maxdict[pre] and not np.isnan(maxdict[pre][a]):
                mx.append(maxdict[pre][a])
    return max(mx) if mx else np.nan
ana['statmax']=ana['law_used'].apply(case_statmax)
stat_by_crime=ana.groupby('crime_category')['statmax'].median()
dd['stat_max_median']=dd['crime'].map(stat_by_crime)
print(dd.to_string(index=False))

# Spearman (rank corr) 不用 scipy
def spearman(x,y):
    x=pd.Series(x).rank(); y=pd.Series(y).rank()
    return np.corrcoef(x,y)[0,1]
m=dd.dropna(subset=['stat_max_median'])
rho_sev=spearman(dd['six_logmean'],dd['log_dispersion_SD'])
rho_stat=spearman(m['stat_max_median'],m['log_dispersion_SD'])
print(f"\nSpearman ρ(嚴重度 six_logmean, log離散度SD) = {rho_sev:.3f}  (n={len(dd)})")
print(f"Spearman ρ(法定刑上限中位數, log離散度SD)   = {rho_stat:.3f}  (n={len(m)})")
res['dispersion']={'table':dd.round(3).to_dict(orient='records'),
                   'rho_severity':round(float(rho_sev),3),'rho_statmax':round(float(rho_stat),3)}

json.dump(res,open(OUT/"res_v3.json","w"),ensure_ascii=False,indent=1)
print("\n已存 res_v3.json")
