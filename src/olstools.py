# -*- coding: utf-8 -*-
"""純 numpy OLS + cluster-robust (CR1) SE。避免 statsmodels 依賴。"""
import numpy as np, pandas as pd

def _t_sf(t, df):
    # 雙尾 t-test p-value，不依賴 scipy。用常態近似 + 大樣本足夠;
    # 為穩健,對 df>1 用 Student-t 的數值積分近似 (Hill's approximation)。
    t=abs(float(t)); df=float(df)
    # 大 df 直接用常態
    if df>200:
        # 標準常態雙尾
        from math import erfc, sqrt
        return erfc(t/sqrt(2))
    # Student-t 雙尾 via incomplete beta (連分數)
    x=df/(df+t*t)
    a=df/2.0; b=0.5
    # regularized incomplete beta I_x(a,b) via continued fraction
    from math import lgamma, log, exp
    def betacf(a,b,x):
        MAXIT=200; EPS=3e-12; FPMIN=1e-300
        qab=a+b; qap=a+1; qam=a-1
        c=1.0; d=1-qab*x/qap
        if abs(d)<FPMIN: d=FPMIN
        d=1/d; h=d
        for m in range(1,MAXIT):
            m2=2*m
            aa=m*(b-m)*x/((qam+m2)*(a+m2))
            d=1+aa*d
            if abs(d)<FPMIN: d=FPMIN
            c=1+aa/c
            if abs(c)<FPMIN: c=FPMIN
            d=1/d; h*=d*c
            aa=-(a+m)*(qab+m)*x/((a+m2)*(qap+m2))
            d=1+aa*d
            if abs(d)<FPMIN: d=FPMIN
            c=1+aa/c
            if abs(c)<FPMIN: c=FPMIN
            d=1/d; de=d*c; h*=de
            if abs(de-1)<EPS: break
        return h
    bt=exp(lgamma(a+b)-lgamma(a)-lgamma(b)+a*log(x)+b*log(1-x))
    if x < (a+1)/(a+b+2):
        ix=bt*betacf(a,b,x)/a
    else:
        ix=1-bt*betacf(b,a,1-x)/b
    return ix  # = P(T^2 >= t^2) 雙尾

def ols_cluster(y, X, cluster):
    """y: array; X: DataFrame(含const); cluster: array. 回傳 dict."""
    cols=list(X.columns)
    Xm=X.values.astype(float); yv=np.asarray(y,float)
    n,k=Xm.shape
    XtX=Xm.T@Xm
    XtX_inv=np.linalg.pinv(XtX)
    beta=XtX_inv@(Xm.T@yv)
    resid=yv-Xm@beta
    # R^2
    ss_res=float(resid@resid); ss_tot=float(((yv-yv.mean())**2).sum())
    r2=1-ss_res/ss_tot if ss_tot>0 else np.nan
    # cluster meat
    cl=pd.Series(np.asarray(cluster)).astype(str).values
    uniq=pd.unique(cl); G=len(uniq)
    meat=np.zeros((k,k))
    for g in uniq:
        idx=np.where(cl==g)[0]
        Xg=Xm[idx]; eg=resid[idx]
        sg=Xg.T@eg
        meat+=np.outer(sg,sg)
    c=(G/(G-1))*((n-1)/(n-k))   # CR1 小樣本校正
    V=c*(XtX_inv@meat@XtX_inv)
    se=np.sqrt(np.diag(V))
    dfree=G-1
    out={}
    for i,name in enumerate(cols):
        t=beta[i]/se[i] if se[i]>0 else np.nan
        p=_t_sf(t,dfree) if se[i]>0 else np.nan
        out[name]=dict(coef=float(beta[i]),se=float(se[i]),t=float(t),p=float(p))
    return dict(params=out,n=int(n),k=int(k),G=int(G),r2=float(r2),cols=cols)

def build_design(df, y_col, cat_cols=None, num_cols=None, ref=None, drop_first=True):
    """建立含 const 的 design matrix。ref: {col: ref_level} 指定基準組。
    回傳 (y, X DataFrame)。"""
    cat_cols=cat_cols or []; num_cols=num_cols or []; ref=ref or {}
    parts=[]
    X=pd.DataFrame(index=df.index)
    X['const']=1.0
    for c in cat_cols:
        d=pd.get_dummies(df[c].astype(str),prefix=c)
        r=ref.get(c)
        if r is not None:
            rc=f"{c}_{r}"
            if rc in d.columns: d=d.drop(columns=[rc])
            else: d=d.iloc[:,1:]
        elif drop_first:
            d=d.iloc[:,1:]
        X=pd.concat([X,d.astype(float)],axis=1)
    for c in num_cols:
        X[c]=pd.to_numeric(df[c],errors='coerce').astype(float)
    y=pd.to_numeric(df[y_col],errors='coerce').astype(float)
    keep=y.notna() & X.notna().all(axis=1)
    return y[keep].values, X[keep], keep

def fmt(r, terms):
    lines=[]
    for t in terms:
        if t in r['params']:
            p=r['params'][t]
            star='***' if p['p']<0.01 else '**' if p['p']<0.05 else '*' if p['p']<0.1 else ''
            lines.append(f"  {t:32s} {p['coef']:9.3f} ({p['se']:6.3f}) p={p['p']:.4f} {star}")
    return "\n".join(lines)
