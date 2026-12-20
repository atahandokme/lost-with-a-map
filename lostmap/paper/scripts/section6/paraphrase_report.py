#!/usr/bin/env python
"""Paraphrase-robustness report: Base LM vs SAC-P under gpt-4o-mini
naturalized user utterances, TEST1000, five-checkpoint panel. Same estimators as the T5/few-shot
reports: goal-paired bootstrap (2000, seed 954100), exact McNemar, Holm within family. Also the
template-vs-paraphrase contrast per arm, paired by goal, and the paraphraser gate counters.
READ-ONLY. Writes PARAPHRASE_REPORT.txt / .json."""
import json, glob, collections
from math import lgamma, log, exp
from pathlib import Path
import numpy as np
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1])); import scorer as SC      # corrected query scorer (dontcare = no constraint)
R=Path(str(__import__("pathlib").Path(__file__).resolve().parents[2])); PANEL=["qwen7b","llama8b","mistral7b","olmo7b","olmo32b"]
NAME={"qwen7b":"Qwen-7B","llama8b":"Llama-8B","mistral7b":"Mistral-7B","olmo7b":"OLMo-7B","olmo32b":"OLMo-32B"}
NB,SEED=2000,954100
# closed_loop.py layout: template runs under runs/, paraphrased runs (--paraphrase) under runs_paraphrase/
PAT={"BASE_T":"results/section6/runs/{m}/BASE/test1000_shard*.json",
     "SAC_T":"results/section6/runs/{m}/LSX__R-CUE__A-70__D-50__V-HIST__P-EV/test1000_shard*.json",
     "BASE_P":"results/section6/runs_paraphrase/{m}/BASE__PARAPHRASE/test1000_shard*.json",
     "SAC_P":"results/section6/runs_paraphrase/{m}/LSX__R-CUE__A-70__D-50__V-HIST__P-EV__PARAPHRASE/test1000_shard*.json"}
LABEL={"BASE_T":"Base LM (template)","SAC_T":"SAC-P (template)","BASE_P":"Base LM (paraphrased)","SAC_P":"SAC-P (paraphrased)"}
def mcnemar(b,c):
    n=b+c
    if n==0: return 1.0
    lc=lambda n,k: lgamma(n+1)-lgamma(k+1)-lgamma(n-k+1)
    return min(1.0,2*sum(exp(lc(n,k)+n*log(.5)) for k in range(0,min(b,c)+1)))
def holm(ps):
    idx=sorted(range(len(ps)),key=lambda i:ps[i]); out=[0.0]*len(ps); run=0.0
    for r,i in enumerate(idx): run=max(run,(len(ps)-r)*ps[i]); out[i]=min(1.0,run)
    return out
def load(m,a):
    G={}; nsh=0; gate=collections.Counter()
    for f in sorted(glob.glob(str(R/PAT[a].format(m=m)))):
        d=json.load(open(f)); nsh+=1; pc=(d.get("meta") or {}).get("paraphrase") or {}
        for k,v in pc.items(): gate[k]+=v
        for g in SC.rescore_goals(d["goals"]):
            ts=[t for t in g["turns"] if t.get("eval")]; ex=[t["eval"]["executed"] for t in ts]; na=[t["eval"]["native"] for t in ts]
            pn=sum(e["exact"] for e,v in zip(ex,na) if v["exact"]==1); pd=sum(1 for v in na if v["exact"]==1)
            rn=sum(e["exact"] for e,v in zip(ex,na) if v["exact"]==0); rd=sum(1 for v in na if v["exact"]==0)
            de=sum(1 for e,v in zip(ex,na) if v["exact"]==1 and e["exact"]==0)
            G[g["seed"]]=dict(success=int(g["success"]),exact=float(np.mean([e["exact"] for e in ex])) if ex else None,db=float(np.mean([e["db_equiv"] for e in ex])) if ex else None,
                              n_search=len(ts),pres_n=pn,pres_d=pd,rep_n=rn,rep_d=rd,destr=de,turns=g.get("turns_n",len(g["turns"])))
    return G,nsh,gate
D={};NS={};GATE={}
for m in PANEL:
    for a in PAT: D[(m,a)],NS[(m,a)],GATE[(m,a)]=load(m,a)
L=[]; P=lambda *x: L.append(" ".join(str(i) for i in x)); H=lambda t:(P("="*100),P(t),P("="*100))
OUT={}
H("0. COMPLETENESS + PARAPHRASER GATE (per arm, per model)")
P(f"  {'model':10s} {'arm':22s} {'shards':>6s} {'goals':>6s} {'para turns':>10s} {'API calls':>9s} {'cache hit':>9s} {'gate fail 1st':>13s} {'rescued':>8s} {'fallback':>9s} {'fallback rate':>13s} {'api err':>7s}")
for m in PANEL:
    for a in ("BASE_P","SAC_P"):
        g=GATE[(m,a)]; t=g.get("turns",0)
        P(f"  {NAME[m]:10s} {LABEL[a]:22s} {NS[(m,a)]:6d} {len(D[(m,a)]):6d} {t:10d} {g.get('calls',0):9d} {g.get('cache_hits',0):9d} {g.get('gate_fail_first',0):13d} {g.get('retry_rescued',0):8d} {g.get('fallback',0):9d} {(g.get('fallback',0)/t if t else float('nan')):13.4f} {g.get('api_error',0):7d}")
        OUT[f"gate/{a}/{m}"]=dict(g); OUT[f"gate/{a}/{m}"]["fallback_rate"]=(g.get('fallback',0)/t if t else None)
H("1. LEVELS per checkpoint (success / exact / db / preservation / repair / destructive per goal)")
P(f"  {'model':10s} {'arm':22s} {'n':>5s} {'success':>8s} {'exact':>7s} {'db':>7s} {'preserv':>8s} {'repair':>7s} {'destr/goal':>11s} {'dlg turns':>10s}")
def lev(m,a):
    g=D[(m,a)]; v=list(g.values())
    if not v: return None
    pn=sum(x['pres_n'] for x in v); pd=sum(x['pres_d'] for x in v); rn=sum(x['rep_n'] for x in v); rd=sum(x['rep_d'] for x in v)
    return dict(n=len(v),success=np.mean([x['success'] for x in v]),exact=np.mean([x['exact'] for x in v if x['exact'] is not None]),db=np.mean([x['db'] for x in v if x['db'] is not None]),
                pres=pn/max(pd,1),rep=rn/max(rd,1),destr=sum(x['destr'] for x in v)/len(v),turns=np.mean([x['turns'] for x in v]))
for a in ("BASE_T","BASE_P","SAC_T","SAC_P"):
    rows=[]
    for m in PANEL:
        o=lev(m,a)
        if o is None: P(f"  {NAME[m]:10s} {LABEL[a]:22s} (no data)"); continue
        rows.append(o); OUT[f"level/{a}/{m}"]=o
        P(f"  {NAME[m]:10s} {LABEL[a]:22s} {o['n']:5d} {o['success']:8.3f} {o['exact']:7.3f} {o['db']:7.3f} {o['pres']:8.3f} {o['rep']:7.3f} {o['destr']:11.3f} {o['turns']:10.1f}")
    if len(rows)==len(PANEL):
        mac={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!="n"}; OUT[f"level/{a}/MACRO"]=mac
        P(f"  {'MACRO':10s} {LABEL[a]:22s} {'':5s} {mac['success']:8.3f} {mac['exact']:7.3f} {mac['db']:7.3f} {mac['pres']:8.3f} {mac['rep']:7.3f} {mac['destr']:11.3f} {mac['turns']:10.1f}")
    P("")
def contrast(x,y,title):
    H(f"{title}   (orientation: {LABEL[x]}  MINUS  {LABEL[y]}; goal-paired)")
    rows=[];ps=[]
    P(f"  {'model':10s} {'n':>5s} {'dSucc':>7s} {'95% CI':>18s} {'win/lose':>9s} {'McNemar p':>10s} {'Holm p':>8s} {'sig':>4s}   {'dExact':>7s} {'95% CI':>16s}   {'dDB':>7s} {'95% CI':>16s}")
    for m in PANEL:
        gs=sorted(set(D[(m,x)])&set(D[(m,y)]))
        if len(gs)<50: P(f"  {NAME[m]:10s} {len(gs):5d} (insufficient overlap)"); rows.append(None); ps.append(1.0); continue
        s1=np.array([D[(m,x)][g]["success"] for g in gs]); s2=np.array([D[(m,y)][g]["success"] for g in gs]); d=s1-s2
        rng=np.random.default_rng(SEED); bs=d[rng.integers(0,len(d),(NB,len(d)))].mean(1)
        b=int(((s1==1)&(s2==0)).sum()); c=int(((s1==0)&(s2==1)).sum()); p=mcnemar(b,c); ps.append(p)
        row=dict(m=m,n=len(gs),diff=float(d.mean()),lo=float(np.percentile(bs,2.5)),hi=float(np.percentile(bs,97.5)),b=b,c=c,p=p)
        for k in ("exact","db"):
            gg=[g for g in gs if D[(m,x)][g][k] is not None and D[(m,y)][g][k] is not None]
            dd=np.array([D[(m,x)][g][k]-D[(m,y)][g][k] for g in gg]); bb=dd[rng.integers(0,len(dd),(NB,len(dd)))].mean(1)
            row[k]=(float(dd.mean()),float(np.percentile(bb,2.5)),float(np.percentile(bb,97.5)))
        rows.append(row)
    adj=holm(ps)
    for r,a in zip(rows,adj):
        if r is None: continue
        r["holm"]=a; P(f"  {NAME[r['m']]:10s} {r['n']:5d} {r['diff']:+7.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] {r['b']:4d}/{r['c']:<4d} {r['p']:10.3g} {a:8.3g} {'sig' if a<.05 else 'ns':>4s}   {r['exact'][0]:+7.3f} [{r['exact'][1]:+.3f},{r['exact'][2]:+.3f}]   {r['db'][0]:+7.3f} [{r['db'][1]:+.3f},{r['db'][2]:+.3f}]")
    ok=[r for r in rows if r]
    if len(ok)==len(PANEL):
        mrow={}
        for k in ("success","exact","db"):
            per=[];draws=np.zeros((NB,len(PANEL)));rng=np.random.default_rng(SEED)
            for j,m in enumerate(PANEL):
                gs=[g for g in set(D[(m,x)])&set(D[(m,y)]) if D[(m,x)][g][k] is not None and D[(m,y)][g][k] is not None]
                d=np.array([D[(m,x)][g][k]-D[(m,y)][g][k] for g in gs],float); per.append(d.mean()); draws[:,j]=d[rng.integers(0,len(d),(NB,len(d)))].mean(1)
            mm=draws.mean(1); mrow[k]=(float(np.mean(per)),float(np.percentile(mm,2.5)),float(np.percentile(mm,97.5)))
        P(f"  {'MACRO (5)':10s} {'':5s} {mrow['success'][0]:+7.3f} [{mrow['success'][1]:+.3f},{mrow['success'][2]:+.3f}] {'':9s} {'':10s} {'':8s} {'':4s}   {mrow['exact'][0]:+7.3f} [{mrow['exact'][1]:+.3f},{mrow['exact'][2]:+.3f}]   {mrow['db'][0]:+7.3f} [{mrow['db'][1]:+.3f},{mrow['db'][2]:+.3f}]")
        OUT[f"contrast/{x}-{y}"]=dict(per_model=[r for r in rows if r],macro=mrow)
    P("")
contrast("SAC_P","BASE_P","2a. SAC-P minus Base LM, both under PARAPHRASED user language")
contrast("SAC_T","BASE_T","2b. SAC-P minus Base LM, both under TEMPLATE user language (reference)")
contrast("BASE_P","BASE_T","2c. Base LM: paraphrased minus template")
contrast("SAC_P","SAC_T","2d. SAC-P: paraphrased minus template")
txt="\n".join(L); print(txt)
(R/"results/section6/paraphrase/PARAPHRASE_REPORT.txt").write_text(txt+"\n"); json.dump(OUT,open(R/"results/section6/paraphrase/PARAPHRASE_REPORT.json","w"),indent=1,default=float)
