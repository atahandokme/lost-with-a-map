#!/usr/bin/env python
"""Section 6 statistics on the 5-checkpoint closed-loop panel.

Panel: Qwen-7B, Llama-8B, Mistral-7B, OLMo-7B, OLMo-32B (4 families, 3 small + 2 large).

Everything is computed exactly as controller_paired_stats.py / s6_cost_audit.py do.
"""
import json, glob, collections, csv
from math import lgamma, log, exp
from pathlib import Path
import numpy as np
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1])); import scorer as SC      # corrected query scorer (dontcare = no constraint)

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
PANEL = ["qwen7b", "llama8b", "mistral7b", "olmo7b", "olmo32b"]
NAME = {"qwen7b":"Qwen2.5-7B","llama8b":"Llama-3.1-8B","mistral7b":"Mistral-7B",
        "olmo7b":"OLMo-2-7B","olmo32b":"OLMo-2-32B"}
NB, SEED = 2000, 954100
RUNS = "results/section6/runs/{m}/"     # closed_loop.py --split test1000 (paper-scale, full shards)
PAT = {"BASE": RUNS + "BASE/test1000_shard*.json",
       "PDST": RUNS + "PROMPTED_DST_slots/test1000_shard*.json",
       "FS5" : RUNS + "PROMPTED_DST_fewshot5/test1000_shard*.json",
       "FS10": RUNS + "PROMPTED_DST_fewshot/test1000_shard*.json",
       "T5M" : RUNS + "SUPERVISED_DST_T5/test1000_shard*.json",
       "SACC": RUNS + "LSX__R-CUE__D-30__V-HIST__P-EV/test1000_shard*.json",
       "SAC" : RUNS + "LSX__R-CUE__A-70__D-50__V-HIST__P-EV/test1000_shard*.json",
       "SACB": RUNS + "LSX__R-CUE__A-50__D-50__V-HIST__P-EV/test1000_shard*.json",
       "ORCL": RUNS + "ORACLE_QUERY/test1000_shard*.json"}
LAB = {"BASE":"Base LM","PDST":"Prompted DST","FS5":"Prompted DST k=5","FS10":"Prompted DST k=10","T5M":"T5-DST",
       "SACC":"SAC-C","SAC":"SAC-P","SACB":"SAC-B","ORCL":"Oracle Query"}

def mcnemar(b,c):
    n=b+c
    if n==0: return 1.0
    lc=lambda n,k: lgamma(n+1)-lgamma(k+1)-lgamma(n-k+1)
    return min(1.0, 2*sum(exp(lc(n,k)+n*log(.5)) for k in range(0,min(b,c)+1)))

def holm(ps):
    idx=sorted(range(len(ps)),key=lambda i:ps[i]); out=[0.0]*len(ps); run=0.0
    for r,i in enumerate(idx):
        run=max(run,(len(ps)-r)*ps[i]); out[i]=min(1.0,run)
    return out

def load(m,a):
    G={}
    for f in glob.glob(str(R/PAT[a].format(m=m))):
        d=json.load(open(f))
        for g in SC.rescore_goals(d["goals"]):
            ts=[t for t in g["turns"] if t.get("eval")]
            ex=[t["eval"]["executed"] for t in ts]; nat=[t["eval"]["native"] for t in ts]
            G[g["seed"]]=dict(success=int(g["success"]),
                exact=float(np.mean([e["exact"] for e in ex])) if ex else None,
                db=float(np.mean([e["db_equiv"] for e in ex])) if ex else None,
                pn=sum(e["exact"] for e,v in zip(ex,nat) if v["exact"]==1),
                pd=sum(1 for v in nat if v["exact"]==1),
                rn=sum(e["exact"] for e,v in zip(ex,nat) if v["exact"]==0),
                rd=sum(1 for v in nat if v["exact"]==0),
                de=sum(1 for e,v in zip(ex,nat) if v["exact"]==1 and e["exact"]==0),
                rs=sum(1 for e,v in zip(ex,nat) if v["exact"]==0 and e["exact"]==1))
    return G

D={}; miss=[]
for m in PANEL:
    for a in PAT:
        D[(m,a)]=load(m,a)
        if len(D[(m,a)])!=1000: miss.append((m,a,len(D[(m,a)])))
if miss: print("  INCOMPLETE:", miss)

print("="*88); print("TABLE 1 (5-checkpoint panel): success / exact-query"); print("="*88)
hdr=" & ".join(NAME[m].split('-')[0][:5] for m in PANEL)
for a in ["BASE","PDST","FS5","FS10","T5M","SACC","SAC","SACB","ORCL"]:
    cells=[]
    for m in PANEL:
        g=D[(m,a)]
        if not g: cells.append("--"); continue
        s=np.mean([v["success"] for v in g.values()])
        e=np.mean([v["exact"] for v in g.values() if v["exact"] is not None])
        cells.append(f"{s:.3f}/{e:.3f}")
    S=[np.mean([v["success"] for v in D[(m,a)].values()]) for m in PANEL if D[(m,a)]]
    E=[np.mean([v["exact"] for v in D[(m,a)].values() if v["exact"] is not None]) for m in PANEL if D[(m,a)]]
    mac=f"{np.mean(S):.3f}/{np.mean(E):.3f}" if S else "--"
    print(f"  {LAB[a]:20s} " + " ".join(f"{c:>11s}" for c in cells) + f" | {mac}")

print("\n"+"="*88); print("MACRO LEVELS + SAC-P CONTRASTS (5-panel)"); print("="*88)
lev={}
for a in PAT:
    for k in ("success","exact","db"):
        v=[np.mean([D[(m,a)][g][k] for g in D[(m,a)] if D[(m,a)][g][k] is not None]) for m in PANEL if D[(m,a)]]
        lev[(a,k)]=float(np.mean(v)) if v else float("nan")
print(f"  {'arm':20s} {'success':>8s} {'exact':>8s} {'db':>8s}")
for a in ["BASE","PDST","FS5","FS10","T5M","SACC","SAC","SACB","ORCL"]:
    print(f"  {LAB[a]:20s} {lev[(a,'success')]:8.3f} {lev[(a,'exact')]:8.3f} {lev[(a,'db')]:8.3f}")
print()
for comp in ["BASE","PDST","FS5","FS10","T5M"]:
    if not D[(PANEL[0],comp)]: continue
    for k in ("success","exact","db"):
        per=[];draws=np.zeros((NB,len(PANEL)));rng=np.random.default_rng(SEED)
        for j,m in enumerate(PANEL):
            gs=[g for g in set(D[(m,"SAC")])&set(D[(m,comp)])
                if D[(m,"SAC")][g][k] is not None and D[(m,comp)][g][k] is not None]
            d=np.array([D[(m,"SAC")][g][k]-D[(m,comp)][g][k] for g in gs],float)
            per.append(d.mean()); draws[:,j]=d[rng.integers(0,len(d),(NB,len(d)))].mean(1)
        mm=draws.mean(1)
        print(f"  SAC-P - {LAB[comp]:20s} {k:8s} {np.mean(per):+.3f}  [{np.percentile(mm,2.5):+.3f},{np.percentile(mm,97.5):+.3f}]")
    print()

print("="*88); print("PER-CHECKPOINT SUCCESS, Holm within family (5-panel)"); print("="*88)
for comp in ["BASE","PDST","FS5","FS10","T5M"]:
    if not D[(PANEL[0],comp)]: continue
    rows=[];ps=[];rngs={}
    for m in PANEL:
        gs=sorted(set(D[(m,"SAC")])&set(D[(m,comp)]))
        s1=np.array([D[(m,"SAC")][g]["success"] for g in gs]); s2=np.array([D[(m,comp)][g]["success"] for g in gs])
        d=s1-s2; rng=np.random.default_rng(SEED); bs=d[rng.integers(0,len(d),(NB,len(d)))].mean(1); rngs[m]=rng
        b=int(((s1==1)&(s2==0)).sum()); c=int(((s1==0)&(s2==1)).sum()); p=mcnemar(b,c); ps.append(p)
        rows.append((m,d.mean(),np.percentile(bs,2.5),np.percentile(bs,97.5),b,c,p))
    adj=holm(ps)
    print(f"  -- SAC-P vs {LAB[comp]}")
    for (m,dm,lo,hi,b,c,p),a in zip(rows,adj):
        # exact-query difference, paired by initial goal (each goal: mean over its own search turns)
        ge=[g for g in sorted(set(D[(m,"SAC")])&set(D[(m,comp)])) if D[(m,"SAC")][g]["exact"] is not None and D[(m,comp)][g]["exact"] is not None]
        de=np.array([D[(m,"SAC")][g]["exact"]-D[(m,comp)][g]["exact"] for g in ge]); be=de[rngs[m].integers(0,len(de),(NB,len(de)))].mean(1)   # same generator, after the success draws
        print(f"     {NAME[m]:14s} {dm:+.3f} [{lo:+.3f},{hi:+.3f}] resc/regr {b:3d}/{c:<3d} p={p:.4g} holm={a:.4g} {'sig' if a<.05 else 'ns'}"
              f"   exact {de.mean():+.3f} [{np.percentile(be,2.5):+.3f},{np.percentile(be,97.5):+.3f}]")

print("\n"+"="*88); print("WITHIN-TURN (5-panel macro)"); print("="*88)
print(f"  {'arm':20s} {'preserv':>8s} {'repair':>7s} {'resc/goal':>10s} {'destr/goal':>11s}")
for a in ["BASE","PDST","FS5","FS10","T5M","SACC","SAC","SACB"]:
    if not D[(PANEL[0],a)]: continue
    P=[sum(x['pn'] for x in D[(m,a)].values())/max(sum(x['pd'] for x in D[(m,a)].values()),1) for m in PANEL]
    Rp=[sum(x['rn'] for x in D[(m,a)].values())/max(sum(x['rd'] for x in D[(m,a)].values()),1) for m in PANEL]
    Dg=[sum(x['de'] for x in D[(m,a)].values())/len(D[(m,a)]) for m in PANEL]
    Rg=[sum(x['rs'] for x in D[(m,a)].values())/len(D[(m,a)]) for m in PANEL]
    print(f"  {LAB[a]:20s} {np.mean(P):8.3f} {np.mean(Rp):7.3f} {np.mean(Rg):10.3f} {np.mean(Dg):11.3f}")
