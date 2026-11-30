"""Paired scene bootstrap; the same sampled initial states are used across all conditions."""
import numpy as np
from .common import CONDITIONS


def wilson(successes,n):
    if n<=0:raise ValueError(n)
    p=successes/n;z=1.959963984540054;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(max(0,center-half)),float(min(1,center+half))]


def summarize(records):
    out={}
    for condition in CONDITIONS:
        rows=[records[(seed,condition)] for seed in range(200000,200100)]
        count=sum(r['success_reach'] for r in rows)
        out[condition]=dict(mean_max_coverage=float(np.mean([r['max_coverage'] for r in rows])),
                            mean_final_coverage=float(np.mean([r['final_coverage'] for r in rows])),
                            success_rate=count/100,wilson95=wilson(count,100),
                            timeouts=sum(r['termination_reason']=='time_limit' for r in rows),
                            exceptions=sum(not r['valid_run'] for r in rows))
    out['robust_macro_coverage']=(out['color_native']['mean_max_coverage']+out['texture_native']['mean_max_coverage'])/2
    return out


def paired(full,reference):
    draws=np.random.default_rng(42).integers(0,100,(10000,100))
    out={}
    for metric in ('max_coverage','success_reach'):
        diffs=np.array([[float(full[(s,c)][metric])-float(reference[(s,c)][metric]) for c in CONDITIONS]
                        for s in range(200000,200100)])
        boot=diffs[draws].mean(axis=1)
        columns={c:i for i,c in enumerate(CONDITIONS)}
        result={c:dict(difference=float(diffs[:,i].mean()),ci95=np.quantile(boot[:,i],[.025,.975]).tolist())
                for c,i in columns.items()}
        result['robust_macro']=dict(difference=float(diffs[:,1:].mean()),
                                   ci95=np.quantile(boot[:,1:].mean(1),[.025,.975]).tolist())
        out[metric]=result
    return out
