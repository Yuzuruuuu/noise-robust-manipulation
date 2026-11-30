"""Paired scene bootstrap for the fixed 20 x 9 G/A experiment."""
import math
import numpy as np


def wilson(successes, n):
    p,z=successes/n,1.959963984540054
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [center-half,center+half]


def paired_statistics(g,a,condition_ids):
    g,a=np.asarray(g,dtype=float),np.asarray(a,dtype=float)
    if g.shape!=(20,9) or a.shape!=g.shape or len(condition_ids)!=9 or condition_ids[0]!='clean':
        raise ValueError('Require paired 20 scenes x 9 conditions with clean first')
    if not (np.isin(g,[0,1]).all() and np.isin(a,[0,1]).all()):
        raise ValueError('Only audited binary outcomes may enter the denominator')
    indices=np.random.default_rng(42).integers(0,20,size=(10000,20))
    difference=g-a
    samples=difference[indices].mean(axis=1)*100
    rows=[]
    for j,condition in enumerate(condition_ids):
        rows.append(dict(condition=condition,G_successes=int(g[:,j].sum()),A_successes=int(a[:,j].sum()),
                         episodes_each=20,G_wilson_95=wilson(int(g[:,j].sum()),20),
                         A_wilson_95=wilson(int(a[:,j].sum()),20),G_minus_A_pp=float(difference[:,j].mean()*100),
                         paired_95_pp=np.quantile(samples[:,j],[.025,.975]).tolist()))
    def macro(columns):
        return dict(G=float(g[:,columns].mean()),A=float(a[:,columns].mean()),
                    G_minus_A_pp=float(difference[:,columns].mean()*100),
                    paired_95_pp=np.quantile(samples[:,columns].mean(axis=1),[.025,.975]).tolist())
    return dict(comparison=rows,noise_macro=macro(slice(1,None)),all_conditions_macro=macro(slice(None)),
                bootstrap_replicates=10000,bootstrap_seed=42,bootstrap_unit='paired scene, all conditions jointly',
                limitation='One training seed; scene bootstrap does not cover training randomness')
