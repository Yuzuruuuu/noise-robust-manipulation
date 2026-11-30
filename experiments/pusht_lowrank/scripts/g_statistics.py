"""Scene-paired statistics for the complete, fixed A/G evaluation suite."""
import numpy as np
from .e_report import statistics


def compare(conditions, seeds, a_rows, g_rows):
    seeds = list(seeds)
    expected = {(s,c) for s in seeds for c in conditions}
    for rows in [a_rows,g_rows]:
        selected = [r for r in rows if (r['initial_seed'],r['condition']) in expected]
        keys = [(r['initial_seed'],r['condition']) for r in selected]
        if len(keys) != len(expected) or set(keys) != expected:
            raise ValueError('Missing or duplicated paired episodes')
        if not all(np.isfinite(r['max_coverage']) and 0 <= r['max_coverage'] <= 1 for r in selected):
            raise ValueError('Invalid coverage')
    result = statistics(conditions,seeds,g_rows,a_rows)
    for row in result['conditions'].values():
        row['A'] = row.pop('B'); row['G'] = row.pop('E')
    result['aggregates'] = {k:{n.replace('B_','A_').replace('E_','G_'):v for n,v in r.items()}
                            for k,r in result['aggregates'].items()}
    indexes=[{(r['initial_seed'],r['condition']):r for r in rows} for rows in [a_rows,g_rows]]
    draws=np.random.default_rng(42).integers(0,len(seeds),(10000,len(seeds)))
    # Positive means G loses less performance under shift than A does.
    result['relative_to_clean']={}
    assert conditions[0]=='original' and len(conditions)>1
    for metric in ['success_reach','max_coverage']:
        x=np.asarray([[[float(idx[s,c][metric]) for c in conditions] for s in seeds] for idx in indexes])
        changes=x[:,:,1:].mean(-1)-x[:,:,0]
        delta=(changes[1]-changes[0])*100
        result['relative_to_clean'][metric]=dict(A_shift_minus_clean_pp=float(changes[0].mean()*100),
            G_shift_minus_clean_pp=float(changes[1].mean()*100),G_minus_A_change_pp=float(delta.mean()),
            paired_ci=np.quantile(delta[draws].mean(1),[.025,.975]).tolist())
    return result
