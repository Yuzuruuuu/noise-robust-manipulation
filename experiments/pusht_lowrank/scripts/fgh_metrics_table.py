"""Merge audited F/G/H coverage results into section 02 of the aggregate report."""
import html
import re
import numpy as np
from .common import EXP, read_json, write_json, sha256

CONDITIONS=('original','color_native','texture_native')


def update():
    f=read_json(EXP/'evaluation/F_vae_latent128/results.json')
    g=read_json(EXP/'evaluation/G_results.json')
    h=read_json(EXP/'evaluation/H_comparison.json')
    assert f['complete'] and g['complete'] and h['passed']
    metrics={}
    for group,source,key in [('F_vae_latent128',f['comparisons']['B100']['background'],'F'),
                             ('A_full_matched50',g['background'],'A'),('G_full_dinov3_large',g['background'],'G')]:
        metrics[group]={c:dict(mean=source['conditions'][c][key]['coverage_percent'],ci95=source['conditions'][c][key]['coverage_ci']) for c in CONDITIONS}
    draws=np.random.default_rng(42).integers(0,100,(10000,100))
    for group in h['groups']:
        metrics[group]={}
        for c in CONDITIONS:
            records=[read_json(EXP/f'evaluation/{group}/episodes/{c}/{s}.json')['summary'] for s in range(200000,200100)]
            assert all(r['checkpoint_hash']==h['pins'][group]['checkpoint'] for r in records)
            values=np.array([r['max_coverage'] for r in records])*100
            assert np.isclose(values.mean()/100,h['summary'][group][c]['mean_max_coverage'],atol=1e-12,rtol=0)
            metrics[group][c]=dict(mean=float(values.mean()),ci95=np.quantile(values[draws].mean(1),[.025,.975]).tolist())
    continuation=read_json(EXP/'evaluation/H_full/epoch100/audit.json')
    assert continuation['passed'] and continuation['episodes']==300
    metrics['H_full_100']={}
    for c in CONDITIONS:
        records=[read_json(EXP/f'evaluation/H_full/epoch100/episodes/{c}/{seed}.json')['summary'] for seed in range(200000,200100)]
        assert all(r['checkpoint_hash']==continuation['checkpoint']['sha256'] for r in records)
        values=np.array([r['max_coverage'] for r in records])*100
        assert np.isclose(values.mean()/100,continuation['summary'][c]['mean_max_coverage'],atol=1e-12,rtol=0)
        metrics['H_full_100'][c]=dict(mean=float(values.mean()),ci95=np.quantile(values[draws].mean(1),[.025,.975]).tolist())
    write_json(EXP/'data/FGH_coverage_metrics.json',dict(metric='mean maximum coverage, percent',episodes_per_condition=100,
               h_marginal_bootstrap=dict(seed=42,repetitions=10000,unit='initial state'),groups=metrics,
               sources={p:sha256(EXP/p) for p in ['evaluation/F_vae_latent128/results.json','evaluation/G_results.json','evaluation/H_comparison.json','evaluation/H_full/epoch100/audit.json']}))
    def row(group,badge,name,budget,color):
        cells=''
        for c in CONDITIONS:
            v=metrics[group][c];lo,hi=v['ci95']
            cells+=f'<td data-group="{group}" data-condition="{c}"><div class="cell-value">{v["mean"]:.2f}%</div><div class="cell-ci">{lo:.2f} – {hi:.2f}%</div></td>'
        row_id={'A_full_matched50':'a50-metrics-row','G_full_dinov3_large':'g50-metrics-row'}.get(group,group.lower()+'-metrics-row')
        return f'<tr id="{row_id}"><th scope="row"><span class="method"><span class="badge" style="--series:{color}">{badge}</span><span>{html.escape(name)}<small>{group} · {budget}</small></span></span></th>{cells}</tr>'
    frow=row('F_vae_latent128','F','128维视觉 VAE','100轮 / 36,200更新','#9c5d77')
    grows=row('A_full_matched50','A50','全通道 · G同预算对照（ViT-S/16）','50轮 / 18,100更新','#6b7890')+row('G_full_dinov3_large','G','大视觉编码器（ViT-L/16）','50轮 / 18,100更新','#397fa1')
    names={'H_B50':'B50 · H原始基线','H_aug':'H_aug · 仅背景增强','H_pose':'H_pose · 仅位姿监督','H_full':'H_full · 增强＋位姿监督','H_B_steps27150':'B_steps · H同步数预算对照'}
    hrows=''
    for group,name in names.items():
        b=h['pins'][group]['budget'];hrows+=row(group,'H',name,f'{b["epochs"]}轮 / {b["steps"]:,}更新','#147d6c')
        if group=='H_full':
            hrows+=row('H_full_100','H100','H_full · 增强＋位姿监督（续训100轮）','50轮ckpt续训至100轮 / 54,300更新；续训LR=1e-5','#147d6c')
    path=EXP/'max_coverage_report.html';page=path.read_text();start=page.index('<section id="metrics"');end=page.index('</section>',start)+len('</section>');section=page[start:end]
    for marker in ('F','H'):
        section=re.sub(r'<!-- PUSHT_'+marker+r'_METRICS_ROWS_BEGIN -->.*?<!-- PUSHT_'+marker+r'_METRICS_ROWS_END -->','',section,flags=re.S)
    section=section.replace('<!-- PUSHT_E_METRICS_ROW_END -->','<!-- PUSHT_E_METRICS_ROW_END --><!-- PUSHT_F_METRICS_ROWS_BEGIN -->'+frow+'<!-- PUSHT_F_METRICS_ROWS_END -->')
    section=re.sub(r'<!-- PUSHT_G_METRICS_ROWS_BEGIN -->.*?<!-- PUSHT_G_METRICS_ROWS_END -->','<!-- PUSHT_G_METRICS_ROWS_BEGIN -->'+grows+'<!-- PUSHT_G_METRICS_ROWS_END -->',section,flags=re.S)
    section=section.replace('</tbody>','<!-- PUSHT_H_METRICS_ROWS_BEGIN -->'+hrows+'<!-- PUSHT_H_METRICS_ROWS_END --></tbody>',1)
    section=re.sub(r'<!-- FGH_BUDGET_NOTE_BEGIN -->.*?<!-- FGH_BUDGET_NOTE_END -->','',section,flags=re.S)
    note='''<!-- FGH_BUDGET_NOTE_BEGIN --><br>F：100轮 / 36,200更新，视觉VAE；G：50轮 / 18,100更新。H列出原五组及本次100轮续训：B50/H_pose为50轮18,100更新，H_aug/H_full为50轮27,150更新，B_steps为75轮27,150更新；H_full_100从50轮最终ckpt续训至100轮54,300更新，新增50轮学习率1e-5，使用相同300回合复测。F与E100学习率轨迹一致，历史B100不同；不同预算并列展示不等于同预算比较。所有区间仅覆盖场景抽样，不覆盖训练随机性。“数值最高”仅指本表显示值。<br>来源：<a href="F_REPORT.html">F报告</a> · <a href="G_REPORT.html">G报告</a> · <a href="#pusht-h">H五组详情</a> · <a href="#h-full-100">H_full 100轮复测</a> · <a href="data/FGH_coverage_metrics.json">F/G/H覆盖率与区间数据</a>。<!-- FGH_BUDGET_NOTE_END -->'''
    section=section.replace('</caption>',note+'</caption>',1)
    # Recompute the table's numeric best markers after adding the new rows.
    section=re.sub(r'\s*<span class="best-tag">.*?</span>','',section)
    pattern=r'(<td data-group="([^"]+)" data-condition="([^"]+)"><div class="cell-value">)([\d.]+)%\s*(</div>)'
    matches=list(re.finditer(pattern,section));best={c:max(float(m[4]) for m in matches if m[3]==c) for c in CONDITIONS}
    section=re.sub(pattern,lambda m:m[1]+m[4]+'%'+(' <span class="best-tag">数值最高</span>' if float(m[4])==best[m[3]] else '')+m[5],section)
    assert len(matches)==15*3
    page=page[:start]+section+page[end:]
    page=page.replace('完整指标（含 E、G）','完整指标（含 F、G、H）')
    path.write_text(page)
    print('Updated section02: 15 methods × 3 background conditions, with 95% coverage intervals')


if __name__=='__main__':update()
