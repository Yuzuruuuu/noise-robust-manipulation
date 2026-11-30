"""Add an idempotent E section to the user's existing maximum-coverage report."""
import csv
import html
import json
import time
from pathlib import Path
import numpy as np
from .common import EXP, CONDITIONS, read_json, write_json, sha256
from .e_model import OUT, GROUP
from .e_evaluate import EV, NOISE
from .report import wilson

START, END = '<!-- PUSHT_E_BEGIN -->', '<!-- PUSHT_E_END -->'
TARGET = EXP/'max_coverage_report.html'
LABELS = dict(original='原始背景 / clean',color_native='彩色背景',texture_native='纹理背景',
    gaussian_L1='Gaussian L1',gaussian_L2='Gaussian L2',shot_L1='Shot L1',shot_L2='Shot L2',
    blur_L1='Blur L1',blur_L2='Blur L2',dirt_L1='Dirt L1',dirt_L2='Dirt L2')


def statistics(conditions, seeds, e_rows, b_rows):
    indexes = [{(r['initial_seed'],r['condition']):r for r in rows} for rows in [b_rows,e_rows]]
    success = np.asarray([[[float(idx[s,c]['success_reach']) for c in conditions] for s in seeds] for idx in indexes])
    coverage = np.asarray([[[idx[s,c]['max_coverage'] for c in conditions] for s in seeds] for idx in indexes])
    draws = np.random.default_rng(42).integers(0,len(seeds),(10000,len(seeds)))
    bs,bc = success[:,draws,:].mean(2)*100,coverage[:,draws,:].mean(2)*100
    def ci(x):
        return np.quantile(x,[.025,.975]).tolist()
    result = dict(n=len(seeds), conditions={}, aggregates={})
    for j,c in enumerate(conditions):
        result['conditions'][c] = dict(
            B=dict(successes=int(success[0,:,j].sum()),success_percent=float(success[0,:,j].mean()*100),
                   success_ci=wilson(int(success[0,:,j].sum()),len(seeds)),coverage_percent=float(coverage[0,:,j].mean()*100),coverage_ci=ci(bc[0,:,j])),
            E=dict(successes=int(success[1,:,j].sum()),success_percent=float(success[1,:,j].mean()*100),
                   success_ci=wilson(int(success[1,:,j].sum()),len(seeds)),coverage_percent=float(coverage[1,:,j].mean()*100),coverage_ci=ci(bc[1,:,j])),
            difference=dict(success_pp=float((success[1,:,j]-success[0,:,j]).mean()*100),success_ci=ci(bs[1,:,j]-bs[0,:,j]),
                            coverage_pp=float((coverage[1,:,j]-coverage[0,:,j]).mean()*100),coverage_ci=ci(bc[1,:,j]-bc[0,:,j])))
    for label,indices in [('all',list(range(len(conditions)))),('shift',list(range(1,len(conditions))))]:
        result['aggregates'][label] = dict(B_success_percent=float(success[0][:,indices].mean()*100),
            E_success_percent=float(success[1][:,indices].mean()*100),
            success_difference_pp=float((success[1][:,indices]-success[0][:,indices]).mean()*100),
            success_difference_ci=ci((bs[1]-bs[0])[:,indices].mean(1)),
            B_coverage_percent=float(coverage[0][:,indices].mean()*100),E_coverage_percent=float(coverage[1][:,indices].mean()*100),
            coverage_difference_pp=float((coverage[1][:,indices]-coverage[0][:,indices]).mean()*100),
            coverage_difference_ci=ci((bc[1]-bc[0])[:,indices].mean(1)))
    return result


def interval(value, bounds, signed=False):
    number = f'{value:+.2f}' if signed else f'{value:.2f}'
    return f'{number} <small>[{bounds[0]:.2f}, {bounds[1]:.2f}]</small>'


def table(data):
    rows = []
    for condition,r in data['conditions'].items():
        n = data['n']
        rows.append(f'<tr><th>{LABELS[condition]}</th>' + ''.join(
            f'<td>{interval(r[m]["coverage_percent"],r[m]["coverage_ci"])}<br><small>成功 {r[m]["successes"]}/{n} · {interval(r[m]["success_percent"],r[m]["success_ci"])}</small></td>' for m in ['B','E']) +
            f'<td>{interval(r["difference"]["coverage_pp"],r["difference"]["coverage_ci"],True)}<br><small>成功率差 {interval(r["difference"]["success_pp"],r["difference"]["success_ci"],True)} pp</small></td></tr>')
    return '<div class="table-wrap"><table><thead><tr><th>条件</th><th>B · 100轮</th><th>E · 50轮</th><th>E−B 配对差值</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'


def build_results():
    audit = read_json(EV/'audit.json')
    assert audit['complete']
    e_rows = read_json(EV/'episodes.json')
    b_noise = read_json(EV/'B_reference_noise/episodes.json')
    b_background = [read_json(EXP/f'evaluation/B_lowrank/episodes/{c}/{s}.json')['summary']
                    for s in range(200000,200100) for c in CONDITIONS]
    for path,digest in audit['evidence'].items():
        assert sha256(EXP/path) == digest
    results = dict(complete=True,timestamp=time.time(),checkpoint=read_json(OUT/'selection.json'),
        background=statistics(CONDITIONS,range(200000,200100),e_rows,b_background),
        noise=statistics(['original',*NOISE],range(200000,200020),e_rows,b_noise+b_background),
        audit_sha256=sha256(EV/'audit.json'),
        caveat='E50 vs historical B100: unequal budgets, single training seed; exploratory paired checkpoint comparison')
    write_json(EV/'results.json',results)
    with (EV/'summary.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['suite','condition','model','n','successes','success_percent','success_ci_low','success_ci_high','coverage_percent','coverage_ci_low','coverage_ci_high'])
        for suite in ['background','noise']:
            for c,items in results[suite]['conditions'].items():
                for m in ['B','E']:
                    r=items[m]
                    writer.writerow([suite,c,m,results[suite]['n'],r['successes'],r['success_percent'],*r['success_ci'],r['coverage_percent'],*r['coverage_ci']])
    return results


def render():
    root = 'evaluation/E_lowrank_patch_weight'
    css = '''<style>#pusht-e{background:#fff;border:2px solid #9ab8ae;border-radius:16px;padding:24px;margin:28px 0}#pusht-e h2{font-size:25px;margin:0 0 14px}#pusht-e h3{margin:26px 0 12px}#pusht-e p{max-width:1050px}#pusht-e small{font-size:12px;color:#627576}#pusht-e td{font-variant-numeric:tabular-nums}#pusht-e .e-note{background:#fff4dc;border-left:4px solid #d4a443;padding:14px 18px}#pusht-e img{max-width:100%;height:auto;border-radius:8px}#pusht-e summary{cursor:pointer;padding:12px;background:#eff5f2;margin-top:8px}#pusht-e .e-links{display:flex;gap:18px;flex-wrap:wrap}@media(max-width:600px){#pusht-e{padding:14px}#pusht-e h2{font-size:22px}}</style>'''
    parts = [START,css,'<section id="pusht-e" aria-labelledby="pusht-e-heading"><h2 id="pusht-e-heading">E · 动态 patch 权重 / PushT</h2>',
      '<p>在 RMS → rank128 → 512 的内容路径后加入共享 128→64→1 门控，权重为 2×sigmoid；新增 8,321 参数。保留全部196个patch和原位置编码，全部网络端到端训练。</p>',
      '<p>seed42 · batch64 · 50轮 / 18,100次更新 · FP32 · L1 + 10 KL · 无验证及best选模 · 最终epoch50。单相机、chunk4、最多300步，覆盖率达到95%即结束。</p>',
      '<p class="e-note"><strong>比较范围：</strong>E按引用计划训练50轮，历史A–D为100轮。这里的配对差值比较固定checkpoint，不能单独归因于门控，也不是同预算消融。区间只覆盖评测场景抽样，不覆盖训练seed波动。</p>']
    if (EV/'audit.json').exists() and read_json(EV/'audit.json').get('complete'):
        results = build_results()
        diag = read_json(EV/'diagnostics/summary.json')
        parts += ['<p><strong>已完成并审计：</strong>E新执行460个唯一回合（300背景 + 160噪声）；B补充160个噪声回合。九条件180回合统计复用本轮E的20个clean回合。</p>',
                  '<h3>三背景 · 每条件100个固定初态</h3><p>首行数值为平均最大覆盖率 % [bootstrap 95% CI]，下行为成功率 % [Wilson 95% CI]；差值单位为百分点。</p>',table(results['background'])]
        bg = results['background']['aggregates']['shift']
        ns = results['noise']['aggregates']['shift']
        clean = results['background']['conditions']['original']
        noise_clean = results['noise']['conditions']['original']
        all_noise = results['noise']['aggregates']['all']
        parts += [f'<p><strong>Clean 性能：</strong>100个原始背景场景中，成功率从B的 {clean["B"]["success_percent"]:.0f}% 降至E的 {clean["E"]["success_percent"]:.0f}%，平均最大覆盖率从 {clean["B"]["coverage_percent"]:.2f}% 降至 {clean["E"]["coverage_percent"]:.2f}%。本次E没有表现出clean改善。</p>',
                  f'<p>两种变化背景的平均最大覆盖率：B {bg["B_coverage_percent"]:.2f}% → E {bg["E_coverage_percent"]:.2f}%；配对差值 {interval(bg["coverage_difference_pp"],bg["coverage_difference_ci"],True)} pp。</p>',
                  '<h3>九条件噪声检查 · 每条件20个固定初态</h3>',table(results['noise']),
                  f'<p>八噪声条件等权成功率：B {ns["B_success_percent"]:.2f}% → E {ns["E_success_percent"]:.2f}%；E−B {interval(ns["success_difference_pp"],ns["success_difference_ci"],True)} pp。',
                  ('区间下界大于0，支持这份E checkpoint在所测噪声场景上高于B；预算差异仍限制方法归因。' if ns['success_difference_ci'][0]>0 else
                   '区间上界小于0，这份E checkpoint在本次噪声场景上的成功率低于B；训练预算不同，不能据此认定门控本身有害。' if ns['success_difference_ci'][1]<0 else
                   '区间跨0，未支持这份E checkpoint在所测噪声场景上高于B。')+'</p>',
                  f'<p>同20场景的clean成功数：B {noise_clean["B"]["successes"]}/20，E {noise_clean["E"]["successes"]}/20。含clean的九条件等权成功率：B {all_noise["B_success_percent"]:.2f}%，E {all_noise["E_success_percent"]:.2f}%。</p>',
                  '<p>同一场景的全部条件与B/E共同重采样10,000次，seed42。场景均来自已有开发协议；逐条件分析为探索性分析，未作多重比较校正。</p>',
                  f'<h3>训练与门控诊断</h3><img src="{root}/diagnostics/training.png" alt="E训练损失、门控均值和空间标准差随epoch变化">',
                  '<div class="table-wrap"><table><thead><tr><th>条件</th><th>查询数</th><th>权重均值</th><th>逐帧空间标准差均值</th><th>w&lt;0.1 / w&gt;1.9</th></tr></thead><tbody>']
        for c,r in diag['weight_statistics'].items():
            parts.append(f'<tr><th>{LABELS[c]}</th><td>{r["queries"]}</td><td>{r["mean"]:.4f}</td><td>{r["spatial_std"]:.4f}</td><td>{100*r["below_0_1"]:.2f}% / {100*r["above_1_9"]:.2f}%</td></tr>')
        parts += ['</tbody></table></div><p>空间标准差先对每次查询的196个patch计算，再聚合；不会把跨图像均值变化当成空间选择。</p>',
                  '<h3>180个首次观察的离线干预</h3><div class="table-wrap"><table><thead><tr><th>门控干预</th><th>动作 MAE（像素）</th><th>动作 RMS（像素）</th></tr></thead><tbody>']
        for mode,label in [('ones','全部权重设为1'),('mean','每帧均值替换'),('shuffle','帧内固定seed42打乱')]:
            r=diag['intervention_averages'][mode]
            parts.append(f'<tr><th>{label}</th><td>{r["mae_pixels"]:.4f}</td><td>{r["rms_pixels"]:.4f}</td></tr>')
        parts += ['</tbody></table></div><p>干预只改变门控，保持图像、状态和latent=0一致；数值是与正常E动作的差异，并非闭环成功率。权重不是分割、attention概率或因果重要性。</p>',
                  '<p>本次权重没有达到 &lt;0.1 或 &gt;1.9 的饱和阈值，具有可测的帧内空间差异。用每帧均值替代或打乱空间分配会改变动作，但这不足以证明门控提高了闭环表现或学会了避开噪声。</p>']
        parts += [f'<p class="e-links"><a href="{root}/results.json">完整统计 JSON</a><a href="{root}/summary.csv">逐条件 CSV</a><a href="{root}/audit.json">完成审计</a><a href="{root}/episodes.json">E逐回合来源</a><a href="{root}/B_reference_noise/episodes.json">B噪声来源</a><a href="{root}/diagnostics/summary.json">全部门控诊断</a></p>']
    else:
        status = read_json(OUT/'status.json') if (OUT/'status.json').exists() else {}
        parts += [f'<p><strong>实验进行中，正式结果尚未生成。</strong>最近训练日志：{status.get("step",0):,} / 18,100 更新。此处为生成时快照，实时状态见统一看板。</p>',
                  '<p>正式评测将包含100初态×3背景，以及20初态×9噪声条件（clean与背景评测重合20回合）。训练完成且全部结果审计通过后填入统计。</p>']
    parts += ['<p class="e-links"><a href="E_EXECUTION.md">PushT适配与执行说明</a><a href="configs/E_lowrank_patch_weight.json">E配置</a><a href="runs/E_lowrank_patch_weight/seed_42/preflight.json">真实batch64预检</a><a href="runs/E_lowrank_patch_weight/seed_42/source_manifest.json">源码与数据锁</a><a href="runs/E_lowrank_patch_weight/seed_42/normalization_audit.json">归一化核验</a><a href="runs/E_lowrank_patch_weight/seed_42/history.json">50轮训练记录</a><a href="runs/E_lowrank_patch_weight/seed_42/checkpoints/epoch_050.pt">最终checkpoint</a><a href="http://127.0.0.1:8766/">统一实时看板</a></p>',
              '<p><small>下方原有A–D与IB-Adapter结果保持其原始协议与含义。</small></p></section>',END]
    original = TARGET.read_text()
    backup = EXP/'logs/max_coverage_report_before_E.html'
    if not backup.exists():
        backup.write_text(original)
    block='\n'.join(parts)
    if START in original:
        before,rest=original.split(START,1)
        _,after=rest.split(END,1)
        updated=before+block+after
    else:
        assert '</header>' in original
        updated=original.replace('</header>','</header>\n'+block,1)
    # Scope the pre-existing headline metadata to the historical experiments.
    old_status='正式评测已完成'
    new_status='历史组已完成 · E结果已审计' if (EV/'audit.json').exists() else '历史组已完成 · E实验进行中'
    for prior in [old_status,'历史组已完成 · E结果已审计','历史组已完成 · E实验进行中']:
        updated=updated.replace(f'class="status">{prior}<',f'class="status">{new_status}<',1)
    updated=updated.replace('<title>平均最大覆盖率 · A–D 与 IB-Adapter 实验报告</title>',
                            '<title>平均最大覆盖率 · A–D、IB-Adapter 与 E 动态权重</title>')
    updated=updated.replace('低秩视觉策略 · A–D 与 IB-Adapter 对比','低秩视觉策略 · 历史A–D / IB-Adapter 与新增E')
    if (EV/'audit.json').exists() and read_json(EV/'audit.json').get('complete'):
        from .e_report_summary import refresh
        updated = refresh(updated)
    # E is also in the shared metric table; existing historical values stay exact.
    from .e_report_summary import historical_tail
    assert historical_tail(updated) == backup.read_text().split('</header>',1)[1]
    temp=TARGET.with_suffix('.tmp.html');temp.write_text(updated);temp.replace(TARGET)
    print({'report':str(TARGET),'E_complete':(EV/'audit.json').exists()},flush=True)


if __name__ == '__main__':
    render()
