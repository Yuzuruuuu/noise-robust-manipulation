"""Publish paired G/A50 findings only after complete independent audits."""
import html
import time
from .common import EXP, CONDITIONS, read_json, write_json, sha256
from .g_model import GROUPS, output
from .g_evaluate import NOISE
from .g_statistics import compare
from .e_report import LABELS


def render():
    audit=read_json(EXP/'evaluation/G_comparison_audit.json')
    assert audit['complete']
    groups={}
    for group in GROUPS:
        root=EXP/'evaluation'/group
        assert sha256(root/'audit.json')==audit['groups'][group]
        evidence=read_json(root/'audit.json')
        for path,digest in evidence['evidence'].items(): assert sha256(EXP/path)==digest,path
        groups[group]=read_json(root/'episodes.json')
    a,g=(groups[x] for x in GROUPS)
    data=dict(complete=True,timestamp=time.time(),
        background=compare(CONDITIONS,range(200000,200100),a,g),
        noise=compare(['original',*NOISE],range(200000,200020),a,g),
        audit_sha256=sha256(EXP/'evaluation/G_comparison_audit.json'),resources={})
    latency=read_json(EXP/'evaluation/G_latency.json')
    for group in GROUPS:
        out=output(group)
        selection=read_json(out/'selection.json')
        assert latency['groups'][group]['checkpoint_sha256']==selection['sha256']
        preflight=read_json(out/'preflight.json')
        runtime=read_json(out/'runtime.json')
        end=read_json(out/'train.log.exit.json')
        rows=[__import__('json').loads(line) for line in (out/'updates.jsonl').read_text().splitlines()]
        data['resources'][group]=dict(parameters=preflight['parameters'],trainable=preflight['trainable'],
            train_wall_seconds=end['finished']-runtime['start_time'],
            peak_cuda_bytes=max(r.get('peak_cuda_bytes',0) for r in rows),latency=latency['groups'][group])
    primary=data['noise']['aggregates']['shift']
    coverage=primary['coverage_difference_pp']; ci=primary['coverage_difference_ci']
    if ci[0]>0: finding='本轮G在八种噪声下的平均最大覆盖率高于A50，配对区间不跨0。'
    elif ci[1]<0: finding='本轮G在八种噪声下的平均最大覆盖率低于A50，配对区间不跨0。'
    else: finding='本轮八种噪声下平均最大覆盖率的G−A50配对区间跨0，尚无明确提升证据。'
    success_ci=primary['success_difference_ci']
    if success_ci[0]>0: finding+=' 八噪声成功率差值的配对区间也高于0。'
    elif success_ci[1]<0: finding+=' 八噪声成功率差值的配对区间低于0。'
    else: finding+=' 八噪声成功率差值的配对区间包含0，成功率提升证据尚不明确。'
    relative=data['noise']['relative_to_clean']['max_coverage']
    if relative['paired_ci'][0]>0:
        finding+=' 相对clean的覆盖率变化也支持G对这些扰动更不敏感。'
    elif relative['paired_ci'][1]<0:
        finding+=' 相对clean的覆盖率变化显示G下降更多，不能把绝对表现直接解释为抗扰动能力提升。'
    else:
        finding+=' 相对clean的覆盖率变化差值区间包含0，抗扰动能力差异尚不明确。'
    caveat=('这是单训练seed42的探索性比较；bootstrap只覆盖场景抽样，不覆盖训练随机性。'
            '两个模型使用同预训练数据系列，但规模和预训练权重不同，结论不能归因于参数量这一个因素。'
            '历史A100训练预算不同，仅作背景参考，不纳入主配对统计。')
    lines=['# PushT G：更大视觉编码器的鲁棒性实验','',finding,'',
        'A50：ViT-S/16；G：ViT-L/16。各50轮、18,100次更新、batch64、FP32、全骨干微调，无验证集，仅评final。',
        '每模型460个唯一回合，共920：三背景各100场景、八噪声各20场景；噪声表复用20个clean回合。','',caveat,'',
        '最大覆盖率与成功率单位为%；G−A差值单位为百分点。成功率区间为Wilson95%，差值为场景配对bootstrap95%（10,000次、seed42）。','']
    blocks=[]
    def fmt(value,interval): return f'{value:.2f} [{interval[0]:.2f}, {interval[1]:.2f}]'
    for suite,title in [('background','原生背景变化'),('noise','图像噪声')]:
        stats=data[suite]
        headers=['条件','A最大覆盖率','G最大覆盖率','覆盖率G−A [95%CI]','A成功数','G成功数','成功率G−A [95%CI]']
        lines += ['## '+title,'','| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']
        table=[]
        for condition,r in stats['conditions'].items():
            cells=[LABELS[condition],fmt(r['A']['coverage_percent'],r['A']['coverage_ci']),fmt(r['G']['coverage_percent'],r['G']['coverage_ci']),
                fmt(r['difference']['coverage_pp'],r['difference']['coverage_ci']),f"{r['A']['successes']}/{stats['n']}",f"{r['G']['successes']}/{stats['n']}",
                fmt(r['difference']['success_pp'],r['difference']['success_ci'])]
            lines.append('| '+' | '.join(cells)+' |')
            table.append('<tr>'+''.join('<td>'+html.escape(c)+'</td>' for c in cells)+'</tr>')
        r=stats['aggregates']['shift']
        summary=(f"变化条件宏平均：A覆盖率 {r['A_coverage_percent']:.2f}%，G {r['G_coverage_percent']:.2f}%；"
            f"G−A {fmt(r['coverage_difference_pp'],r['coverage_difference_ci'])} pp。"
            f"成功率：A {r['A_success_percent']:.2f}%，G {r['G_success_percent']:.2f}%；"
            f"差值 {fmt(r['success_difference_pp'],r['success_difference_ci'])} pp。")
        rel=stats['relative_to_clean']['max_coverage']
        drop=(f"变化条件相对clean的覆盖率变化：A {rel['A_shift_minus_clean_pp']:.2f} pp，G {rel['G_shift_minus_clean_pp']:.2f} pp；"
            f"两者之差 {fmt(rel['G_minus_A_change_pp'],rel['paired_ci'])} pp。正值表示G相对clean下降较少，仍须结合clean和绝对表现解释。")
        lines += ['',summary,'',drop,'']
        blocks.append('<h2>'+title+'</h2><div class="scroll"><table><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr>'+''.join(table)+'</table></div><p>'+html.escape(summary)+'</p><p>'+html.escape(drop)+'</p>')
    lines += ['## 资源开销','']
    resource_lines=[]
    for group,r in data['resources'].items():
        t=f"{group}：{r['parameters']:,}参数，全部可训练；训练墙钟{r['train_wall_seconds']/3600:.2f}小时，峰值分配显存{r['peak_cuda_bytes']/2**30:.2f}GiB；batch1推理中位数{r['latency']['median_ms']:.2f}ms，p95 {r['latency']['p95_ms']:.2f}ms。"
        lines.append(t);lines.append('');resource_lines.append(t)
    lines += ['推理为同设备、固定初始观测、预热10次后100次；包括预处理与CPU动作输出，不包括仿真和录像。','',
        '[完整统计](evaluation/G_results.json) · [完整审计](evaluation/G_comparison_audit.json) · [执行记录](G_EXECUTION.md) · [统一看板](http://127.0.0.1:8766/)','']
    data['finding']=finding;data['caveat']=caveat
    write_json(EXP/'evaluation/G_results.json',data)
    (EXP/'G_REPORT.md').write_text('\n'.join(lines))
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PushT G 实验报告</title><style>body{font:18px/1.65 system-ui;background:#f5f7fa;color:#203040;max-width:1400px;margin:auto;padding:28px}table{border-collapse:collapse;background:white}td,th{padding:12px;border-bottom:1px solid #ccd5df;text-align:left;white-space:nowrap}.scroll{overflow:auto}h2{margin-top:36px}</style><h1>PushT G：更大视觉编码器</h1>'
    page+=''.join('<p>'+html.escape(s)+'</p>' for s in [finding,lines[4],lines[5],caveat,lines[9]])
    page+=''.join(blocks)+'<h2>资源开销</h2>'+''.join('<p>'+html.escape(t)+'</p>' for t in resource_lines)
    page+='<p><a href="G_REPORT.md">Markdown报告</a> · <a href="evaluation/G_results.json">完整统计</a> · <a href="evaluation/G_comparison_audit.json">审计</a> · <a href="http://127.0.0.1:8766/">统一看板</a></p></html>'
    (EXP/'G_REPORT.html').write_text(page)
    write_json(EXP/'evaluation/G_delivery.json',dict(timestamp=time.time(),files={str(p.relative_to(EXP)):sha256(p) for p in [EXP/'G_REPORT.md',EXP/'G_REPORT.html',EXP/'evaluation/G_results.json',EXP/'evaluation/G_comparison_audit.json',EXP/'evaluation/G_latency.json']}))

if __name__=='__main__': render()
