"""Publish F results only after complete training and episode audits."""
import html
import time
from .common import EXP, CONDITIONS, read_json, write_json, sha256
from .f_model import OUT
from .f_evaluate import EV, NOISE
from .f_audit import audit, E_EV
from .e_report import statistics, LABELS


def comparison(conditions, seeds, current, reference):
    result = statistics(conditions, seeds, current, reference)
    for row in result['conditions'].values():
        row['F'] = row.pop('E')
        row['reference'] = row.pop('B')
    for label, row in result['aggregates'].items():
        result['aggregates'][label] = {k.replace('E_', 'F_').replace('B_', 'reference_'): v for k,v in row.items()}
    return result


def render():
    audit()
    current = read_json(EV/'episodes.json')
    baseline = read_json(E_EV/'B_reference_noise/episodes.json') + [
        read_json(EXP/f'evaluation/B_lowrank/episodes/{c}/{s}.json')['summary']
        for s in range(200000,200100) for c in CONDITIONS]
    refs = {'B100': baseline, 'E100': read_json(E_EV/'epoch100/episodes.json'), 'E50 (historical)': read_json(E_EV/'episodes.json')}
    data = dict(complete=True, timestamp=time.time(), checkpoint=read_json(OUT/'selection.json'),
                audit_sha256=sha256(EV/'audit.json'), comparisons={})
    caveat = ('F与E100使用相同更新预算和学习率轨迹；历史B100学习率轨迹不同。'
              'E50单独作为历史结果，训练预算不同。单训练seed，区间仅覆盖评测场景抽样，不覆盖训练随机性；'
              '历史结果已被查看，此为探索性实验。')
    data['caveat'] = caveat
    lines = ['# PushT F：128维视觉VAE正式实验', '',
             '100 epoch，36,200次更新，batch64，seed42，FP32，无验证集，仅评epoch100 final。', '',
             '完成460个独立回合：三背景各100回合，八噪声各20回合；九条件统计复用20个clean回合。', '', caveat, '',
             '逐条件成功率区间为Wilson95%；差值区间按场景配对bootstrap 10,000次、seed42，各条件共同重采样。单位为百分比或百分点。', '']
    blocks = []
    for label, reference in refs.items():
        suites = {'background': comparison(CONDITIONS, range(200000,200100), current, reference),
                  'noise': comparison(['original',*NOISE], range(200000,200020), current, reference)}
        data['comparisons'][label] = suites
        for suite, stats in suites.items():
            title = f'F vs {label} · {suite}'
            lines += [f'## {title}', '', '| 条件 | F成功率 [95%CI] | 对照成功率 [95%CI] | F−对照 [配对95%CI] |', '|---|---|---|---|']
            rows = []
            def fmt(value, ci):
                return f'{value:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]'
            for condition, row in stats['conditions'].items():
                cells = [LABELS[condition], fmt(row['F']['success_percent'],row['F']['success_ci']),
                         fmt(row['reference']['success_percent'],row['reference']['success_ci']),
                         fmt(row['difference']['success_pp'],row['difference']['success_ci'])]
                lines.append('| '+' | '.join(cells)+' |')
                rows.append('<tr>'+''.join('<td>'+html.escape(c)+'</td>' for c in cells)+'</tr>')
            aggregates = []
            for key, name in [('shift','八噪声等权宏平均' if suite=='noise' else '两种变化背景平均'),('all','九条件平均' if suite=='noise' else '三背景平均')]:
                r = stats['aggregates'][key]
                text = (f'{name}：F {r["F_success_percent"]:.2f}%，对照 {r["reference_success_percent"]:.2f}%；'
                        f'差值 {fmt(r["success_difference_pp"],r["success_difference_ci"])} pp。')
                aggregates.append(text)
            lines += ['', *aggregates, '']
            blocks.append('<section><h2>'+html.escape(title)+'</h2><div class="scroll"><table><thead><tr><th>条件</th><th>F成功率 [95%CI]</th><th>对照成功率 [95%CI]</th><th>配对差值 [95%CI]</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'+''.join('<p>'+html.escape(t)+'</p>' for t in aggregates)+'</section>')
    lines += ['## 证据', '', '[完整统计](evaluation/F_vae_latent128/results.json) · [审计](evaluation/F_vae_latent128/audit.json) · [回合](evaluation/F_vae_latent128/episodes.json)', '']
    write_json(EV/'results.json',data)
    (EXP/'F_REPORT.md').write_text('\n'.join(lines))
    header = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PushT F 实验报告</title><style>body{font:18px/1.6 system-ui;background:#f4f7fa;color:#203040;max-width:1250px;margin:auto;padding:28px}section{background:white;padding:24px;margin:24px 0;border-radius:12px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:10px;border-bottom:1px solid #dce3eb;text-align:left}.scroll{overflow-x:auto}</style><h1>PushT F：128维视觉VAE</h1>'
    intro = ''.join('<p>'+html.escape(t)+'</p>' for t in [lines[2],lines[4],caveat,lines[8]])
    links = '<p><a href="evaluation/F_vae_latent128/results.json">完整统计</a> · <a href="evaluation/F_vae_latent128/audit.json">审计</a> · <a href="F_REPORT.md">Markdown</a> · <a href="http://127.0.0.1:8766">统一看板</a></p>'
    (EXP/'F_REPORT.html').write_text(header+intro+''.join(blocks)+links+'</html>')
    write_json(EV/'delivery.json',dict(timestamp=time.time(),results_sha256=sha256(EV/'results.json'),
        audit_sha256=sha256(EV/'audit.json'),markdown_sha256=sha256(EXP/'F_REPORT.md'),html_sha256=sha256(EXP/'F_REPORT.html')))


if __name__ == '__main__':
    render()
