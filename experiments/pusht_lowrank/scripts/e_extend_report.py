"""Verify E100 and add the measured 50-to-100 success comparison to the report."""
import html
import json
import re
import time
from .common import EXP, CONDITIONS, read_json, write_json, sha256
from .e_extend_train import OUT, PARENT
from .e_extend_evaluate import EV
from .e_extend_audit import audit
from .e_evaluate import NOISE
from .e_report import statistics, LABELS

TARGET = EXP / 'max_coverage_report.html'
START, END = '<!-- PUSHT_E100_BEGIN -->', '<!-- PUSHT_E100_END -->'


def update_metrics(source, data):
    """Keep the shared 02 table on the latest E100 coverage measurements."""
    match = re.search(r'<section\b[^>]*\bid="metrics"[^>]*>.*?</section>', source, re.S)
    assert match is not None
    section = match.group()
    row = ['<!-- PUSHT_E_METRICS_ROW_BEGIN --><tr id="e-metrics-row">'
           '<th scope="row"><span class="method"><span class="badge" style="--series:#a16b39">E</span>'
           '<span>低秩 + 动态 patch 权重<small>E_lowrank_patch_weight · 100 epochs（50→100续训）</small></span></span></th>']
    for condition in CONDITIONS:
        value = data['versus_epoch50']['background']['conditions'][condition]['E']
        low, high = value['coverage_ci']
        row.append(f'<td data-group="E_lowrank_patch_weight" data-condition="{condition}">'
                   f'<div class="cell-value">{value["coverage_percent"]:.2f}%</div>'
                   f'<div class="cell-ci">{low:.2f} – {high:.2f}%</div></td>')
    row.append('</tr><!-- PUSHT_E_METRICS_ROW_END -->')
    note = ('<!-- PUSHT_E_METRICS_NOTE_BEGIN --><br>'
            '各方法每种背景均为 100 个固定初态。E 已从 50 轮续训至 100 轮，其余方法训练 100 轮；'
            'E 的学习率轨迹与历史方法不同，此表比较各自的最终 checkpoint。'
            '<!-- PUSHT_E_METRICS_NOTE_END -->')
    for kind, replacement in [('ROW', ''.join(row)), ('NOTE', note)]:
        pattern = f'<!-- PUSHT_E_METRICS_{kind}_BEGIN -->.*?<!-- PUSHT_E_METRICS_{kind}_END -->'
        section, count = re.subn(pattern, lambda _: replacement, section, flags=re.S)
        assert count == 1, f'Expected one E metrics {kind} block'
    return source[:match.start()] + section + source[match.end():]


def results():
    audit()
    e100 = read_json(EV / 'episodes.json')
    e50 = read_json(EV.parent / 'episodes.json')
    b = read_json(EV.parent / 'B_reference_noise/episodes.json')
    b += [read_json(EXP/f'evaluation/B_lowrank/episodes/{c}/{s}.json')['summary']
          for s in range(200000,200100) for c in CONDITIONS]
    value = dict(complete=True, timestamp=time.time(), checkpoint=read_json(OUT/'selection.json'),
                 parent_checkpoint=read_json(PARENT/'selection.json'), audit_sha256=sha256(EV/'audit.json'),
                 labels={'B':'reference checkpoint (E50 or B100)', 'E':'E100 continuation'},
                 caveat=read_json(EXP/'configs/E_epoch100_continuation.json')['comparison_caveat'])
    for label, ref in [('versus_epoch50',e50), ('versus_B100',b)]:
        value[label] = dict(background=statistics(CONDITIONS,range(200000,200100),e100,ref),
                           noise=statistics(['original',*NOISE],range(200000,200020),e100,ref))
    write_json(EV/'results.json',value)
    return value


def table(data, suite):
    compared = data['versus_epoch50'][suite]
    b100 = data['versus_B100'][suite]
    n = compared['n']
    rows = []
    for c, r in compared['conditions'].items():
        current, previous, baseline = r['E'], r['B'], b100['conditions'][c]['B']
        cells = [f"{v['successes']}/{n} ({v['success_percent']:.1f}%)" for v in [previous,current,baseline]]
        ci = r['difference']['success_ci']
        rows.append(f'<tr><th>{html.escape(LABELS[c])}</th>' + ''.join(f'<td>{x}</td>' for x in cells) +
                    f"<td>{r['difference']['success_pp']:+.2f} pp<br><small>[{ci[0]:+.2f}, {ci[1]:+.2f}]</small></td>"+
                    f"<td>{current['coverage_percent']:.2f}%</td></tr>")
    return '<div style="overflow-x:auto"><table><thead><tr><th>条件</th><th>E · 50轮</th><th>E · 100轮续训</th><th>B · 100轮参考</th><th>E100−E50 成功率差<br>配对95% CI</th><th>E100平均最大覆盖率</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'


def render(data):
    background=data['versus_epoch50']['background']['aggregates']['all']
    noise=data['versus_epoch50']['noise']['aggregates']['shift']
    count_background=sum(r['E']['successes'] for r in data['versus_epoch50']['background']['conditions'].values())
    count_noise=sum(r['E']['successes'] for c,r in data['versus_epoch50']['noise']['conditions'].items() if c!='original')
    root='evaluation/E_lowrank_patch_weight/epoch100'
    run='runs/E_lowrank_patch_weight/seed_42/extend100'
    block='\n'.join([START,
        '<section id="pusht-e100" style="background:white;border:2px solid #688f80;border-radius:16px;padding:24px;margin:28px 0">',
        '<h2>E 最新结果 · 从50轮续训至100轮</h2>',
        '<p>已完成100/100轮、36,200次更新及460个新回合。seed42，batch64，FP32，无验证集，使用epoch100最终模型。</p>',
        f'<p><strong>三背景成功率 {background["E_success_percent"]:.2f}%（{count_background}/300）</strong>，50轮为 {background["B_success_percent"]:.2f}%，变化 {background["success_difference_pp"]:+.2f} 个百分点。<br>',
        f'<strong>八噪声成功率 {noise["E_success_percent"]:.2f}%（{count_noise}/160）</strong>，50轮为 {noise["B_success_percent"]:.2f}%，变化 {noise["success_difference_pp"]:+.2f} 个百分点。</p>',
        '<p>恢复epoch50的模型、AdamW和全部随机状态，前50轮训练记录逐项保留。原50轮cosine已到1e-5，第51–100轮保持1e-5。它与历史B虽然总轮数相同，但学习率轨迹不同；这是看过50轮结果后的探索性续训比较。</p>',
        '<h3>三背景 · 每条件100个相同初态</h3>',table(data,'background'),
        '<h3>噪声 · 每条件20个相同初态</h3>',table(data,'noise'),
        '<p>成功定义为300步内覆盖率达到95%；背景300回合、噪声160回合；噪声表的clean复用20个原始背景回合。置信区间按初态配对bootstrap 10,000次、seed42，不覆盖训练种子波动。</p>',
        f'<p><a href="{root}/results.json">完整统计</a> · <a href="{root}/audit.json">完整审计</a> · <a href="{root}/episodes.json">460回合来源</a> · <a href="{run}/checkpoints/epoch_100.pt">epoch100 checkpoint</a> · <a href="{run}/history.json">100轮训练记录</a> · <a href="http://127.0.0.1:8766/">实时进度看板</a></p>',
        '<p>下方E50章节及历史A–D保留原始结果；本节为最新E100续训结果。</p></section>',END])
    original=TARGET.read_text()
    if START in original:
        before, rest=original.split(START,1)
        _,after=rest.split(END,1)
        updated=before+block+after
    else:
        updated=original.replace('</header>','</header>\n'+block,1)
    header,tail=updated.split('</header>',1)
    intro=(f'<p class="intro">E 已从50轮续训至100轮并完成同协议460回合复测：三背景成功率 {background["E_success_percent"]:.2f}%，'
           f'八噪声成功率 {noise["E_success_percent"]:.2f}%。下方先展示最新E100与E50的配对对比，再保留此前结果。</p>')
    header=re.sub(r'<p class="intro">.*?</p>',lambda _:intro,header,flags=re.S)
    header=header.replace('E：<strong>50 轮 / 18,100 更新</strong> · epoch-50 last','E最新：<strong>100 轮 / 36,200 更新</strong> · epoch-100 last')
    header=header.replace('href="#e-summary">E 实验总结</a>', 'href="#e-summary">E50 历史总结</a>')
    header=header.replace('>下载 E / B 对比 CSV</a>', '>下载 E50 / B 历史对比 CSV</a>')
    if 'href="#pusht-e100"' not in header:
        header=header.replace('<div class="toolbar">','<div class="toolbar"><a class="button" href="#pusht-e100">E100 最新复测</a>',1)
    updated=header+'</header>'+tail
    updated=update_metrics(updated,data)
    temporary=TARGET.with_suffix('.tmp.html')
    temporary.write_text(updated)
    temporary.replace(TARGET)
    # A compact machine-readable comparison is the canonical result deliverable.
    write_json(EV/'delivery.json',dict(timestamp=time.time(),report=str(TARGET),report_sha256=sha256(TARGET),
        results_sha256=sha256(EV/'results.json'),audit_sha256=sha256(EV/'audit.json'),
        background_successes=count_background,background_episodes=300,noise_successes=count_noise,noise_episodes=160))
    print(json.dumps(read_json(EV/'delivery.json'),ensure_ascii=False),flush=True)


if __name__ == '__main__':
    render(results())
