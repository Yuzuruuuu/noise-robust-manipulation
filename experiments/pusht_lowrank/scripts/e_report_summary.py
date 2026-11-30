"""Refresh the E report's presentation from frozen, audited experiment results."""
import hashlib
import json
import re
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
EV = EXP / 'evaluation/E_lowrank_patch_weight'
TARGET = EXP / 'max_coverage_report.html'
START, END = '<!-- PUSHT_E_SUMMARY_BEGIN -->', '<!-- PUSHT_E_SUMMARY_END -->'


def strip_metrics_additions(source):
    for kind in ['ROW', 'NOTE']:
        source = re.sub(
            f'<!-- PUSHT_E_METRICS_{kind}_BEGIN -->.*?<!-- PUSHT_E_METRICS_{kind}_END -->',
            '', source, flags=re.S)
    return source


def historical_tail(source):
    return strip_metrics_additions(source).split('<!-- PUSHT_E_END -->', 1)[1]


def update_metrics(source, results):
    source = strip_metrics_additions(source)
    match = re.search(r'<section\b[^>]*\bid="metrics"[^>]*>.*?</section>', source, re.S)
    assert match is not None
    section = match.group()
    row = ['<!-- PUSHT_E_METRICS_ROW_BEGIN --><tr id="e-metrics-row">'
           '<th scope="row"><span class="method"><span class="badge" style="--series:#a16b39">E</span>'
           '<span>低秩 + 动态 patch 权重<small>E_lowrank_patch_weight · 50 epochs</small></span></span></th>']
    for condition, values in results['background']['conditions'].items():
        value = values['E']
        low, high = value['coverage_ci']
        row.append(f'<td data-group="E_lowrank_patch_weight" data-condition="{condition}">'
                   f'<div class="cell-value">{value["coverage_percent"]:.2f}%</div>'
                   f'<div class="cell-ci">{low:.2f} – {high:.2f}%</div></td>')
    row.append('</tr><!-- PUSHT_E_METRICS_ROW_END -->')
    ib_row = re.search(r'<tr>(?:(?!</tr>).)*data-group="stablevla_ib_dinoact"', section, re.S)
    assert ib_row is not None
    section = section[:ib_row.start()] + ''.join(row) + section[ib_row.start():]
    note = ('<!-- PUSHT_E_METRICS_NOTE_BEGIN --><br>'
            '各方法每种背景均为 100 个固定初态。E 训练 50 轮，其余方法训练 100 轮；此表为不同训练预算下的 checkpoint 对比。'
            '<!-- PUSHT_E_METRICS_NOTE_END -->')
    section = section.replace('</caption>', note + '</caption>', 1)
    return source[:match.start()] + section + source[match.end():]


def read(path):
    return json.loads(path.read_text())


def ci(bounds):
    return f'[{bounds[0]:+.2f}, {bounds[1]:+.2f}]'


def summary(results, diagnostics, history):
    background = results['background']['aggregates']['all']
    shift = results['background']['aggregates']['shift']
    clean = results['background']['conditions']['original']
    noise = results['noise']['aggregates']['shift']
    conditions = results['noise']['conditions']
    background_successes = {m: sum(c[m]['successes'] for c in results['background']['conditions'].values()) for m in ['B', 'E']}
    noise_successes = {m: sum(c[m]['successes'] for k, c in conditions.items() if k != 'original') for m in ['B', 'E']}
    weights = list(diagnostics['weight_statistics'].values())
    interventions = diagnostics['intervention_averages']
    parts = [START, '''<style>
#pusht-e .e-summary{background:#f3f7f4;border:1px solid #cddfd5;border-radius:12px;padding:22px;margin:20px 0 24px}
#pusht-e .e-summary h3{margin:0 0 12px;font-size:21px}
#pusht-e .e-summary h4{font-size:16px;margin:20px 0 8px}
#pusht-e .e-verdict{font-size:16px;line-height:1.85;margin:0 0 18px}
#pusht-e .e-kpis{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
#pusht-e .e-kpi{background:#fff;border:1px solid #d9e5de;border-radius:10px;padding:18px;min-width:0}
#pusht-e .e-kpi-label{font-size:13px;color:#4b6464}
#pusht-e .e-kpi-value{font-size:32px;font-weight:750;line-height:1.3;margin:9px 0 4px;font-variant-numeric:tabular-nums}
#pusht-e .e-kpi p{font-size:13px;margin:6px 0;line-height:1.7}
#pusht-e .e-kpi .e-delta{color:#8b4d36;font-weight:650}
#pusht-e .e-reading{padding-left:21px;font-size:14px;line-height:1.9;margin:8px 0}
#pusht-e .e-reading li+li{margin-top:9px}
#pusht-e .e-summary .e-scope{font-size:13px;border-top:1px solid #d5e2d9;padding-top:14px;margin:18px 0 0}
#pusht-e .e-nav{display:flex;gap:8px 18px;flex-wrap:wrap;font-size:13px;margin-top:17px}
#pusht-e [id]{scroll-margin-top:20px}
@media(max-width:760px){#pusht-e .e-kpis{grid-template-columns:minmax(0,1fr)}#pusht-e .e-summary{padding:16px}#pusht-e .e-kpi-value{font-size:30px}}
@media print{#pusht-e .e-nav{display:none}#pusht-e .e-kpis{grid-template-columns:repeat(3,minmax(0,1fr))}#pusht-e .e-summary{break-inside:avoid}}
</style>
<div class="e-summary" id="e-summary" role="region" aria-labelledby="e-summary-heading">
<h3 id="e-summary-heading">E 实验总结 · 未观察到优于 B 的总体表现</h3>
<p class="e-verdict">动态 patch 门控已完成训练并参与动作计算，但这份 <strong>E epoch-50</strong> checkpoint 的三背景平均覆盖率和噪声成功率均低于 <strong>B epoch-100</strong>。当前结果不支持“加入动态权重即可改善鲁棒性”；训练预算不同，尚不能把下降归因于门控本身。</p>
<div class="e-kpis">''']
    cards = [
        ('三背景 · 平均最大覆盖率', background, 'coverage', '100 个初态 × 3 条件'),
        ('三背景 · 平均成功率', background, 'success', f'E {background_successes["E"]}/300 · B {background_successes["B"]}/300'),
        ('八噪声 · 平均成功率', noise, 'success', f'E {noise_successes["E"]}/160 · B {noise_successes["B"]}/160，不含 clean'),
    ]
    for label, data, metric, note in cards:
        parts.append(
            f'<div class="e-kpi"><div class="e-kpi-label">{label}</div>'
            f'<div class="e-kpi-value">{data[f"E_{metric}_percent"]:.2f}%</div>'
            f'<p>B 参考：{data[f"B_{metric}_percent"]:.2f}%</p>'
            f'<p class="e-delta">E−B {data[f"{metric}_difference_pp"]:+.2f} 个百分点</p>'
            f'<p>配对 95% CI<br>{ci(data[f"{metric}_difference_ci"])}</p>'
            f'<small>{note}</small></div>'
        )
    parts += ['</div><h4>如何解读这些结果</h4><ul class="e-reading">',
        f'<li><strong>原始背景性能也下降。</strong>100 个初态中，E 成功 {clean["E"]["successes"]} 次，'
        f'B 成功 {clean["B"]["successes"]} 次；平均最大覆盖率为 {clean["E"]["coverage_percent"]:.2f}% '
        f'对 {clean["B"]["coverage_percent"]:.2f}%。因此不能把整体差距只解释为噪声或换背景造成的退化。</li>',
        f'<li><strong>变化背景未见覆盖率收益。</strong>彩色与纹理背景等权平均为 E {shift["E_coverage_percent"]:.2f}%、'
        f'B {shift["B_coverage_percent"]:.2f}%，差值 {shift["coverage_difference_pp"]:+.2f} 个百分点，'
        f'配对 95% CI {ci(shift["coverage_difference_ci"])} 跨过 0；'
        f'对应平均成功率为 E {shift["E_success_percent"]:.2f}%、B {shift["B_success_percent"]:.2f}%。</li>',
        f'<li><strong>噪声下总体更弱，单项例外不足以证明改善。</strong>八噪声平均最大覆盖率为 '
        f'E {noise["E_coverage_percent"]:.2f}%、B {noise["B_coverage_percent"]:.2f}%，差值 '
        f'{noise["coverage_difference_pp"]:+.2f} 个百分点，配对 95% CI {ci(noise["coverage_difference_ci"])}。'
        f'Dirt L1 的覆盖率降幅最大（{conditions["dirt_L1"]["difference"]["coverage_pp"]:+.2f} 个百分点，E 0/20 成功）；'
        f'Shot L2 虽有 {conditions["shot_L2"]["difference"]["coverage_pp"]:+.2f} 个百分点的覆盖率数值上升，'
        '区间仍跨 0，且成功率从 45% 降至 20%。逐条件结果属于探索性分析。</li>',
        f'<li><strong>门控学到了非均匀权重，但收益未经证实。</strong>各条件权重均值范围 '
        f'{min(w["mean"] for w in weights):.3f}–{max(w["mean"] for w in weights):.3f}，'
        f'逐帧空间标准差均值范围 {min(w["spatial_std"] for w in weights):.3f}–{max(w["spatial_std"] for w in weights):.3f}，'
        '未触及预设饱和阈值。将权重设为全 1、每帧均值或帧内打乱，动作 MAE 分别变化 '
        f'{interventions["ones"]["mae_pixels"]:.3f} / {interventions["mean"]["mae_pixels"]:.3f} / '
        f'{interventions["shuffle"]["mae_pixels"]:.3f} 像素；这些离线变化不等于闭环收益。</li>',
        '</ul>',
        f'<p><strong>训练情况：</strong>50/50 轮、18,100 次更新完成，训练 L1 从第 1 轮的 '
        f'{history[0]["l1"]:.4f} 降至第 50 轮的 {history[-1]["l1"]:.4f}。'
        '这说明训练损失下降，不能仅凭训练曲线判断泛化改善或过拟合。</p>',
        '<p><strong>后续验证建议：</strong>优先在相同训练预算与优化设置下比较 B/E，并增加训练种子；'
        '若要判断空间门控的作用，再补全 1、均值替代和打乱权重的闭环评测。</p>',
        '<p class="e-scope"><strong>统计范围：</strong>本次新增 E 460 个唯一回合 + B 160 个噪声参考回合；'
        '九条件统计中的 20 个 clean 回合复用三背景评测。汇总按条件等权，置信区间按初态配对重采样，'
        '不覆盖训练种子波动。E 为 50 轮，历史 B 为 100 轮；结果属于固定 checkpoint 的探索性比较。</p>',
        '<nav class="e-nav" aria-label="E 实验详细结果"><a href="#e-background">三背景数据</a>'
        '<a href="#e-noise">九条件噪声数据</a><a href="#e-diagnostics">训练与门控诊断</a>'
        '<a href="#metrics">02 完整指标（含 E）</a></nav></div>', END]
    return '\n'.join(parts)


def refresh(source):
    results = read(EV / 'results.json')
    audit = read(EV / 'audit.json')
    diagnostics = read(EV / 'diagnostics/summary.json')
    history = read(EXP / 'runs/E_lowrank_patch_weight/seed_42/history.json')
    assert results['complete'] and audit['complete'] and diagnostics['complete']
    assert results['audit_sha256'] == hashlib.sha256((EV / 'audit.json').read_bytes()).hexdigest()
    assert audit['diagnostics_sha256'] == hashlib.sha256((EV / 'diagnostics/summary.json').read_bytes()).hexdigest()
    assert diagnostics['checkpoint_sha256'] == results['checkpoint']['sha256']
    assert len(history) == 50 and history[-1]['step'] == 18100
    if START in source:
        before, rest = source.split(START, 1)
        _, after = rest.split(END, 1)
        source = before + after
    anchor = '<h2 id="pusht-e-heading">E · 动态 patch 权重 / PushT</h2>'
    assert source.count(anchor) == 1
    source = source.replace(anchor, anchor + summary(results, diagnostics, history), 1)
    # The report presents aggregate results; per-initial-state artifacts stay on disk.
    source = re.sub(r'<h3(?: id="e-gallery")?>固定场景权重图</h3>.*?(?=<p class="e-links">)',
                    '', source, flags=re.S)
    source = re.sub(r'<details><summary>460个E回合的轨迹、录像与查询权重</summary>.*?</details>',
                    '', source, flags=re.S)
    for title, target in [
        ('三背景 · 每条件100个固定初态', 'e-background'),
        ('九条件噪声检查 · 每条件20个固定初态', 'e-noise'),
        ('训练与门控诊断', 'e-diagnostics'),
    ]:
        source = source.replace(f'<h3>{title}</h3>', f'<h3 id="{target}">{title}</h3>', 1)
    source = update_metrics(source, results)
    # Add E to the shared table while preserving all historical metric values.
    header, tail = source.split('</header>', 1)
    header = re.sub(r'<p class="intro">.*?</p>',
        f'<p class="intro">E 动态 patch 权重实验已完成：三背景平均最大覆盖率 {results["background"]["aggregates"]["all"]["E_coverage_percent"]:.2f}%，'
        f'八噪声平均成功率 {results["noise"]["aggregates"]["shift"]["E_success_percent"]:.2f}%，本次均低于 B 参考。E 训练 50 轮，历史 B 训练 100 轮，'
        '因此不能将差异单独归因于门控。下方汇总 E 的结果，并保留 A–D 与 IB-Adapter 的历史对比。</p>', header)
    header = re.sub(r'<div class="meta">.*?</div>',
        '<div class="meta"><span>训练 <strong>seed 42 · batch 64</strong></span>'
        '<span>E：<strong>50 轮 / 18,100 更新</strong> · epoch-50 last</span>'
        '<span>历史组：<strong>100 轮 / 36,200 更新</strong></span>'
        '<span>E：<strong>460</strong> 个唯一评测回合</span>'
        '<span>B：新增 <strong>160</strong> 个噪声参考回合</span></div>', header)
    header = header.replace('>下载指标 CSV</a>', '>下载历史组 CSV</a>')
    header = header.replace('>历史组完整指标</a>', '>完整指标（含 E）</a>')
    header = header.replace('>查看完整指标</a>', '>完整指标（含 E）</a>')
    if 'href="#e-summary"' not in header:
        header = header.replace('<div class="toolbar">', '<div class="toolbar">'
            '<a class="button" href="#e-summary">E 实验总结</a>'
            '<a class="button" download="E_summary.csv" href="evaluation/E_lowrank_patch_weight/summary.csv">下载 E / B 对比 CSV</a>', 1)
    return header + '</header>' + tail


def main():
    original = TARGET.read_text()
    updated = refresh(original)
    assert historical_tail(updated) == historical_tail(original)
    assert refresh(updated) == updated
    temporary = TARGET.with_suffix('.tmp.html')
    temporary.write_text(updated)
    temporary.replace(TARGET)
    print(f'Updated E summary: {TARGET}')


if __name__ == '__main__':
    main()
