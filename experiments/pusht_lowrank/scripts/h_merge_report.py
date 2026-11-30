"""Publish audited H results into the local aggregate report, preserving historical content."""
import html
import re
from pathlib import Path
from .common import EXP, read_json


def build():
    result=read_json(EXP/'evaluation/H_comparison.json')
    assert result['passed'] and result['episodes']==1500
    target=EXP/'max_coverage_report.html'
    base=target.read_text()
    if 'id="pusht-h"' in base:
        raise RuntimeError('H section already present; update it explicitly rather than duplicating it')
    names={'H_B50':'B50 · 原始基线','H_aug':'H_aug · 仅背景增强','H_pose':'H_pose · 仅位姿监督','H_full':'H_full · 增强＋位姿监督','H_B_steps27150':'B_steps · 同步数预算对照'}
    rows=[];success=[];pose=[];examples=[]
    conditions=('original','color_native','texture_native')
    for group, name in names.items():
        row=result['summary'][group];pin=result['pins'][group];budget=pin['budget']
        cls=' class="h-main"' if group=='H_full' else (' class="h-best"' if group=='H_B_steps27150' else '')
        values=[row[c]['mean_max_coverage'] for c in conditions]+[row['robust_macro_coverage']]
        rows.append(f'<tr{cls}><th scope="row">{html.escape(name)}</th><td>{budget["epochs"]} / {budget["steps"]:,}</td>'+''.join(f'<td>{v:.2%}</td>' for v in values)+'</tr>')
        for c in conditions:
            r=row[c];lo,hi=r['wilson95']
            success.append(f'<tr><th>{group} / {c}</th><td>{r["success_rate"]:.2%}</td><td>[{lo:.2%}, {hi:.2%}]</td><td>{r["mean_final_coverage"]:.4f}</td><td>{r["timeouts"]}</td><td>{r["exceptions"]}</td></tr>')
        d=pin['training_pose_diagnostic']
        pose.append(f'<tr><th>{group}</th><td>{d["xy_mae_pixels"]:.2f}</td><td>{d["angle_mae_radians"]:.4f}</td><td>{"是" if d["auxiliary_head_trained"] else "否（随机头）"}</td></tr>')
        selected=read_json(EXP/f'evaluation/{group}/examples.json')
        links=[]
        for condition,outcomes in selected.items():
            for outcome,ex in outcomes.items():
                path=f'evaluation/{group}/videos/{condition}/'+Path(ex['video_path']).name
                assert (EXP/path).exists()
                links.append(f'<a href="{html.escape(path,quote=True)}">{condition} · {"首成功" if outcome=="success" else "首失败"} · {ex["seed"]}</a>')
        examples.append(f'<div class="h-videos"><strong>{group}</strong>'+''.join(links)+'</div>')
    pairs=[]
    for group,pair in result['paired_H_full_minus'].items():
        v=pair['max_coverage']['robust_macro'];lo,hi=v['ci95']
        pairs.append(f'<tr><th>H_full − {group}</th><td>{v["difference"]*100:+.2f}</td><td>[{lo*100:+.2f}, {hi*100:+.2f}]</td></tr>')
    section='''
<section id="pusht-h" aria-labelledby="pusht-h-heading" class="h-panel">
<div class="section-heading"><h2 id="pusht-h-heading">H · 背景增强与当前位姿监督</h2><span class="status">2026-11-16 · 5组 / 1,500回合 · 总审计通过</span></div>
<p class="h-lead">完整方案 H_full 未优于 B50；本轮位姿监督呈负收益，同步数预算对照表现最好。</p>
<p>本节是独立的五组对照。每组使用100个相同初态 × 原始／颜色／纹理三条件；训练seed42，固定final checkpoint，无validation或测试选模型。下方历史实验保留原口径，不与本节直接混排。</p>
<div class="table-wrap"><table id="h-results"><caption>平均最大覆盖率（越高越好）；扰动均值为颜色、纹理条件等权平均，不是成功率。</caption><thead><tr><th>组别</th><th>轮数 / 更新</th><th>原始背景</th><th>颜色背景</th><th>纹理背景</th><th>扰动均值</th></tr></thead><tbody>'''+''.join(rows)+'''</tbody></table></div>
<div class="findings">
<div class="finding"><h3>位姿监督没有转化为控制收益</h3><p>H_full的扰动覆盖率为58.16%，低于B50的64.17%和H_aug的69.53%。H_pose同样低于B50。H_full在原训练观测上的位置MAE为6.64像素，但该训练集诊断不能证明测试控制能力改善。</p></div>
<div class="finding secondary"><h3>增强收益仍受训练预算影响</h3><p>H_aug高于B50，但75轮的原始数据预算对照达到77.92%。B_steps与H_aug/H_full匹配27,150次更新和1,735,200次样本曝光，尾批与逐源帧曝光分布不同；本轮不能把相对B50的提升单独归因于背景增强。</p></div>
</div>
<h3 class="h-subtitle">H_full 的配对差值</h3>
<div class="table-wrap"><table><caption>以初态为单位共同重采样三条件，bootstrap 10,000次、seed42；单位为百分点。</caption><thead><tr><th>比较</th><th>扰动覆盖率差</th><th>95% 场景区间</th></tr></thead><tbody>'''+''.join(pairs)+'''</tbody></table></div>
<p class="small-note">仅一个训练seed。以上区间反映场景抽样，不覆盖训练随机性，也不能据此断言位姿监督普遍无效。</p>
<details><summary>逐条件成功率、最终覆盖率与超时</summary><div class="table-wrap"><table><thead><tr><th>组别 / 条件</th><th>成功率</th><th>Wilson 95%区间</th><th>最终覆盖率</th><th>超时</th><th>异常</th></tr></thead><tbody>'''+''.join(success)+'''</tbody></table></div></details>
<details><summary>训练集位姿诊断（latent=0）</summary><p>全部23,136个原训练观测，关闭posterior，不用于checkpoint选择；零权重组的辅助头未经训练，其误差不能用于给表征排序。</p><div class="table-wrap"><table><thead><tr><th>组别</th><th>位置MAE / px</th><th>角度MAE / rad</th><th>位姿头参与训练</th></tr></thead><tbody>'''+''.join(pose)+'''</tbody></table></div></details>
<details><summary>固定seed顺序的首个成功／失败视频</summary>'''+''.join(examples)+'''</details>
<details><summary>数据增强修订与验收依据</summary><p>用户批准保留源图全部非白色像素，仅替换纯白背景。原生512×512颜色／纹理背景双线性缩放到224；原抗锯齿边缘保留白色混合分量，不等同于512画布上重新绘制前景。原始23,136 + 颜色5,784 + 纹理5,784，源动作窗口、padding与当前位姿对应性均全量核验。结论针对已知扰动类型的独立场景／纹理实例，不宣称完全未知扰动OOD。</p><p>五组训练预算、中途恢复、无GT部署、1,500回合记录及全部视频解码均验收通过。历史B100使用过validation诊断且预算不同，仅保留为历史参考，不参与本节配对统计。</p></details>
<div class="toolbar"><a class="button" href="H_REPORT.html">H完整报告</a><a class="button" href="evaluation/H_comparison.json">五组统计与证据JSON</a><a class="button" href="H_EXECUTION.md">执行记录</a><a class="button" href="data/H_augmentation/stratified_previews/index.json">分层前景对照索引</a><a class="button" href="#metrics">查看历史汇总</a></div>
</section>
'''
    css='''<style>
.h-panel{background:#fff;border:2px solid #147d6c;border-radius:16px;padding:26px;margin:28px 0 40px}.h-lead{font-size:21px;font-weight:650;color:#164e43}.h-panel .h-subtitle{margin:26px 0 14px}.h-panel td{font-variant-numeric:tabular-nums}.h-panel table th:first-child{width:auto}.h-panel .h-main{background:#fff4ec}.h-panel .h-best{background:#edf8f0}.h-panel details{margin-top:18px;border-top:1px solid #dce5e3;padding-top:14px}.h-panel summary{cursor:pointer;font-weight:650}.h-videos{display:grid;gap:6px;margin:18px 0;font-size:14px}.h-videos a{overflow-wrap:anywhere}@media(max-width:700px){.h-panel{padding:16px}.h-panel .section-heading{align-items:flex-start;flex-direction:column}.h-panel .findings{grid-template-columns:1fr}}@media print{.h-panel{break-before:page}.h-panel details{display:block}}
</style>'''
    base=re.sub(r'<title>.*?</title>','<title>PushT 实验结果汇总 · H、E、G 与历史对照</title>',base,count=1)
    base=base.replace('</head>',css+'</head>',1)
    base=base.replace('历史组、E 与 G · 结果已审计','H、E、G 与历史组 · 分组呈现',1)
    base=base.replace('低秩视觉策略 · 历史A–D / IB-Adapter、E 与 G','低秩视觉策略 · H增强／位姿监督、E、G与历史对照',1)
    base=re.sub(r'<p class="intro">.*?</p>','<p class="intro">最新H实验已完成五组训练和1,500回合评测。先展示H的受控比较、配对区间与证据，再保留此前E、G及历史结果；不同预算的实验不直接混排归因。</p>',base,count=1,flags=re.S)
    base=base.replace('<div class="toolbar">','<div class="toolbar"><a class="button" href="#pusht-h">H 最新五组结果</a><a class="button" href="F_REPORT.html">F 视觉VAE报告</a>',1)
    base=base.replace('</header>','</header>'+section,1)
    target.write_text(base)
    print('Updated',target)


if __name__=='__main__':build()
