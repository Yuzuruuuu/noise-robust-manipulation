"""Add verified H_full epoch100 success rates while preserving historical comparisons."""
import re
from .common import EXP, CONDITIONS, read_json

def build():
    data=read_json(EXP/'evaluation/H_full/epoch100/audit.json');assert data['passed'] and data['episodes']==300
    names=dict(original='原始背景',color_native='颜色背景',texture_native='纹理背景')
    rows=[]
    for c in CONDITIONS:
        old=data['parent_summary'][c];new=data['summary'][c];delta=data['paired_100_minus_50']['success_reach'][c]
        lo,hi=new['wilson95'];dl,dh=delta['ci95']
        rows.append(f'<tr><th>{names[c]}</th><td>{old["success_rate"]:.0%}</td><td><strong>{new["success_rate"]:.0%}</strong> ({round(new["success_rate"]*100)}/100)</td><td>[{lo:.1%}, {hi:.1%}]</td><td>{delta["difference"]*100:+.1f} pp [{dl*100:+.1f}, {dh*100:+.1f}]</td><td>{old["mean_max_coverage"]:.2%} → {new["mean_max_coverage"]:.2%}</td><td>{new["exceptions"]}</td></tr>')
    total=sum(round(data['summary'][c]['success_rate']*100) for c in CONDITIONS)
    old_total=sum(round(data['parent_summary'][c]['success_rate']*100) for c in CONDITIONS)
    section='''<!-- H_FULL_100_BEGIN -->
<section class="h-panel" id="h-full-100"><h2>H_full · 增强＋位姿监督：累计100 epoch复测</h2>'''
    section+=f'<p class="h-lead">300回合成功率：{old_total/300:.2%}（50轮，{old_total}/300）→ {total/300:.2%}（100轮，{total}/300）。</p>'
    section+='''<p>从50轮最终checkpoint恢复模型、AdamW与随机状态，再训练50轮，累计54,300次更新。续训学习率固定1e-5；batch64、seed42、位姿损失权重0.1、全量微调、无验证集。使用100轮最终模型，沿用原100个初态×3条件，共300个新回合；成功判定沿用原评测配置：回合中覆盖率达到0.95，且回合有效。</p>
<div class="table-wrap"><table><caption>成功率与50轮配对比较；覆盖率是独立指标。</caption><thead><tr><th>条件</th><th>50轮成功率</th><th>100轮成功率</th><th>100轮Wilson 95%区间</th><th>成功率差及配对95%区间</th><th>平均最大覆盖率：50→100轮</th><th>异常回合</th></tr></thead><tbody>'''+''.join(rows)+'''</tbody></table></div>
<p>配对区间按相同初态联合重采样三条件，bootstrap 10,000次、seed42；仅覆盖场景抽样，不覆盖训练随机性。下方原H五组比较保留50轮H_full历史结果；本次额外训练预算不能单独归因于位姿监督或增强。</p>
<p><a href="evaluation/H_full/epoch100/audit.json">完整统计与核验</a> · <a href="evaluation/H_full/epoch100/video_decode_check.json">300视频解码核验</a> · <a href="runs/H_full/seed_42/extend100/checkpoints/epoch_100.pt">100轮checkpoint</a> · <a href="runs/H_full/seed_42/extend100/history.json">100轮训练记录</a> · <a href="H_FULL_100_EXECUTION.md">续训记录</a> · <a href="http://127.0.0.1:8766/">统一进度看板</a></p></section>
<!-- H_FULL_100_END -->'''
    target=EXP/'max_coverage_report.html';base=target.read_text()
    if '<!-- H_FULL_100_BEGIN -->' in base:
        base=re.sub(r'<!-- H_FULL_100_BEGIN -->.*?<!-- H_FULL_100_END -->',section,base,flags=re.S)
    else:base=base.replace('</header>','</header>'+section,1)
    assert base.count('id="h-full-100"')==1
    target.write_text(base)
    (EXP/'H_FULL_100_REPORT.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>H_full 100 epoch复测</title><style>body{font:18px system-ui;max-width:1200px;margin:40px auto;padding:20px;color:#173447;background:#f5f9fc}table{border-collapse:collapse;background:white;width:100%}td,th{padding:12px;border:1px solid #ccd6df}.table-wrap{overflow:auto}p{line-height:1.7}</style>'+section+'</html>')

if __name__=='__main__':build()
