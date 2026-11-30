"""Publish H results only after complete training and 180-pair evidence audits."""
import argparse
import base64
import html
import json
import re
import shutil
from pathlib import Path
import numpy as np
from .h_statistics import paired_statistics
from .io_utils import sha256,write_json
from .protocol import EXP


def generate(root):
    root=Path(root); read=lambda p:json.loads(p.read_text())
    result=read(root/'H20_audit.json'); training=read(root/'training_final_audit.json')
    job=read(root/'evaluation_job_status.json')
    assert result['status']==training['status']=='passed' and training['final']
    assert job['status']=='completed' and job['exit_code']==0
    assert result['H_rollouts']==result['B_paired_rollouts']==180 and result['complete_denominator']
    assert result['checkpoint_sha256']==training['sha256']==sha256(EXP/'checkpoints/h_lowrank_augmentation_20_v1/final.pt')
    ids=[r['condition'] for r in result['comparison']]
    computed=paired_statistics(result['values']['H'],result['values']['B'],ids)
    for key,value in computed.items(): assert result[key]==value,key
    data=read(EXP/'data/h_lowrank_augmentation_v1/manifest.json')
    assert sha256(EXP/'data/h_lowrank_augmentation_v1/manifest.json')==training['fingerprint']['augmentation_manifest_sha256']
    run=EXP/'runs/h_lowrank_augmentation_20_v1'
    epochs=[json.loads(line) for line in (run/'epochs.jsonl').read_text().splitlines()]
    assert [r['epoch'] for r in epochs]==list(range(1,51))
    assert all(r['samples']==54132 and r['augmented_samples']==18044 for r in epochs)
    final=root/'final_report';final.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for key,label in [('loss','Total loss'),('l1_loss','Action L1'),('kld_loss','ACT KL')]:
        axes[0].plot([r['epoch'] for r in epochs],[r[key] for r in epochs],label=label)
    axes[0].set_yscale('log');axes[0].set_xlabel('Epoch');axes[0].set_ylabel('Training loss');axes[0].legend();axes[0].grid(alpha=.2)
    x=np.arange(9); rows=result['comparison']
    for offset,method,color in [(-.18,'B','#71839b'),(.18,'H','#176fbb')]:
        rates=np.array([r[method+'_successes']/20 for r in rows]); bounds=np.array([r[method+'_wilson_95'] for r in rows])
        axes[1].bar(x+offset,rates*100,.36,label=method,color=color)
        axes[1].errorbar(x+offset,rates*100,yerr=np.array([rates-bounds[:,0],bounds[:,1]-rates])*100,fmt='none',color='black',capsize=2)
    axes[1].set_xticks(x,['Clean','Gauss L1','Gauss L2','Shot L1','Shot L2','Blur L1','Blur L2','Dirt L1','Dirt L2'],rotation=45,ha='right')
    axes[1].set_ylim(0,105);axes[1].set_ylabel('Success rate (%) / Wilson 95% CI');axes[1].legend()
    for suffix in ('png','svg'):fig.savefig(final/f'curves.{suffix}',dpi=180)
    plt.close(fig)
    macro=result['noise_macro']; all_macro=result['all_conditions_macro']; clean=rows[0]
    pct=lambda x:f'{100*x:.2f}%'
    ci=lambda xs:f'[{xs[0]:.2f}, {xs[1]:.2f}]'
    text=[ '# H：低秩模型 + 离线噪声增强实验报告', '',
        f"八噪声宏平均：H {pct(macro['H'])}，B {pct(macro['B'])}；H−B {macro['H_minus_B_pp']:+.2f} pp，配对场景 bootstrap 95% CI {ci(macro['paired_95_pp'])} pp。",
        f"Clean：H {clean['H_successes']}/20，B {clean['B_successes']}/20。九条件平均：H {pct(all_macro['H'])}，B {pct(all_macro['B'])}。", '',
        '50轮、42,300次更新和180个全新闭环回合已完成并审计。性能是否提高与实验是否完成分别判断。', '',
        '主指标点估计提高，但95%区间跨零，尚不能确认稳定提升。中度高斯噪声下降35个百分点，中度模糊和污渍分别提高30和25个百分点；逐条件区间未做多重比较校正，仅作探索性描述。', '',
        '| 条件 | H 成功数/20 | H Wilson95% | B 成功数/20 | B Wilson95% | H−B pp | 配对95% CI pp |',
        '|---|---:|---|---:|---|---:|---|' ]
    for r in rows:
        text.append(f"| {r['condition']} | {r['H_successes']} | {ci([v*100 for v in r['H_wilson_95']])}% | {r['B_successes']} | {ci([v*100 for v in r['B_wilson_95']])}% | {r['H_minus_B_pp']:+.2f} | {ci(r['paired_95_pp'])} |")
    supervisor=read(root/'training_status.json')
    train_seconds=supervisor['finished_unix']-supervisor['started_unix']
    text+=['', '## 协议与资源', '',
        '- DINOv3 ViT-S/16全量微调、rank128线性瓶颈、ACT chunk8；FP32、TF32关闭、物理/全局batch64、无梯度累积。无验证集、无early stopping，仅epoch50 final评测；state dropout不适用。',
        '- 原始200条示范/36,088帧，增加18,044组三相机噪声图像，合计54,132。每轮随机无放回、clean:噪声=2:1；全部50轮曝光精确核验。',
        f"- clean曝光 {training['clean_exposures']:,} 次，增强曝光 {training['augmentation_exposures']:,} 次。H更新42,300次，B更新28,200次；这是相同epoch实验，更新预算增加50%。",
        f"- 正式训练墙钟 {train_seconds/3600:.2f} 小时；训练epoch时间合计 {training['epoch_seconds']/3600:.2f} 小时；峰值allocated显存 {training['peak_cuda_allocated_gib']:.2f} GiB。",
        f"- 离线生成 {data['generation_seconds']:.2f} 秒，占用 {data['bytes']/2**30:.3f} GiB；全量像素重放、标签/padding和源缓存哈希审计通过。",
        '- 原本地缓存不完整，完整B缓存复制到独立h_source_cache_v1，原data/cache保持不变；统计量直接复用B。',
        '- 本地GPU0/RTX5090训练；评测在B原服务器独立目录运行，真实GPU与驱动见environment_audit_final.json及evaluation_job_status.json。', '',
        '## 结论边界与执行差异', '',
        '- 测试场景200000–200019、clean和四类轻/中噪声，共9×20回合；B取相同180个存档回合，不与其900回合总体值混作配对。',
        '- Wilson95%逐条件报告；配对bootstrap按20个场景共同重采样两模型及全部条件，10,000次、seed42。只有单个训练seed，区间不覆盖训练随机性。',
        '- 这是“已见扰动分布下的新场景鲁棒性”，不宣称训练未见噪声OOD；没有全通道+增强消融，不能据此证明低秩与增强协同。',
        '- 初始模型从同一预训练构建，与本机B逐张量一致。相对历史B，345/346张量hash一致；低秩down的49,152个元素中1个差1.1641532182693481e-10（一个FP32 ULP）。',
        '- 前两次GPU恢复重放未通过，失败证据保留。H增加确定性算法与CUBLAS_WORKSPACE_CONFIG=:4096:8，第三次模型/优化器更新及下一epoch采样顺序逐位重放通过；这一执行设置差异已披露。',
        f"- 同初态的初始RGB有 {len(result['initial_rgb_mismatches'])}/180 对非逐像素一致，逐对差值保存在H20_audit.json；同seed不等于图像完全一致。",
        f"- 策略invalid_action仍计入分母：{result['policy_failures_in_denominator']}；基础设施错误attempt保留并重跑同条件：{result['infrastructure_error_attempts']}。", '',
        '## 图像与审计文件', '', '![训练曲线与逐条件结果](curves.png)', '',
        f"- H final SHA256：`{training['sha256']}`",f"- B final SHA256：`{result['B_checkpoint_sha256']}`",
        f"- 增强manifest SHA256：`{training['fingerprint']['augmentation_manifest_sha256']}`",
        '- [最终训练审计](../training_final_audit.json) · [180对结果与执行审计](../H20_audit.json) · [生成和全量重放](../data_audit.json)',
        '- [训练执行记录](../../../H_EXECUTION.md)；全量回合目录在原服务器H/evaluation_20，逐文件hash和远端路径见H20_audit.json。', '' ]
    samples=final/'samples';samples.mkdir(exist_ok=True)
    for path in sorted((EXP/'data/h_lowrank_augmentation_v1').glob('*.png')):
        shutil.copy2(path,samples/path.name)
        text += [f'![{path.stem}：左clean/右增强](samples/{path.name})','']
    (final/'H_REPORT.md').write_text('\n'.join(text)+'\n')
    def embed(path):return 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()
    # Standalone HTML, including the complete prose/table and all exported figures.
    def inline(value):
        parts=[]; end=0
        for match in re.finditer(r'\[([^\]]+)\]\(([^)]+)\)|`([^`]+)`',value):
            parts.append(html.escape(value[end:match.start()]))
            if match.group(3) is not None:
                parts.append('<code>'+html.escape(match.group(3))+'</code>')
            else:
                parts.append('<a href="'+html.escape(match.group(2),quote=True)+'">'+html.escape(match.group(1))+'</a>')
            end=match.end()
        parts.append(html.escape(value[end:]));return ''.join(parts)
    body=[];table=False
    for line in text:
        if line.startswith('|'):
            if line.startswith('|---'):continue
            if not table:body.append('<div class="table-wrap"><table>');table=True
            body.append('<tr>'+''.join('<td>'+html.escape(c.strip())+'</td>' for c in line.strip('|').split('|'))+'</tr>');continue
        if table:body.append('</table></div>');table=False
        if line.startswith('!['):
            path=final/line.split('](')[1].rstrip(')');caption=html.escape(line[2:].split("]")[0]);body.append(f'<figure><img alt="{caption}" src="{embed(path)}"><figcaption>{caption}</figcaption></figure>')
        elif line.startswith('# '):body.append('<h1>'+html.escape(line[2:])+'</h1>')
        elif line.startswith('## '):body.append('<h2>'+html.escape(line[3:])+'</h2>')
        elif line:body.append('<p>'+inline(line)+'</p>')
    (final/'H_REPORT.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>H 实验报告</title><style>body{max-width:1180px;margin:40px auto;padding:0 24px;font:18px/1.7 system-ui;color:#17283b;background:#f7fafc}h1{font-size:32px}.table-wrap{overflow-x:auto}a{color:#176fbb}code{font-size:.85em}table{border-collapse:collapse;width:100%;font-size:15px;background:white}td{border:1px solid #d5dfe8;padding:8px}img{max-width:100%;height:auto;display:block;margin:24px auto}p{overflow-wrap:anywhere}</style>'+''.join(body)+'</html>')
    inputs=[root/'H20_audit.json',root/'training_final_audit.json',root/'training_status.json',root/'evaluation_job_status.json',
            root/'data_audit.json',run/'epochs.jsonl',EXP/'data/h_lowrank_augmentation_v1/manifest.json']
    write_json(final/'report_provenance.json',{'status':'generated_pending_visual_review','input_sha256':{str(p):sha256(p) for p in inputs},
        'artifacts_sha256':{p.name:sha256(p) for p in final.glob('*') if p.is_file() and p.name!='report_provenance.json'}})
    return final

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();print(generate(a.root))
