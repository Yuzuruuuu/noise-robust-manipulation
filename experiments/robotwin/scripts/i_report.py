"""Generate Markdown, standalone HTML and figures only after the I/H/B paired audit."""
import argparse
import base64
import html
import json
import shutil
from pathlib import Path
import numpy as np
from .i_statistics import paired_statistics
from .io_utils import sha256,write_json


def generate(root):
    root=Path(root);read=lambda p:json.loads(p.read_text())
    paired=read(root/'reports/IHB_paired_audit.json');train=read(root/'reports/training_final_audit.json')
    supervisor=read(root/'reports/evaluation_supervisor.json');training=read(root/'reports/training_supervisor.json')
    assert paired['status']==train['status']=='passed' and supervisor['status']==training['status']=='completed'
    assert paired['paired_rollouts_each']==180 and train['epochs']==50 and train['steps']==42300
    assert sha256(root/'checkpoints/final.pt')==train['checkpoint_sha256']==paired['checkpoint_sha256']['I']
    for name,pin in paired['audits_sha256'].items():assert sha256(Path(name))==pin
    ids=[r['condition'] for r in paired['comparison']]
    stats=paired_statistics(paired['values'],ids)
    for key,value in stats.items():assert paired[key]==value,key
    run=root/'runs/I_seed42'
    epochs=[json.loads(line) for line in (run/'epochs.jsonl').read_text().splitlines()]
    updates=[json.loads(line) for line in (run/'updates.jsonl').read_text().splitlines()]
    assert [e['epoch'] for e in epochs]==list(range(1,51))
    assert all(e['samples']==54132 and e['augmented_samples']==18044 and e['bbox_valid_views']>0 for e in epochs)
    zero=[u for u in updates if 'zero_latent_bbox_loss' in u]
    assert [u['epoch'] for u in zero]==list(range(1,51))
    gradients=[u for u in updates if 'gradient_bbox_ACT' in u or any(k.startswith('gradient_bbox_') for k in u)]
    assert gradients
    final=root/'reports/final_report';final.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
    x=[e['epoch'] for e in epochs]
    for key,label in [('loss','Total'),('l1_loss','Action L1'),('kld_loss','ACT KL'),('bbox_loss','BBox raw'),('bbox_weighted_loss','BBox x0.1')]:
        axes[0,0].plot(x,[e[key] for e in epochs],label=label)
    axes[0,0].set_yscale('log');axes[0,0].set_title('Training losses');axes[0,0].legend()
    for camera in ('head','left','right'):
        axes[0,1].plot(x,[e[f'bbox_{camera}_mae'] for e in epochs],label=camera+' posterior')
        axes[0,1].plot([u['epoch'] for u in zero],[u[f'zero_latent_{camera}_mae'] for u in zero],linestyle='--',label=camera+' zero latent')
    axes[0,1].set_title('Normalized box MAE (zero latent: first training batch)');axes[0,1].legend(fontsize=8)
    for key in sorted(k for k in gradients[0] if k.startswith('gradient_bbox_')):
        axes[1,0].plot([u['step'] for u in gradients],[u[key] for u in gradients],label=key.removeprefix('gradient_bbox_'))
    axes[1,0].set_yscale('log');axes[1,0].set_title('BBox-only gradients to shared modules');axes[1,0].set_xlabel('Update');axes[1,0].legend()
    rows=paired['comparison'];positions=np.arange(9)
    for offset,method,color in [(-.26,'B','#78909c'),(0,'H','#1976d2'),(.26,'I','#00897b')]:
        rates=np.array([r[method]['rate'] for r in rows]);bounds=np.array([r[method]['wilson_95'] for r in rows])
        axes[1,1].bar(positions+offset,100*rates,.25,label=method,color=color)
        axes[1,1].errorbar(positions+offset,100*rates,yerr=100*np.maximum(0,np.array([rates-bounds[:,0],bounds[:,1]-rates])),fmt='none',color='black',capsize=2)
    axes[1,1].set_xticks(positions,['Clean','Gauss1','Gauss2','Shot1','Shot2','Blur1','Blur2','Dirt1','Dirt2'],rotation=45,ha='right')
    axes[1,1].set_ylim(0,105);axes[1,1].set_title('Success rate (%) / Wilson 95%');axes[1,1].legend()
    for ax in axes.flat:ax.grid(alpha=.15)
    for ax in axes[0]:ax.set_xlabel('Epoch')
    for suffix in ('png','svg'):fig.savefig(final/f'curves.{suffix}',dpi=180)
    plt.close(fig)
    pct=lambda v:f'{100*v:.2f}%'
    ci=lambda v:f'[{v[0]:.2f}, {v[1]:.2f}]'
    macro=paired['noise_macro'];difference=macro['I_minus_H'];bounds=difference['paired_95_pp']
    conclusion=('区间完全高于0，当前场景样本支持正向收益。' if bounds[0]>0 else
        '区间完全低于0，当前场景样本显示负向影响。' if bounds[1]<0 else '区间包含0，当前场景样本不足以确认收益。')
    labels=read(root/'data/labels_v1/manifest.json');preflight=read(root/'reports/preflight_batch64_v1/admission.json')
    assert preflight['status']=='passed'
    collection=read(root/'reports/collection_status.json')
    collection_seconds=max(w['updated_unix'] for w in collection['workers'])-min(w['start_unix'] for w in collection['workers'])
    metrics={'collection_wall_seconds':collection_seconds,'training_epoch_seconds':sum(e['wall_seconds'] for e in epochs),
        'evaluation_seconds':supervisor['finished_unix']-supervisor['started_unix'],
        'peak_cuda_allocated_gib':max(u['peak_cuda_allocated_gib'] for u in updates),
        'training_device':training['execution_device'],'evaluation_devices':supervisor['execution_devices']}
    # Supervisor elapsed includes waiting: use actual coordinator timestamps for evaluation wall time.
    evaluation=read(root/'evaluation_20/status.json');metrics['evaluation_seconds']=evaluation['updated_unix']-evaluation['started_unix']
    text=['# I：低秩增强与杯子框监督实验报告','',
        f"八噪声宏平均：I {pct(macro['I'])}，H {pct(macro['H'])}，B {pct(macro['B'])}。",
        f"主比较 I−H：{difference['pp']:+.2f} pp，配对场景bootstrap 95% CI {ci(bounds)} pp。{conclusion}",
        f"次比较 I−B：{macro['I_minus_B']['pp']:+.2f} pp，95% CI {ci(macro['I_minus_B']['paired_95_pp'])} pp。",
        '完整50轮、42,300次更新、最终checkpoint加载与GT隔离、180个新I回合及B/H/I配对审计均通过。', '',
        '| 条件 | I成功/20 | I Wilson95% | H成功/20 | H Wilson95% | B成功/20 | B Wilson95% | I−H pp [95% CI] | I−B pp [95% CI] |',
        '|---|---:|---|---:|---|---:|---|---|---|']
    for row in rows:
        cells=[row['condition']]
        for m in ('I','H','B'):cells.extend([str(row[m]['successes']),ci([100*v for v in row[m]['wilson_95']])+'%'])
        for m in ('H','B'):
            d=row['I_minus_'+m];cells.append(f"{d['pp']:+.2f} {ci(d['paired_95_pp'])}")
        text.append('| '+' | '.join(cells)+' |')
    text+=['','## 数据、训练与推理','',
        '- 原200条专家示范、36,088帧；逐轨迹回放生成的完整HDF5与旧数据哈希相同。杯子actor分割来自与RGB同次相机更新，mask最近邻到224，半开边界归一化可见框；不预测被遮挡的完整框或三维姿态。',
        f"- 三相机有效框数量：{labels['valid_per_camera']}；面积≤4像素数量：{labels['tiny_visible_area_le4_per_camera']}；边缘截断数量：{labels['edge_truncated_per_camera']}。无效视角不回归零占位框。",
        '- H/I共用同一18,044组固定增强；每轮54,132组，原图:增强=2:1，无放回。框对应当前干净源帧，不随噪声改变。50轮原图曝光1,804,400、增强曝光902,200。',
        '- DINOv3 ViT-S/16全量微调、rank128线性瓶颈、ACT chunk8。第0动作query接512→256→12框头，masked SmoothL1 beta=.05，所有有效视角联合平均后乘.1；总损失Action L1+10KL+.1BBox。',
        '- 服务器单卡物理/全局batch64、FP32、TF32关闭，无梯度累积、无验证、无early stopping；只评估epoch50 final。独立真实batch64预检通过，正式训练重新初始化；state dropout不适用。',
        '- 推理只使用三路RGB与14维机器人state，不读取bbox/mask/物体pose/actor ID。不存在标签路径时仍能推理；执行/跳过框头的动作逐元素一致。',
        '- 框训练使用ACT posterior，零latent曲线为每轮首个训练batch的无action诊断，不是验证集或测试集，不用于选模。', '',
        '## 配对与结论边界','',
        f"- 九条件宏平均：I {pct(paired['all_conditions_macro']['I'])}，H {pct(paired['all_conditions_macro']['H'])}，B {pct(paired['all_conditions_macro']['B'])}。clean结果见表。",
        '- 同20个冻结初态seed200000–200019、9条件、chunk8、最多500动作。按场景联合重采样三模型全部条件10,000次/seed42；策略失败计入分母，基础设施失败留档并重跑同条件。',
        '- I/H的346个公共初始化张量完全一致，数据、增强、预算一致。相对历史B的低秩下投影仍有1/49,152元素相差1.1641532182693481e-10（1个FP32 ULP）；H/I采用确定性算法，B历史执行设置差异保留。',
        '- H/I各42,300更新，B为28,200更新，均50轮；I−B是组合方案在相同epoch下的比较，不能将更新数影响归因于框监督。',
        '- 单训练seed，场景bootstrap不覆盖训练随机性；这是已见噪声分布的新场景鲁棒性，不是未见噪声OOD。二维可见框与辅助损失不能证明完整三维几何或动作性能。',
        f"- I/H、I/B初始RGB非逐像素一致记录共{len(paired['initial_rgb_mismatches'])}项（每对分别记录），详见审计；同冻结物理初态不保证渲染像素逐位相同。",
        f"- 策略失败：{paired['policy_failures']}；基础设施异常attempt：{paired['infrastructure_attempts']}。",'',
        '## 资源与可追溯证据','',
        f"- 同步回放墙钟{metrics['collection_wall_seconds']/60:.1f}分钟；训练epoch合计{metrics['training_epoch_seconds']/3600:.2f}小时；180回合评测{metrics['evaluation_seconds']/60:.1f}分钟；训练峰值allocated显存{metrics['peak_cuda_allocated_gib']:.2f}GiB。",
        f"- 训练物理GPU/UUID：`{metrics['training_device']}`；评测资源：`{metrics['evaluation_devices']}`。",
        f"- I final SHA256：`{paired['checkpoint_sha256']['I']}`",
        f"- H final SHA256：`{paired['checkpoint_sha256']['H']}`",
        f"- B final SHA256：`{paired['checkpoint_sha256']['B']}`",
        f"- 标签manifest SHA256：`{train['fingerprint']['label_manifest_sha256']}`",
        f"- 增强manifest SHA256：`{train['fingerprint']['augmentation_manifest_sha256']}`",'',
        '![训练、诊断与逐条件结果](curves.png)','',
        '- [配对审计与逐文件hash](../IHB_paired_audit.json) · [I回合审计](../I180_audit.json) · [训练最终审计](../training_final_audit.json) · [真实batch64预检](../preflight_batch64_v1/admission.json)', '']
    samples=final/'samples';samples.mkdir(exist_ok=True)
    for index in (0,100,199):
        source=root/f'data/labels_v1/overlays/episode_{index:04d}.png';target=samples/source.name
        shutil.copy2(source,target);text += [f'![轨迹{index}：首中末、三视角可见框](samples/{target.name})','']
    markdown='\n'.join(text)+'\n';(final/'I_REPORT.md').write_text(markdown)
    # Standalone shareable HTML retains the full report, tables and embedded figures.
    body=[];in_table=False
    for line in text:
        if line.startswith('|'):
            if set(line.replace('|','').replace(':','').replace('-','').strip())==set():continue
            if not in_table:body.append('<table>');in_table=True
            body.append('<tr>'+''.join('<td>'+html.escape(c.strip())+'</td>' for c in line.strip('|').split('|'))+'</tr>');continue
        if in_table:body.append('</table>');in_table=False
        if line.startswith('!['):
            caption,relative=line[2:].split('](',1);path=final/relative[:-1]
            body.append('<figure><img src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'"><figcaption>'+html.escape(caption)+'</figcaption></figure>')
        elif line.startswith('# '):body.append('<h1>'+html.escape(line[2:])+'</h1>')
        elif line.startswith('## '):body.append('<h2>'+html.escape(line[3:])+'</h2>')
        elif line:body.append('<p>'+html.escape(line)+'</p>')
    if in_table:body.append('</table>')
    (final/'index.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>I 实验报告</title><style>body{max-width:1400px;margin:40px auto;padding:24px;font:18px/1.7 system-ui;color:#19364a;background:#fafcfd}table{border-collapse:collapse;width:100%;font-size:15px}td{border:1px solid #cedce5;padding:8px}tr:first-child{background:#e5f0f4;font-weight:bold}img{max-width:100%}p{overflow-wrap:anywhere}figure{margin:30px 0}</style><main>'+''.join(body)+'</main></html>')
    write_json(final/'report_manifest.json',{'status':'generated_requires_visual_review','paired_audit_sha256':sha256(root/'reports/IHB_paired_audit.json'),
        'generator_sha256':sha256(Path(__file__)),'statistics_code_sha256':sha256(Path(__file__).with_name('i_statistics.py')),'resources':metrics,'files':{str(p.relative_to(final)):sha256(p) for p in final.rglob('*') if p.is_file() and p.name!='report_manifest.json'}})
    return final

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();print(generate(a.root))
