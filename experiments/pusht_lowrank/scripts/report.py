"""All four methods and paired initial-state intervals; no favorable-result selection."""
import math
from collections import Counter
from pathlib import Path
import numpy as np
from .common import EXP, GROUPS, CONDITIONS, BATCH_SIZE, STEPS, WARMUP_STEPS, read_json, write_json, run_dir, sha256

def wilson(successes,n=100):
    z=1.959963984540054
    p=successes/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [100*(center-radius),100*(center+radius)]

def paired_statistics(success,coverage):
    """Arrays are method x initial-state x condition, with a common bootstrap."""
    assert success.shape==coverage.shape==(4,100,3)
    draws=np.random.default_rng(42).integers(0,100,(10000,100))
    # Same sampled initial-state indices apply to every method and condition.
    boot_sr=success[:,draws,:].mean(2)*100
    boot_cov=coverage[:,draws,:].mean(2)
    sr=success.mean(1)*100
    cv=coverage.mean(1)
    coefficients={'B-A':[-1,1,0,0],'C-A':[-1,0,1,0],
                  'D-B':[0,-1,0,1],'D-C':[0,0,-1,1],
                  '(D-B)-(C-A)':[1,-1,-1,1],
                  'D-A':[-1,0,0,1]}
    differences={}
    for name,coeff in coefficients.items():
        point=np.einsum('m,mc->c',coeff,sr)
        boot=np.einsum('m,mbc->bc',coeff,boot_sr)
        cov_point=np.einsum('m,mc->c',coeff,cv)
        cov_boot=np.einsum('m,mbc->bc',coeff,boot_cov)
        differences[name]={c:{'success_difference_pp':float(point[i]),
                             'success_ci95_pp':np.quantile(boot[:,i],[.025,.975]).tolist(),
                             'coverage_difference':float(cov_point[i]),
                             'coverage_ci95':np.quantile(cov_boot[:,i],[.025,.975]).tolist()}
                           for i,c in enumerate(CONDITIONS)}
        differences[name]['ood']={'success_difference_pp':float(point[1:].mean()),
                                 'success_ci95_pp':np.quantile(boot[:,1:].mean(1),[.025,.975]).tolist()}
    return sr,cv,boot_sr,boot_cov,differences

def report():
    success=np.empty((4,100,3))
    coverage=np.empty_like(success)
    artifacts={}
    rows_by_group={}
    for m,group in enumerate(GROUPS):
        ev=EXP/'evaluation'/group
        assert read_json(ev/'acceptance.json')['complete']
        assert read_json(EXP/'analysis'/group/'summary.json')['complete']
        episodes=read_json(ev/'episodes.json')
        indexed={(r['initial_seed'],r['condition']):r for r in episodes}
        assert len(episodes)==len(indexed)==300
        for j,seed in enumerate(range(200000,200100)):
            for k,condition in enumerate(CONDITIONS):
                row=indexed[seed,condition]
                success[m,j,k]=row['success_reach']
                coverage[m,j,k]=row['max_coverage']
        rows_by_group[group]=episodes
        artifacts[group]={'checkpoint':read_json(run_dir(group)/'selection.json'),
                          'evaluation_sha256':sha256(ev/'episodes.json'),
                          'analysis_sha256':sha256(EXP/'analysis'/group/'summary.json')}
    sr,cv,boot_sr,boot_cov,differences=paired_statistics(success,coverage)
    metrics={}
    text=['# 低秩视觉策略四组实验结果','',
          f'训练 seed=42；batch size={BATCH_SIZE}（尾批 32）；100 epoch / {STEPS:,} updates；FP32；共同 RMS 归一化；学习率 1e-4→1e-5 余弦衰减；只使用 epoch-100 last。',
          '用户在 batch 8 开发训练期间要求测试 batch 64 的速度；四组同条件吞吐测试均提升超过 3 倍，因此本版本采用物理 batch 64，并统一从公共未训练初始化重启。旧 batch 8 断点和日志另行归档，不混入本表。',
          '原生 512×512 canvas 背景绘制，保留全部 196 个 tokens；本表不能直接与历史像素替换评测作差。',
          'A 为全通道，B 为 rank=128 瓶颈，C 为全通道加一致性，D 为 rank=128 加一致性；四组均端到端微调 DINOv3。',
          f'C/D 固定 σ=0.05、ρ=0.5，一致性系数在前 {WARMUP_STEPS:,} updates（5 epoch）线性增加至 0.1。辅助路径使用零 VAE latent、禁用 ACT dropout，并复用本批次视觉编码；推理时无噪声。训练仅使用原始 RGB 和推动器二维位置，无分割、背景替换或额外状态监督。',
          '所有组加载公共未训练 ACT 初始化和相同 DINOv3 预训练权重；B/D 只对随机投影 W0 做截断 SVD，初始映射不与 A/C 完全等价。具体参数量及初始化差异见 [初始化清单](configs/initialization.json)。',
          '这 100 个初态来自已有开发评测，不是从未使用过的独立最终测试集；背景条件对本轮训练未见，但调色板与任务设置已有开发历史。',
          '','| 方法 | 条件 | 成功率 %（Wilson 95% CI） | 平均最大覆盖率（bootstrap 95% CI） |',
          '| --- | --- | --- | --- |']
    for m,group in enumerate(GROUPS):
        metrics[group]={}
        for k,condition in enumerate(CONDITIONS):
            ci=wilson(int(success[m,:,k].sum()))
            cov_ci=np.quantile(boot_cov[m,:,k],[.025,.975]).tolist()
            metrics[group][condition]={'success_rate_percent':float(sr[m,k]),'success_ci95_percent':ci,
                                      'mean_max_coverage':float(cv[m,k]),'coverage_ci95':cov_ci}
            text.append(f'| {group} | {condition} | {sr[m,k]:.1f} [{ci[0]:.1f}, {ci[1]:.1f}] | {cv[m,k]:.4f} [{cov_ci[0]:.4f}, {cov_ci[1]:.4f}] |')
        metrics[group]['ood_success_percent']=float(sr[m,1:].mean())
        metrics[group]['termination_reasons']=dict(Counter(r['termination_reason'] for r in rows_by_group[group]))
        metrics[group]['execution_failures']=sum(not r['valid_run'] for r in rows_by_group[group])
        metrics[group]['practical_followup_threshold']=bool(sr[m,1:].mean()-sr[0,1:].mean()>=5 and sr[m,0]-sr[0,0]>=-3) if m else None
    text+=['','| 方法 | 平均 OOD 成功率 % | 未成功 / 300 次 | 策略输出或执行异常数 |',
           '| --- | --- | --- | --- |']
    for m,group in enumerate(GROUPS):
        failed=300-int(success[m].sum())
        text.append(f'| {group} | {metrics[group]["ood_success_percent"]:.1f} | {failed} / 300 | {metrics[group]["execution_failures"]} |')
    text+=['','平均 OOD 为 color_native 与 texture_native 成功率的算术平均。正常超时记入未成功次数；非有限动作等异常也保留在分母，基础设施中断另留记录并仅重跑相同初态与条件。']
    text+=['','## 配对差值','',
           '同一初态在所有方法和三个条件中共同重采样 10,000 次，seed=42。成功率差为百分点。',
           '','| 比较 | original | color_native | texture_native | 平均 OOD |','| --- | --- | --- | --- | --- |']
    for name,values in differences.items():
        cells=[]
        for condition in [*CONDITIONS,'ood']:
            r=values[condition]
            a,b=r['success_ci95_pp']
            cells.append(f'{r["success_difference_pp"]:+.1f} [{a:+.1f}, {b:+.1f}]')
        text.append('| '+name+' | '+' | '.join(cells)+' |')
    text+=['','区间仅反映本次训练在评测初态上的波动，不代表训练种子不确定性；区间跨 0 时证据尚不充分。未作多重比较校正。',
           '','## 训练代价与离线诊断','',
           '| 方法 | 更新计算小时 | 含验证的轮次墙钟小时 | 峰值分配显存 GiB | 验证 MAE 像素 | 打乱 tokens 后 MAE | F / H effective rank |',
           '| --- | --- | --- | --- | --- | --- | --- |']
    for group in GROUPS:
        history=read_json(run_dir(group)/'history.json')
        assert len(history)==100 and history[-1]['step']==STEPS
        a=read_json(EXP/'analysis'/group/'summary.json')
        compute=sum(r['train_seconds'] for r in history)/3600
        wall=sum(r['segment_wall_seconds'] for r in history)/3600
        peak=max(r['peak_cuda_bytes'] for r in history)/2**30
        text.append(f'| {group} | {compute:.2f} | {wall:.2f} | {peak:.2f} | {a["validation"]["mae_pixels"]:.3f} | {a["shuffled_validation"]["mae_pixels"]:.3f} | {a["raw_effective_rank"]} / {a["projected_effective_rank"]} |')
    text+=['','四卡与既有任务共享，实测耗时受共享负载影响；C/D 计算量不与 A/B 相同。',
           'B/D 的 H 低秩由结构规定，不能作为成功证据；小噪声稳定性不等同于背景泛化。',
           '','| 方法 | 小噪声一致性（四 seed 均值） | color / texture 动作变化像素 | 物块微扰动作响应像素 |',
           '| --- | --- | --- | --- |']
    for group in GROUPS:
        a=read_json(EXP/'analysis'/group/'summary.json')
        sensitivity=np.mean([r['normalized_consistency'] for r in a['noise_sensitivity']])
        bg=a['background_action_change_pixels']
        text.append(f'| {group} | {sensitivity:.6g} | {bg["color_native"]:.4f} / {bg["texture_native"]:.4f} | {a["state_response_action_change_pixels"]:.4f} |')
    text+=['','物块响应仅检查是否完全不响应，不以动作变化较大作为更好；全部 tokens 的特征变化在 analysis 中保存。',
           '','## 后续验证门槛','']
    for group in list(GROUPS)[1:]:
        met=metrics[group]['practical_followup_threshold']
        text.append(f'- {group}：{"达到" if met else "未达到"}平均 OOD 提升 ≥5 pp 且 original 下降不超过 3 pp 的点估计门槛。')
        comparison={'B_lowrank':'B-A','C_consistency':'C-A','D_lowrank_consistency':'D-A'}[group]
        lo,hi=differences[comparison]['ood']['success_ci95_pp']
        if lo <= 0 <= hi:
            text.append(f'  {comparison} 的平均 OOD 配对区间跨 0，提升方向的证据尚不充分。')
    text+=['','该门槛只用于决定后续投入，不是显著性或等效性结论。单 seed 不能替代 seeds 43、44 的完整验证。',
           '','## 失败案例','']
    for group in GROUPS:
        for condition in CONDITIONS:
            failed=[r for r in rows_by_group[group] if r['condition']==condition and not r['success_reach']]
            if failed:
                r=sorted(failed,key=lambda x:x['initial_seed'])[0]
                path=Path(r['video_path']).relative_to(EXP)
                text.append(f'- {group} / {condition}：固定选择首个失败初态 {r["initial_seed"]}，原因 {r["termination_reason"]}，[视频]({path})。')
    text+=['','全部动作、覆盖率、终止记录和视频保存在 evaluation；全部诊断明细保存在 analysis。策略失败均保留在分母中。','']
    result={'complete':False,'metrics':metrics,'paired_differences':differences,'artifacts':artifacts,
               'report_source_sha256':sha256(__file__),
               'analysis_config_sha256':sha256(EXP/'configs/analysis.json')}
    # Publish the final completion marker only after figures and full artifact audit.
    write_json(EXP/'results.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for group in GROUPS:
        h=read_json(run_dir(group)/'history.json')
        for ax,key,label in zip(axes,['l1','validation_mae_pixels','consistency'],['Train L1','Validation MAE (pixels)','Consistency loss']):
            ax.plot([r['epoch'] for r in h],[r[key] for r in h],label=group)
            ax.set(xlabel='Epoch',ylabel=label)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(EXP/'analysis/training_curves.png',dpi=180)
    fig.savefig(EXP/'analysis/training_curves.pdf')
    plt.close(fig)
    temporary=EXP/'REPORT.md.tmp'
    temporary.write_text('\n'.join(text))
    temporary.replace(EXP/'REPORT.md')
    from .audit import audit_final
    audited=audit_final()
    if not audited['complete']:
        raise RuntimeError(f'Incomplete experiment artifacts: {audited}')
    result['complete']=True
    result['completion_audit_sha256']=sha256(EXP/'completion_audit.json')
    write_json(EXP/'results.json',result)

if __name__=='__main__':
    report()
