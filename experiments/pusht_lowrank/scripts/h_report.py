"""Generate H reports only after the complete artifact audit passes."""
import argparse
import html
import re
from .common import EXP
from .h_audit import audit


def markdown_html(text):
    rendered=[];in_table=False
    for line in text.splitlines():
        if line.startswith('|'):
            if not in_table:
                rendered.append('<div class="table-wrap"><table>');in_table=True;header=True
            cells=[c.strip() for c in line.strip('|').split('|')]
            if all(re.fullmatch(r'[-:]+',c) for c in cells):continue
            tag='th' if header else 'td'
            rendered.append('<tr>'+''.join(f'<{tag}>{html.escape(c)}</{tag}>' for c in cells)+'</tr>')
            header=False
            continue
        if in_table:rendered.append('</table></div>');in_table=False
        if not line:continue
        if line.startswith('#'):
            n=len(line)-len(line.lstrip('#'));rendered.append(f'<h{n}>{html.escape(line[n:].strip())}</h{n}>')
        else:
            escaped=html.escape(line)
            rendered.append('<p>'+re.sub(r'`([^`]+)`',r'<code>\1</code>',escaped)+'</p>')
    if in_table:rendered.append('</table></div>')
    return ''.join(rendered)


def report(*, spatial=False):
    result=audit(spatial=spatial)
    full = 'H_full_spatial' if spatial else 'H_full'
    comparisons = result[f'paired_{full}_minus']
    comparison_file = 'H_spatial_comparison.json' if spatial else 'H_comparison.json'
    report_name = 'H_SPATIAL_REPORT' if spatial else 'H_REPORT'
    pose_method = (
        '空间特征头在低秩特征图预测位姿。坐标为 x/512、y/512，朝向为 sin/cos。损失为位置 Smooth L1 和朝向 MSE 之和，权重 0.1。'
        if spatial else
        '位置归一化为 2*x/512−1、2*y/512−1。角度监督 sin/cos。位姿损失对 batch 和四维平均，固定权重 0.1。'
    )
    lines=['# PushT H：低秩投影、背景增强与当前位姿监督','',
           '本轮训练 seed42。结论仅覆盖已知扰动类型、独立场景/纹理实例；场景 bootstrap 区间不覆盖训练随机性。','',
           '| 组别 | 轮数 / 更新 | original 覆盖率 | color 覆盖率 | texture 覆盖率 | 扰动宏平均 |',
           '|---|---:|---:|---:|---:|---:|']
    for g,row in result['summary'].items():
        b=result['pins'][g]['budget']
        values=[row[c]['mean_max_coverage'] for c in ('original','color_native','texture_native')]
        lines.append(f"| {g} | {b['epochs']} / {b['steps']} | "+' | '.join(f'{v:.4f}' for v in values)+f" | {row['robust_macro_coverage']:.4f} |")
    lines+=['','每组 100 个相同初态 × 3 条件 = 300 回合，总计 1,500 回合。全部使用固定最终 checkpoint；未使用 validation、early stopping 或测试选模型。','',
            f'B_steps27150 使用原始数据 75 轮，与 H_aug/{full} 的 50 轮匹配 27,150 次更新及 1,735,200 样本曝光；原始组尾批 32，增强组尾批 16。匹配的是总曝光数；增强组被选源帧的曝光频次更高，并未匹配逐源帧曝光分布。','',
            f'## {full} 配对差值','',
            '| 对照 | 扰动宏平均覆盖率差 | 95% 场景 bootstrap CI |','|---|---:|---|']
    for g,row in comparisons.items():
        v=row['max_coverage']['robust_macro'];lo,hi=v['ci95']
        lines.append(f"| {g} | {v['difference']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines+=['',f'逐条件成功率、Wilson 区间、最终覆盖率、超时/异常、clean 变化，以及全部配对区间见 `evaluation/{comparison_file}`。',
            '视频按固定 seed 顺序选取各条件首个成功/失败，索引见各组 `evaluation/<group>/examples.json`。','',
            pose_method+' 全量训练集 latent=0 位姿诊断见每组 training_pose_diagnostic.json，不用于选择模型。','',
            '物理 batch64、梯度累积1、FP32、TF32关闭、全量微调。state dropout 不适用。共享初始化来自公共初始模型，rank128，不加载历史 B 训练后权重。','',
            '用户批准的增强调整：保留源图全部非白色像素（含抗锯齿边缘和接触标记），只替换纯白背景。背景使用原生512生成器后双线性缩放到224。原边缘仍保留白色混合分量，因此不等同于512画布上重新绘制前景；未推断alpha或改变几何。详见 H_EXECUTION.md 和 foreground_audit.json。全部源码、数据和 checkpoint 指纹及 GPU 资源见 comparison.json 的 pins。','']
    lines+=['## 逐条件结果','', '| 组别 / 条件 | 成功率 | Wilson 95% CI | 最终覆盖率 | 超时 | 无效回合 |',
            '|---|---:|---|---:|---:|---:|']
    for group,row in result['summary'].items():
        for condition in ('original','color_native','texture_native'):
            r=row[condition];lo,hi=r['wilson95']
            lines.append(f"| {group} / {condition} | {r['success_rate']:.2%} | [{lo:.2%}, {hi:.2%}] | {r['mean_final_coverage']:.4f} | {r['timeouts']} | {r['exceptions']} |")
    lines+=['','## 结果解释','']
    for group,comparison in comparisons.items():
        v=comparison['max_coverage']['robust_macro'];lo,hi=v['ci95']
        wording='区间完全大于0' if lo>0 else ('区间完全小于0' if hi<0 else '区间包含0，不能据此断言稳定差异')
        clean=comparison['max_coverage']['original']
        lines.append(f"{full}−{group}：扰动宏平均覆盖率差 {v['difference']:+.4f}，{wording}；clean覆盖率差 {clean['difference']:+.4f}。")
    lines+=['','## 训练集位姿诊断（latent=0）','',
            '| 组别 | 四维 MSE | 坐标 MAE / px | 角度 MAE / rad | 位姿头参与训练 |', '|---|---:|---:|---:|---|']
    for group,pin in result['pins'].items():
        d=pin['training_pose_diagnostic']
        lines.append(f"| {group} | {d['pose_mse']:.6f} | {d['xy_mae_pixels']:.3f} | {d['angle_mae_radians']:.4f} | {d['auxiliary_head_trained']} |")
    lines+=['','以上位姿诊断使用全部23,136个原始训练观测；角度由atan2(pred_sin,pred_cos)计算。零权重组的辅助头未经训练，其误差不能用来给视觉表征排序。','']
    text='\n'.join(lines)
    (EXP/f'{report_name}.md').write_text(text)
    page=('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
          '<title>PushT H 实验报告</title><style>body{font:18px/1.65 system-ui;margin:40px auto;padding:0 24px;max-width:1300px;background:#f8fafc;color:#172033}'
          'h1,h2{line-height:1.3;margin-top:1.7em}table{border-collapse:collapse;width:100%;background:white;font-size:16px}'
          'th,td{padding:12px 14px;text-align:left;border-bottom:1px solid #dce3eb;white-space:nowrap}th{background:#e9eff7}'
          '.table-wrap{overflow-x:auto;margin:24px 0}code{background:#e9eff7;padding:2px 5px;overflow-wrap:anywhere}</style>'
          +markdown_html(text)+'</html>')
    (EXP/f'{report_name}.html').write_text(page)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spatial', action='store_true', help='Report the spatial pose variants with the H controls.')
    report(spatial=parser.parse_args().spatial)
