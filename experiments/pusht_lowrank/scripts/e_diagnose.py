"""Post-freeze gate interventions on all 180 first observations; fixed galleries."""
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import CONDITIONS, read_json, write_json, sha256, configure
from .e_model import GROUP, OUT
from .e_evaluate import EV, NOISE, load
from .model import Predictor


def diagnose():
    configure()
    assert read_json(EV / 'completed.json')['episodes'] == 460
    recorded, digest = load(GROUP)
    predictor = Predictor(recorded.model, recorded.pre, recorded.post)
    projection = predictor.model.encoder_img_feat_input_proj
    rows = []
    for seed in range(200000,200020):
        for condition in ['original',*NOISE]:
            path = EV / f'queries/{condition}/{seed}.npz'
            with np.load(path) as data:
                assert data['frame_ids'][0] == 0
                rgb, state = data['rgb'][0], data['states'][0]
                predictor.reset()
                projection.intervention = 'normal'
                normal = predictor(rgb, state)
                np.testing.assert_allclose(normal, data['actions'][0], atol=1e-5, rtol=0)
                weights = projection.last_weights.clone()
                # Logging is detached and must not alter outputs.
                projection.capture = False
                without_logging = predictor(rgb, state)
                np.testing.assert_array_equal(normal, without_logging)
                projection.capture = True
                row = dict(seed=seed, condition=condition, query_sha256=sha256(path), interventions={})
                for mode in ['ones','mean','shuffle']:
                    projection.intervention = mode
                    action = predictor(rgb, state)
                    difference = action-normal
                    row['interventions'][mode] = dict(mae_pixels=float(np.abs(difference).mean()),
                        rms_pixels=float(np.sqrt((difference**2).mean())), max_abs_pixels=float(np.abs(difference).max()))
                projection.intervention = 'normal'
                rows.append(row)
    output = EV / 'diagnostics'
    aggregates = {mode: {metric:float(np.mean([r['interventions'][mode][metric] for r in rows]))
                        for metric in ['mae_pixels','rms_pixels','max_abs_pixels']} for mode in ['ones','mean','shuffle']}
    stats = {}
    for condition in [*CONDITIONS,*NOISE]:
        weights = []
        for path in sorted((EV / f'queries/{condition}').glob('*.npz')):
            with np.load(path) as d:
                weights.append(d['weights'])
        w = np.concatenate(weights).reshape(-1,196)
        stats[condition] = dict(queries=len(w), mean=float(w.mean()),
            spatial_std=float(w.std(1).mean()), mean_per_query_min=float(w.mean(1).min()),
            mean_per_query_max=float(w.mean(1).max()), q05=float(np.quantile(w,.05)), q50=float(np.quantile(w,.5)),
            q95=float(np.quantile(w,.95)), below_0_1=float((w<.1).mean()), above_1_9=float((w>1.9).mean()))
    output.mkdir(parents=True, exist_ok=True)
    gallery = []
    for seed in [200000,200001,200002]:
        for condition in [*CONDITIONS,*NOISE]:
            with np.load(EV / f'queries/{condition}/{seed}.npz') as d:
                fig, axes = plt.subplots(2,4,figsize=(12,6),layout='constrained')
                frames = []
                for col, index in enumerate([0,10,30,60]):
                    for ax in axes[:,col]:
                        ax.axis('off')
                    axes[0,col].set_title(f'Query {index}')
                    matches = np.flatnonzero(d['frame_ids'] == index)
                    exists = bool(len(matches))
                    frames.append(dict(query=index, exists=exists))
                    if not exists:
                        axes[0,col].text(.5,.5,'Episode ended\nNo such query',ha='center',va='center')
                        continue
                    rgb = d['rgb'][matches[0]]
                    axes[0,col].imshow(rgb)
                    axes[1,col].imshow(rgb)
                    overlay = axes[1,col].imshow(d['weights'][index], cmap='viridis', vmin=0,vmax=2,
                                                 alpha=.55, extent=(-.5,223.5,223.5,-.5), interpolation='nearest')
                fig.colorbar(overlay,ax=axes[1,:].tolist(),shrink=.7,label='Patch weight (0–2)')
                fig.suptitle(f'E / {condition} / seed {seed}; top: policy RGB, bottom: weights')
                path = output / f'weights_{condition}_{seed}.png'
                fig.savefig(path,dpi=130);plt.close(fig)
                gallery.append(dict(seed=seed, condition=condition, path=str(path), frames=frames))
    history = read_json(OUT / 'history.json')
    fig,axes = plt.subplots(1,3,figsize=(13,3.5),layout='constrained')
    epochs = [r['epoch'] for r in history]
    for key in ['loss','l1','kl']:
        axes[0].plot(epochs,[r[key] for r in history],label=key)
    axes[0].set_yscale('log');axes[0].legend();axes[0].set_title('Training losses')
    for ax,key in zip(axes[1:],['mean','spatial_std']):
        ax.plot(epochs,[r['weights'][key] for r in history]);ax.set_title(f'Gate {key} (last batch)')
    for ax in axes:
        ax.set_xlabel('Epoch');ax.grid(alpha=.2)
    fig.savefig(output/'training.png',dpi=150);plt.close(fig)
    result = dict(complete=True, checkpoint_sha256=digest, first_queries=180, intervention_rows=rows,
                  intervention_averages=aggregates, weight_statistics=stats, gallery=gallery,
                  logging_exact_equivalence=True, caveat='Offline action changes are not closed-loop success or causal importance')
    write_json(output/'summary.json',result)
    print({'diagnostics_complete':True,'queries':180},flush=True)


if __name__ == '__main__':
    diagnose()
