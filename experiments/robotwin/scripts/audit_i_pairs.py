"""Accept I/H/B paired comparisons only from complete, compatible audited cohorts."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
from .audit_i_eval_sources import audit as audit_sources
from .i_statistics import paired_statistics
from .io_utils import sha256, write_json


def compatible_configs(i,h):
    for key in ('task','robotwin_commit','cameras','training','evaluation','cache_manifest_sha256','execution'):
        if i[key]!=h[key]:raise ValueError(f'I/H config mismatch: {key}')
    if {k:v for k,v in i['model'].items() if k!='bbox'}!=h['model']:raise ValueError('I/H common model mismatch')
    for key in ('extra_fraction','namespace','sampling'):
        if i['augmentation'][key]!=h['augmentation'][key]:raise ValueError(f'I/H augmentation mismatch: {key}')
    if i['method']!='I_lowrank_augmentation_bbox' or h['method']!='H_lowrank_augmentation':raise ValueError('Wrong methods')


def verify_record(record, expected_folder):
    folder=Path(record['folder'])
    if folder.resolve()!=expected_folder.resolve():raise ValueError('Audited rollout path mismatch')
    for name,pin in record['files'].items():
        path=folder/name
        if not path.resolve().is_relative_to(folder.resolve()):raise ValueError('Artifact outside rollout directory')
        if sha256(path)!=pin:raise ValueError(f'Changed audited artifact: {path}')
    outcome=json.loads((folder/'outcome.json').read_text())
    if type(outcome['success']) is not bool or outcome['success']!=record['success']:raise ValueError('Audit/outcome mismatch')
    return outcome


def audit(i_root,h_root,b_root):
    i_root,h_root,b_root=map(Path,(i_root,h_root,b_root));read=lambda p:json.loads(p.read_text())
    ir=read(i_root/'reports/I180_audit.json');hr=read(h_root/'H20_audit.json')
    it=read(i_root/'reports/training_final_audit.json');ht=read(h_root/'training_final_audit.json')
    assert all(r['status']=='passed' for r in (ir,hr,it,ht))
    assert ir['I_rollouts']==hr['H_rollouts']==hr['B_paired_rollouts']==180
    assert ir['complete_denominator'] and hr['complete_denominator']
    assert it['epochs']==ht['completed_epochs']==50 and it['steps']==ht['step']==42300
    assert ht['final'] and ht['clean_exposures']==1804400 and ht['augmentation_exposures']==902200
    assert sha256(i_root/'checkpoints/final.pt')==it['checkpoint_sha256']==ir['checkpoint_sha256']
    assert sha256(h_root/'final.pt')==ht['sha256']==hr['checkpoint_sha256']
    assert sha256(b_root/'runs/B_lowrank_seed42/final.pt')==hr['B_checkpoint_sha256']
    signatures={m:read(root/path/'evaluation_config.json') for m,root,path in (
        ('I',i_root,'evaluation_20'),('H',h_root,'evaluation_20'),('B',b_root,'evaluation_v2'))}
    compatible_configs(signatures['I']['config'],signatures['H']['config'])
    for key in ('cache_sha256','augmentation_manifest_sha256','backbone','lerobot_sources'):
        assert it['fingerprint'][key]==ht['fingerprint'][key],key
    assert it['fingerprint']['cache_sha256']==sha256(b_root/'data/cache/manifest.json')
    assert ir['final_audit_sha256']==sha256(i_root/'reports/training_final_audit.json')
    assert ir['evaluation_signature_sha256']==sha256(i_root/'evaluation_20/evaluation_config.json')
    label=read(i_root/'data/labels_v1/manifest.json')
    assert label['status']=='accepted' and label['frames']==36088 and len(label['episodes'])==200
    assert sha256(i_root/'data/labels_v1/manifest.json')==it['fingerprint']['label_manifest_sha256']
    assert label['source_cache_manifest_sha256']==it['fingerprint']['cache_sha256']
    for name,pin in label['files'].items():assert sha256(i_root/'data/labels_v1'/name)==pin
    augmentation=read(i_root/'reports/augmentation_audit.json')
    assert augmentation['status']=='passed' and augmentation['all_augmented_pixels_replayed']
    assert augmentation['manifest_sha256']==it['fingerprint']['augmentation_manifest_sha256']
    initialization=read(i_root/'runs/I_seed42/initialization.json')
    common={k:v for k,v in initialization['parameter_hashes'].items() if not k.startswith('bbox_head.')}
    reference=read(i_root/'reports/H_I_initialization.json')
    assert common==reference['common_parameter_hashes'] and initialization['H_reference']['all_common_parameters_match_H']
    # Pinned untrained reference was reconstructed from H's recorded initialization.
    import torch
    untrained=torch.load(i_root/'data/h_untrained_common_initialization.pt',weights_only=True,map_location='cpu')
    assert sha256(i_root/'data/h_untrained_common_initialization.pt')==it['fingerprint']['common_initialization_reference_sha256']
    assert common==untrained['parameter_hashes']
    assert untrained['H_initialization_json_sha256']==ht['initialization_sha256']
    source_report=audit_sources(b_root)
    environment=read(i_root/'reports/environment_audit_evaluation.json')
    assert environment['status']=='passed' and environment['B_provenance_sha256']==sha256(b_root/'provenance.json')
    scenes=read(i_root/'initial_states.json')['scenes']
    assert scenes==read(h_root/'initial_states.json')['scenes']==read(b_root/'initial_states.json')['scenes'][:20]
    assert [s['seed'] for s in scenes]==list(range(200000,200020))
    ids=ir['condition_ids'];assert ids==[r['condition'] for r in hr['comparison']]
    for m,sig in signatures.items():
        assert sig['conditions']==signatures['I']['conditions']
        assert sig['corruption_sha256']==signatures['I']['corruption_sha256']
        for key in ('policy_seed_offset','corruption_seed_offset','max_action_commands','denoiser','native_domain_randomization'):
            assert sig['config']['evaluation'][key]==signatures['I']['config']['evaluation'][key]
    i_records={(r['seed'],r['condition']):r for r in ir['records']}
    h_records={(r['seed'],r['condition']):r for r in hr['records']}
    expected={(s['seed'],c) for s in scenes for c in ids}
    assert set(i_records)==set(h_records)==expected and len(ir['records'])==len(hr['records'])==180
    values={m:np.zeros((20,9),dtype=int) for m in ('I','H','B')};mismatches=[];records=[]
    for i,scene in enumerate(scenes):
        for j,c in enumerate(ids):
            key=(scene['seed'],c);pair={'seed':key[0],'condition':c};raw={}
            for m,root,path,record in [('I',i_root,'evaluation_20',i_records[key]),
                ('H',h_root,'evaluation_20',h_records[key]['H']),('B',b_root,'evaluation_v2',h_records[key]['B'])]:
                folder=root/path/c/str(key[0]);outcome=verify_record(record,folder)
                assert outcome['checkpoint_sha256']==signatures[m]['checkpoint_sha256']
                assert outcome['seed']==key[0] and outcome['condition']['id']==c
                values[m][i,j]=outcome['success'];pair[m]=record
                if outcome['queries']:
                    raw[m]=cv2.imread(str(folder/outcome['attempt']/'initial_raw.png'))
                    assert raw[m] is not None
            for other in ('H','B'):
                if 'I' in raw and other in raw:
                    a,b=raw['I'],raw[other];assert a.shape==b.shape
                    if not np.array_equal(a,b):
                        delta=np.abs(a.astype(float)-b.astype(float))
                        mismatches.append({'seed':key[0],'condition':c,'pair':'I-'+other,
                            'mean_abs':float(delta.mean()),'max_abs':float(delta.max())})
            records.append(pair)
    assert values['I'].tolist()==ir['values']
    assert values['H'].tolist()==hr['values']['H'] and values['B'].tolist()==hr['values']['B']
    return {'status':'passed','checked_unix':time.time(),'audit_sources':{n:sha256(Path(__file__).with_name(n)) for n in ('audit_i_pairs.py','audit_i_eval_sources.py','i_statistics.py')},'values':{k:v.tolist() for k,v in values.items()},
        **paired_statistics(values,ids),'paired_rollouts_each':180,'scene_seeds':[s['seed'] for s in scenes],
        'common_initialization_equal_H':True,'I_H_data_and_budget_equal':True,'source_semantics':source_report,
        'initial_rgb_mismatches':mismatches,'records':records,'checkpoint_sha256':{m:s['checkpoint_sha256'] for m,s in signatures.items()},
        'audits_sha256':{str(p):sha256(p) for p in (i_root/'reports/I180_audit.json',h_root/'H20_audit.json',
            i_root/'reports/training_final_audit.json',h_root/'training_final_audit.json')},
        'policy_failures':{'I':ir['policy_failures_in_denominator'],**hr['policy_failures_in_denominator']},
        'infrastructure_attempts':{'I':ir['infrastructure_error_attempts'],**hr['infrastructure_error_attempts']}}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--i-root',type=Path,required=True);p.add_argument('--h-root',type=Path,required=True);p.add_argument('--b-root',type=Path,required=True)
    a=p.parse_args();write_json(a.i_root/'reports/IHB_paired_audit.json',audit(a.i_root,a.h_root,a.b_root))
