"""Synthetic, temporary-only report wiring; never creates formal experiment evidence."""
import json
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from experiments.robotwin.scripts.i_report import generate
from experiments.robotwin.scripts.i_statistics import paired_statistics
from experiments.robotwin.scripts.io_utils import sha256

class ReportTest(unittest.TestCase):
    def test_complete_fixture_renders_and_statistical_drift_fails(self):
        with tempfile.TemporaryDirectory(prefix='synthetic-i-report-test-') as tmp:
            root=Path(tmp)
            def write(path,value):
                p=root/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value))
            write('checkpoints/final.pt',{'synthetic_test_fixture':True});pin=sha256(root/'checkpoints/final.pt')
            ids=['clean',*[f'noise{i}' for i in range(8)]]
            values={'I':np.ones((20,9),dtype=int).tolist(),'H':np.zeros((20,9),dtype=int).tolist(),
                    'B':np.zeros((20,9),dtype=int).tolist()}
            paired={'status':'passed','paired_rollouts_each':180,'values':values,**paired_statistics(values,ids),
                'checkpoint_sha256':dict(I=pin,H='synthetic-H',B='synthetic-B'),'audits_sha256':{},
                'initial_rgb_mismatches':[],'policy_failures':dict(I=0,H=0,B=0),'infrastructure_attempts':dict(I=0,H=0,B=0)}
            write('reports/IHB_paired_audit.json',paired)
            write('reports/training_final_audit.json',dict(status='passed',epochs=50,steps=42300,checkpoint_sha256=pin,
                  fingerprint=dict(label_manifest_sha256='synthetic',augmentation_manifest_sha256='synthetic')))
            device=dict(index=2,uuid='synthetic',pci='synthetic')
            write('reports/training_supervisor.json',dict(status='completed',execution_device=device))
            write('reports/evaluation_supervisor.json',dict(status='completed',execution_devices=[device],started_unix=0,finished_unix=100))
            write('evaluation_20/status.json',dict(started_unix=10,updated_unix=100))
            write('reports/collection_status.json',dict(workers=[dict(start_unix=0,updated_unix=20)]))
            write('reports/preflight_batch64_v1/admission.json',dict(status='passed'))
            write('data/labels_v1/manifest.json',dict(valid_per_camera=[36088]*3,tiny_visible_area_le4_per_camera=[0]*3,edge_truncated_per_camera=[0]*3))
            epochs=[];updates=[]
            for e in range(1,51):
                epoch=dict(epoch=e,samples=54132,augmented_samples=18044,bbox_valid_views=100,wall_seconds=1,
                           loss=1.,l1_loss=.1,kld_loss=.01,bbox_loss=.1,bbox_weighted_loss=.01)
                epoch.update({f'bbox_{c}_mae':.1 for c in ('head','left','right')});epochs.append(epoch)
                u=dict(epoch=e,step=e*846,zero_latent_bbox_loss=.2,peak_cuda_allocated_gib=1.,gradient_bbox_ACT=.1)
                u.update({f'zero_latent_{c}_mae':.2 for c in ('head','left','right')});updates.append(u)
            for name,rows in [('epochs',epochs),('updates',updates)]:
                p=root/f'runs/I_seed42/{name}.jsonl';p.parent.mkdir(parents=True,exist_ok=True);p.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
            for i in (0,100,199):
                p=root/f'data/labels_v1/overlays/episode_{i:04d}.png';p.parent.mkdir(parents=True,exist_ok=True)
                cv2.imwrite(str(p),np.full((64,64,3),255,np.uint8))
            final=generate(root)
            self.assertIn('I 100.00%',(final/'I_REPORT.md').read_text())
            self.assertIn('data:image/png;base64,',(final/'index.html').read_text())
            self.assertEqual(json.loads((final/'report_manifest.json').read_text())['status'],'generated_requires_visual_review')
            paired['noise_macro']['I_minus_H']['pp']=0
            write('reports/IHB_paired_audit.json',paired)
            with self.assertRaises(AssertionError):generate(root)

if __name__=='__main__':unittest.main()
