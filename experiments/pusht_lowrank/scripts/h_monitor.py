"""Read-only group monitoring; aggregate actual optimizer steps for the central board."""
import os
import time
import json
from pathlib import Path
from .common import EXP,read_json,write_json,lock
from .h_model import LEGACY_GROUPS,budget


def alive(pid):
    try:
        stat=Path(f'/proc/{int(pid)}/stat').read_text()
        return stat.split(') ',1)[1].split()[0]!='Z'
    except (OSError,ValueError):return False


def monitor():
    output=EXP/'runs/H_pipeline';output.mkdir(parents=True,exist_ok=True)
    with lock(output/'monitor.lock'),(output/'updates.jsonl').open('a',buffering=1) as stream:
        while True:
            groups={};live=[];finished=[];failed=[];latest=None
            for group in LEGACY_GROUPS:
                root=EXP/'runs'/group/'seed_42';b=budget(group)
                state=read_json(root/'status.json') if (root/'status.json').exists() else {}
                runtime=read_json(root/'runtime.json') if (root/'runtime.json').exists() else {}
                terminal=read_json(root/'train_exit.json') if (root/'train_exit.json').exists() else {}
                running=alive(runtime.get('pid',-1)) and not terminal
                if running:live.append(group)
                done=terminal.get('exit_code')==0 and state.get('step')==b['steps'] and (root/'selection.json').exists()
                if done:finished.append(group)
                if terminal.get('exit_code',0)!=0:failed.append(group)
                groups[group]=dict(step=state.get('step',0),total_steps=b['steps'],alive=running,completed=done,exit=terminal)
                if 'loss' in state and (latest is None or state['timestamp']>latest['timestamp']):latest=state
            all_done=len(finished)==len(LEGACY_GROUPS)
            row=dict(run_id='pusht-h-all-seed42-v1',timestamp=time.time(),
                     step=sum(r['step'] for r in groups.values()),total_steps=sum(budget(g)['steps'] for g in LEGACY_GROUPS),
                     epoch=sum(r['step']/budget(g)['batches'] for g,r in groups.items()),total_epochs=275,
                     status='completed' if all_done else ('running' if live else 'waiting'),
                     groups=groups,live_groups=live,completed_groups=finished,failed_groups=failed)
            if latest:row.update(loss=latest['loss'],lr=latest.get('lr'))
            stream.write(json.dumps(row,allow_nan=False)+'\n');write_json(output/'status.json',row)
            if all_done:return
            time.sleep(30)

if __name__=='__main__':monitor()
