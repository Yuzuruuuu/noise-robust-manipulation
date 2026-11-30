"""Verify I command streams against recorded native limits, retaining all policy failures."""
import json
from pathlib import Path

import numpy as np


def verify_execution(attempt, outcome, chunk_size=8):
    attempt = Path(attempt)
    commands, queries = outcome['commands'], outcome['queries']
    predictions = ([json.loads(line) for line in (attempt/'predictions.jsonl').read_text().splitlines()]
                   if queries else [])
    if len(predictions) != queries or queries != (commands+chunk_size-1)//chunk_size:
        raise ValueError('Query count does not match the executed command budget')
    if outcome['termination']=='invalid_action' and commands % chunk_size:
        raise ValueError('Invalid prediction must follow a complete previous action chunk')
    with np.load(attempt/'trajectory.npz', allow_pickle=False) as trajectory:
        executed = trajectory['action'].copy()
        states = trajectory['native_state'].copy()
    if commands == 0:
        if executed.size or states.size:
            raise ValueError('Nonempty trajectory for a zero-command episode')
        executed, states = executed.reshape(0,14), states.reshape(0,14)
    if executed.shape != (commands,14) or states.shape != (commands,14):
        raise ValueError('Executed trajectory shape differs from native command count')
    if not np.isfinite(executed).all() or not np.isfinite(states).all():
        raise ValueError('Nonfinite execution trajectory')
    chunks = []
    for index, prediction in enumerate(predictions):
        start = chunk_size*index
        if prediction['observation_index'] != index or prediction['command_index'] != start:
            raise ValueError('Action queue did not execute complete chunks between observations')
        actions = np.asarray(prediction['actions'], np.float64)
        if actions.shape != (chunk_size,14) or not np.isfinite(actions).all():
            raise ValueError('Invalid logged action chunk')
        np.testing.assert_array_equal(np.asarray(prediction['state'],np.float32), states[start].astype(np.float32))
        chunks.append(actions)
    predicted = np.concatenate(chunks)[:commands] if chunks else np.empty((0,14))
    expected = predicted.copy()
    limits = np.asarray(json.loads((attempt/'joint_limits.json').read_text())['limits'], dtype=float)
    if limits.shape != (14,2) or not np.isfinite(limits).all() or np.any(limits[:,0]>limits[:,1]):
        raise ValueError('Invalid saved native joint limits')
    np.testing.assert_array_equal(limits[[6,13]],np.array([[0.,1.],[0.,1.]]))
    expected = np.clip(predicted, limits[:,0], limits[:,1])
    arm_indices = [i for i in range(14) if i not in (6,13)]
    arm_clipped = int(np.count_nonzero(expected[:,arm_indices] != predicted[:,arm_indices]))
    np.testing.assert_array_equal(executed,expected,
        err_msg='Executed commands differ from predictions clipped to recorded native joint limits')
    clipped = int(np.count_nonzero(expected != predicted))
    if clipped != outcome['clipped_coordinates']:
        raise ValueError('Clipped coordinate count differs from saved commands')
    return {'seed':outcome['seed'], 'condition':outcome['condition']['id'],
            'commands':commands, 'queries':queries, 'clipped_coordinates':clipped,
            'arm_clipped_coordinates':arm_clipped, 'commands_exact':True,
            'query_states_equal_execution_states':True,
            'final_chunk_commands':commands % chunk_size or (chunk_size if commands else 0)}
