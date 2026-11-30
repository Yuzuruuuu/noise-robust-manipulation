"""Read-only diagnosis of renderer state omitted from the saved five-dimensional poses.

Never generates training augmentation and never advances physics after placing a source state.
"""
import itertools
from pathlib import Path
import cv2
import numpy as np
import pygame
import torch
from PIL import Image
from .common import EXP,ROOT,read_json,write_json,sha256
from ..envs.adapter import PushTAdapter
from ..envs.pusht import DrawOptions
from pymunk.space_debug_draw_options import SpaceDebugColor


def geometric_render(adapter,state,contacts=False):
    env=adapter.env
    env.block.angle=float(state[4]);env.block.position=tuple(map(float,state[2:4]));env.agent.position=tuple(map(float,state[:2]))
    for body in (env.agent,env.block):env.space.reindex_shapes_for_body(body)
    np.testing.assert_allclose(adapter.state(),state,atol=1e-10,rtol=0)
    env.render_size=512;env.render(mode='rgb_array')
    if contacts:
        options=DrawOptions(env.screen)
        # Chipmunk debug contact segment extends 2 px beyond the actual contact pair.
        shapes=list(env.space.shapes)
        for a,b in itertools.combinations(shapes,2):
            if a.body is b.body or a.body is env.space.static_body and b.body is env.space.static_body:continue
            points=a.shapes_collide(b)
            for point in points.points:
                options.draw_segment(point.point_a-points.normal*2,point.point_b+points.normal*2,
                                     SpaceDebugColor(231,76,60,255))
    canvas=np.transpose(np.array(pygame.surfarray.pixels3d(env.screen)),(1,0,2))
    return cv2.resize(canvas,(224,224))


def diagnose():
    torch.set_num_threads(4)
    raw=ROOT/'data/pusht_dataset';states=torch.load(raw/'states.pth',weights_only=True).numpy()
    output=EXP/'reports/H_render_diagnosis';output.mkdir(parents=True,exist_ok=True)
    frames=torch.load(raw/'obses/episode_159.pth',weights_only=True).numpy()
    assert np.array_equal(states[159,0,2:],states[159,1,2:])
    # Rectangle enclosing the changed block. The blue agent is well outside it in both frames.
    region=(slice(80,200),slice(120,200))
    crops=[im[region] for im in frames[:2]]
    pixels=int(np.any(crops[0]!=crops[1],axis=-1).sum())
    assert pixels==459
    Image.fromarray(np.concatenate(crops,axis=1)).save(output/'identical_block_pose_different_source_raster.png')
    proof=dict(source_episode=159,frames=[0,1],source_states=states[159,:2].tolist(),
               block_pose_bitwise_equal=True,region_yx=[80,200,120,200],changed_pixels=pixels,
               interpretation='Source raster contains renderer state not determined by stored object pose alone; agent is outside this block region.',
               source_images_sha256=sha256(raw/'obses/episode_159.pth'),states_sha256=sha256(raw/'states.pth'))
    adapter=PushTAdapter();adapter.reset(42)
    mapping=read_json(ROOT/'data/pusht_lerobot/train/meta/source_mapping.json')['episodes']
    mismatches=[];total=0;baseline_exact=0;contact_exact=0
    for entry in mapping:
        ep=entry['source_episode_index'];images=torch.load(raw/f'obses/episode_{ep:03d}.pth',weights_only=True).numpy()
        for frame,source in enumerate(images):
            baseline=geometric_render(adapter,states[ep,frame],False)
            improved=geometric_render(adapter,states[ep,frame],True)
            before=int(np.any(source!=baseline,axis=2).sum());after=int(np.any(source!=improved,axis=2).sum())
            total+=1;baseline_exact+=before==0;contact_exact+=after==0
            if after:mismatches.append(dict(source_episode=ep,frame=frame,before_pixels=before,after_pixels=after))
        print(f'{total}/23136 analytical contact audit',flush=True)
    adapter.close()
    result=dict(frames=total,baseline_exact=baseline_exact,analytic_contacts_exact=contact_exact,
                no_physics_steps_after_source_placement=True,not_augmentation=True,
                same_pose_counterexample=proof,mismatches=mismatches,script_sha256=sha256(Path(__file__)))
    write_json(output/'diagnosis.json',result)
    print({k:v for k,v in result.items() if k!='mismatches'},flush=True)

if __name__=='__main__':diagnose()
