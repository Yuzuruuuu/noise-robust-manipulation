"""PushT reference appearance generator applied to native RoboTwin background materials."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .io_utils import sha256, write_json


def native_conditions(plan):
    if plan['kind'] != 'native_background' or plan['conditions'] != ['original', 'color_native', 'texture_native']:
        raise ValueError('Expected the three reference native-background conditions')
    if plan['scene_count'] < 1 or plan['rollout_count'] != 3 * plan['scene_count']:
        raise ValueError('Expected scene_count paired scenes and 3 × scene_count rollouts')
    return [{'id': name, 'family': 'native_background', 'severity': 0,
             'scope': 'none' if name == 'original' else 'native_scene', 'cameras': [],
             'parameters': {} if name == 'original' else {
                 'palette': plan['palette'], 'canvas_size': plan['canvas_size'],
                 'texture_grid': plan['texture_grid'], 'texture_amplitude': plan['texture_amplitude'],
                 'surfaces': plan['surfaces'], 'appearance': name}}
            for name in plan['conditions']]


def background(condition, seed, plan):
    """Same RNG, RGB rounding and cubic interpolation as pusht_lowrank/envs/adapter.py."""
    if condition not in plan['conditions']:
        raise ValueError(condition)
    if condition == 'original':
        return None
    rng = np.random.default_rng(seed)
    color = np.array(plan['palette'][rng.integers(len(plan['palette']))], dtype=np.float32)
    size = plan['canvas_size']
    rgb = np.broadcast_to(color, (size, size, 3)).copy()
    if condition == 'texture_native':
        grid = plan['texture_grid']
        noise = rng.uniform(-1, 1, (grid, grid)).astype(np.float32)
        texture = cv2.resize(noise, (size, size), interpolation=cv2.INTER_CUBIC)
        rgb += np.clip(texture, -1, 1)[..., None] * plan['texture_amplitude']
    return np.rint(rgb).clip(0, 255).astype(np.uint8)


def entity_of(actor):
    return getattr(actor, 'actor', actor)


def material_snapshot(task, names, texture_pixels=False):
    import sapien
    fields = ('base_color', 'emission', 'specular', 'roughness', 'metallic', 'transmission', 'ior', 'transmission_roughness')
    result = {}
    for name in names:
        body = entity_of(getattr(task, name)).find_component_by_type(sapien.render.RenderBodyComponent)
        values = []
        for shape in body.render_shapes:
            for part in shape.parts:
                material = part.material
                record = {field: np.asarray(getattr(material, field)).tolist() for field in fields}
                texture = material.base_color_texture
                record['base_color_texture'] = None if texture is None else {
                    'filename': texture.filename, 'width': texture.width, 'height': texture.height,
                    'format': texture.format, 'srgb': texture.is_srgb}
                if texture is not None and texture_pixels:
                    record['base_color_texture']['pixels_sha256'] = hashlib.sha256(texture.download().tobytes()).hexdigest()
                values.append(record)
        result[name] = values
    return result


def apply_scene_background(task, condition, appearance_seed, plan, output, protect_targets=True):
    """Only mutate render material color/texture; never replace geometry or step physics."""
    import sapien
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    image = background(condition['id'], appearance_seed, plan)
    audit = {'condition': condition['id'], 'appearance_seed': appearance_seed,
             'surfaces': [], 'physics_steps_before': task.scene.physics_steps,
             'implementation': 'native_render_materials_no_image_compositing'}
    target_before = material_snapshot(task, ['cup', 'coaster'], texture_pixels=True) if protect_targets else None
    before = material_snapshot(task, plan['surfaces'])
    if image is not None:
        path = output / 'background.png'
        if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise RuntimeError('Cannot save background texture')
        texture = sapien.render.RenderTexture2D(str(path), srgb=True)
        for name in plan['surfaces']:
            body = entity_of(getattr(task, name)).find_component_by_type(sapien.render.RenderBodyComponent)
            if body is None or not body.render_shapes:
                raise RuntimeError(f'Missing native background render body: {name}')
            count = 0
            for shape in body.render_shapes:
                for part in shape.parts:
                    material = part.material
                    material.base_color_texture = texture
                    material.base_color = [1., 1., 1., float(material.base_color[3])]
                    count += 1
            audit['surfaces'].append({'name': name, 'material_count': count})
        audit.update(texture_file_sha256=sha256(path), texture_rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest())
    target_after = material_snapshot(task, ['cup', 'coaster'], texture_pixels=True) if protect_targets else None
    if target_before != target_after:
        raise RuntimeError('Background alteration changed cup/coaster material')
    if task.scene.physics_steps != audit['physics_steps_before']:
        raise RuntimeError('Background alteration advanced physics')
    audit.update(background_materials_before=before, background_materials_after=material_snapshot(task, plan['surfaces']),
                 target_materials_unchanged=True if protect_targets else None, target_materials=target_before,
                 physics_steps_after=task.scene.physics_steps)
    write_json(output / 'background_audit.json', audit)
    return audit


def install_scene_background(task, condition, appearance_seed, plan, output):
    """Bind textures immediately after background creation, before renderer uploads the scene."""
    original = task.create_table_and_wall

    def create(*args, **kwargs):
        result = original(*args, **kwargs)
        apply_scene_background(task, condition, appearance_seed, plan, output, protect_targets=False)
        return result

    task.create_table_and_wall = create
    return lambda: setattr(task, 'create_table_and_wall', original)


def finalize_scene_background(task, output, reference=None):
    path = Path(output) / 'background_audit.json'
    audit = json.loads(path.read_text())
    targets = material_snapshot(task, ['cup', 'coaster'], texture_pixels=True)
    if reference is not None and targets != reference:
        raise RuntimeError('Native background altered task-object material or texture')
    audit.update(target_materials=targets, target_materials_unchanged=True if reference is not None else None,
                 applied_before_first_render=True)
    write_json(path, audit)
    return targets
