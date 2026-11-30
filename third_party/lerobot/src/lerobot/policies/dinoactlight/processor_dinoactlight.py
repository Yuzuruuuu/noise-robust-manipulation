#!/usr/bin/env python

# Copyright 2024 Tony Z. Zhao and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from typing import Any, Sequence

import torch

from lerobot.configs.types import FeatureType, NormalizationMode
from lerobot.policies.dinoactlight.configuration_dinoactlight import DINOACTLightConfig
from lerobot.processor import (
    AddBatchDimensionProcessorStep,
    DeviceProcessorStep,
    NormalizerProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    RenameObservationsProcessorStep,
    UnnormalizerProcessorStep,
)
from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
from lerobot.utils.constants import POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME


def _get_rot6d_indices_from_pose9(last_dim: int) -> list[int]:
    """Return flattened rot6d indices for repeated [pos(3), rot6d(6)] groups."""
    main_dim = last_dim - (last_dim % 9)
    indices: list[int] = []
    for group_start in range(0, main_dim, 9):
        indices.extend(range(group_start + 3, group_start + 9))
    return indices


def _rot6d_indices_from_names(names: Sequence[str]) -> list[int]:
    return [index for index, name in enumerate(names) if "rot6d" in str(name)]


def _maybe_feature_dim_names(feature: Any, last_dim: int) -> list[str] | None:
    for attr_name in (
        "names",
        "dimension_names",
        "feature_names",
        "joint_names",
        "action_names",
        "state_names",
    ):
        if isinstance(feature, dict):
            value = feature.get(attr_name)
        else:
            value = getattr(feature, attr_name, None)
        if value is None:
            continue
        names = [str(name) for name in value]
        if len(names) == last_dim:
            return names
    return None


def _roddy_body_state_col_names() -> list[str]:
    return [
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
        "waist_yaw_joint",
        "waist_roll_joint",
        "waist_pitch_joint",
        "head_yaw_joint",
        "head_pitch_joint",
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_yaw_joint",
        "left_wrist_pitch_joint",
        "left_wrist_roll_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_yaw_joint",
        "right_wrist_pitch_joint",
        "right_wrist_roll_joint",
    ]


def _roddy_action_col_names(using_left_hand: bool) -> list[str]:
    cols: list[str] = []
    for part in ("base", "torso", "head", "left_hand", "right_hand"):
        cols.extend((f"{part}_cmd_x", f"{part}_cmd_y", f"{part}_cmd_z"))
        cols.extend(f"{part}_rot6d_{index}" for index in range(6))
        if part == "base":
            cols.extend(("base_vel_cmd_x", "base_ang_vel_cmd_z"))
    if using_left_hand:
        cols.append("left_hand_closed")
    cols.append("right_hand_closed")
    return cols


def _roddy_hand_state_col_names(*, using_left_hand: bool, hand_type: str) -> list[str]:
    if using_left_hand:
        return [
            *(f"left_{hand_type}_hand_state_{index}" for index in range(6)),
            *(f"right_{hand_type}_hand_state_{index}" for index in range(6)),
        ]
    return [f"{hand_type}_hand_state_{index}" for index in range(6)]


def _known_feature_dim_names(key: str, feature_type: FeatureType, last_dim: int) -> list[str] | None:
    if feature_type == FeatureType.ACTION:
        for using_left_hand in (True, False):
            names = _roddy_action_col_names(using_left_hand=using_left_hand)
            if len(names) == last_dim:
                return names

    if feature_type == FeatureType.STATE and key == "observation.state":
        body_cols = _roddy_body_state_col_names()
        for using_left_hand in (True, False):
            for hand_type in ("brainco1", "brainco2"):
                names = [
                    *body_cols,
                    *_roddy_hand_state_col_names(
                        using_left_hand=using_left_hand,
                        hand_type=hand_type,
                    ),
                ]
                if len(names) == last_dim:
                    return names

    return None


def _get_rot6d_indices(
    *,
    key: str,
    feature: Any,
    feature_type: FeatureType,
    last_dim: int,
) -> list[int]:
    names = _maybe_feature_dim_names(feature, last_dim)
    if names is None:
        names = _known_feature_dim_names(key, feature_type, last_dim)
    if names is not None:
        return _rot6d_indices_from_names(names)
    return _get_rot6d_indices_from_pose9(last_dim)


class DINOACTLightRot6DNormalizerProcessorStep(NormalizerProcessorStep):
    """Normalize DINOACTLight tensors while keeping rot6d pose components untouched."""

    _registry_name = None

    def _apply_transform(
        self, tensor: torch.Tensor, key: str, feature_type: FeatureType, *, inverse: bool = False
    ) -> torch.Tensor:
        transformed = super()._apply_transform(tensor, key, feature_type, inverse=inverse)
        if (
            feature_type not in (FeatureType.STATE, FeatureType.ACTION)
            or self.norm_map.get(feature_type, NormalizationMode.IDENTITY) != NormalizationMode.MEAN_STD
            or tensor.ndim == 0
        ):
            return transformed

        rot6d_indices = _get_rot6d_indices(
            key=key,
            feature=self.features[key],
            feature_type=feature_type,
            last_dim=tensor.shape[-1],
        )
        if not rot6d_indices:
            return transformed

        transformed = transformed.clone()
        transformed[..., rot6d_indices] = tensor[..., rot6d_indices].to(
            device=transformed.device, dtype=transformed.dtype
        )
        return transformed


class DINOACTLightRot6DUnnormalizerProcessorStep(UnnormalizerProcessorStep):
    """Unnormalize DINOACTLight tensors while keeping rot6d pose components untouched."""

    _registry_name = None

    def _apply_transform(
        self, tensor: torch.Tensor, key: str, feature_type: FeatureType, *, inverse: bool = False
    ) -> torch.Tensor:
        transformed = super()._apply_transform(tensor, key, feature_type, inverse=inverse)
        if (
            feature_type not in (FeatureType.STATE, FeatureType.ACTION)
            or self.norm_map.get(feature_type, NormalizationMode.IDENTITY) != NormalizationMode.MEAN_STD
            or tensor.ndim == 0
        ):
            return transformed

        rot6d_indices = _get_rot6d_indices(
            key=key,
            feature=self.features[key],
            feature_type=feature_type,
            last_dim=tensor.shape[-1],
        )
        if not rot6d_indices:
            return transformed

        transformed = transformed.clone()
        transformed[..., rot6d_indices] = tensor[..., rot6d_indices].to(
            device=transformed.device, dtype=transformed.dtype
        )
        return transformed


def make_dinoactlight_pre_post_processors(
    config: DINOACTLightConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Creates the pre- and post-processing pipelines for the DINOACTLight policy.

    Image normalization follows `config.normalization_mapping` and dataset stats (same pipeline as ACT).
    For DINOv3 pretrained weights, configure visual stats to match the checkpoint (typically ImageNet mean/std).
    """

    normalizer_cls = (
        NormalizerProcessorStep
        if config.standardize_rot6d
        else DINOACTLightRot6DNormalizerProcessorStep
    )
    unnormalizer_cls = (
        UnnormalizerProcessorStep
        if config.standardize_rot6d
        else DINOACTLightRot6DUnnormalizerProcessorStep
    )

    input_steps = [
        RenameObservationsProcessorStep(rename_map={}),
        AddBatchDimensionProcessorStep(),
        DeviceProcessorStep(device=config.device),
        normalizer_cls(
            features={**config.input_features, **config.output_features},
            norm_map=config.normalization_mapping,
            stats=dataset_stats,
            device=config.device,
        ),
    ]
    output_steps = [
        unnormalizer_cls(
            features=config.output_features, norm_map=config.normalization_mapping, stats=dataset_stats
        ),
        DeviceProcessorStep(device="cpu"),
    ]

    return (
        PolicyProcessorPipeline[dict[str, Any], dict[str, Any]](
            steps=input_steps,
            name=POLICY_PREPROCESSOR_DEFAULT_NAME,
        ),
        PolicyProcessorPipeline[PolicyAction, PolicyAction](
            steps=output_steps,
            name=POLICY_POSTPROCESSOR_DEFAULT_NAME,
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        ),
    )
