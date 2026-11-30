# LeRobot 0.4.3 research subset

This vendored package originates from [Hugging Face LeRobot](https://github.com/huggingface/lerobot),
with the DINOv3 + ACT policy extensions used in this project.
Upstream copyright headers and the Apache-2.0 LICENSE are retained.

For this release, unused hardware-specific extensions, bundled camera SDKs,
reinforcement-learning entry points, recording/replay commands, upstream tests,
examples, and documentation were removed. The robot factory and CLI metadata
were updated accordingly. DINOv3 offline loading uses DINOV3_LOCAL_FILES_ONLY.
Generic policies required by the policy factory remain available.

See the repository README for installation and the supported experiment commands.
This is a research dependency subset, not a complete hardware-control distribution.
