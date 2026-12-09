import dataclasses

import numpy as np

from n0vtla import transforms

DATASET_ID = "tweezer_wrist_d405_basic_right_20261207"
ARX_IMAGES = {
    "observation.image.third_view": "observation.images.head",
    "observation.image.right_wrist_view": "observation.images.right_wrist",
    "observation.image.right_wrist_left_tactile": "observation.images.tactile_left_sdk_heat",
    "observation.image.right_wrist_right_tactile": "observation.images.tactile_right_sdk_heat",
}
TACTILE_KEYS = tuple(key for key in ARX_IMAGES if key.endswith("_tactile"))
METADATA = {
    "arx_protocol": 1,
    "action_space": "absolute_right_joint_gripper",
    "action_dim": 7,
    "control_hz": 30,
    "tactile": True,
    "tactile_representation": "heat",
    "right_wrist": True,
}


@dataclasses.dataclass(frozen=True)
class ArxObservation(transforms.DataTransformFn):
    baseline: dict[str, np.ndarray]

    def __call__(self, data: dict) -> dict:
        result = {
            "observation.state": data["state"],
            "observation.image.third_view": data["head"],
            "observation.image.right_wrist_view": data["right_wrist"],
        }
        for side, canonical in zip(("left", "right"), TACTILE_KEYS, strict=True):
            key = f"tactile_{side}"
            if self.baseline[key].shape != np.shape(data[key]):
                raise ValueError(f"SDK heat baseline and live image sizes differ for {key}")
            result[canonical] = np.stack((self.baseline[key], data[key]))
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result
