import argparse
import os
from pathlib import Path
import re

import numpy as np

from n0vtla.policies import arx_policy


def main():
    parser = argparse.ArgumentParser(description="Serve a trained N0-VTLA ARX policy.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--baseline", type=Path, required=True, help="NPZ with left/right BASIC SDK heat RGB references")
    parser.add_argument("--asset-id", default=os.environ.get("VTLA_ARX_ASSET_ID") or arx_policy.DATASET_ID)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.asset_id):
        parser.error("--asset-id must contain letters, numbers, underscores or hyphens")
    os.environ["VTLA_ARX_ASSET_ID"] = args.asset_id

    repo = Path(__file__).resolve().parents[1]
    os.environ.setdefault("N0VTLA_DATA_HOME", str(repo.parent / "openpi-arx/model_assets"))
    os.environ.setdefault("HF_HOME", str(repo / "models/huggingface"))
    if (repo / "models/dinov2-base/model.safetensors").is_file():
        os.environ.setdefault("VTLA_DINOV2_PATH", str(repo / "models/dinov2-base"))

    from n0vtla import transforms
    from n0vtla.policies import policy_config
    from n0vtla.serving.websocket_policy_server import WebsocketPolicyServer
    from n0vtla.training import config

    for relative in ("model.safetensors", f"assets/{args.asset_id}/norm_stats.json"):
        if not (args.checkpoint / relative).is_file():
            parser.error(f"Missing ARX checkpoint file: {relative}")
    with np.load(args.baseline, allow_pickle=False) as archive:
        baseline = {f"tactile_{side}": archive[f"tactile_{side}"] for side in ("left", "right")}
    for key, image in baseline.items():
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            parser.error(f"{key} must be an HWC uint8 RGB image")
    policy = policy_config.create_trained_policy(
        config.get_config("vtla_arx_heat"),
        args.checkpoint,
        repack_transforms=transforms.Group(inputs=[arx_policy.ArxObservation(baseline)]),
    )
    WebsocketPolicyServer(policy, host="127.0.0.1", port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()
