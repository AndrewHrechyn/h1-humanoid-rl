"""Export the actor network of a training run to ONNX, without starting Isaac Lab.

Example:
    python export_onnx.py --run run_4096_envs_dr_delay
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from common import CHECKPOINTS_DIR, latest_model


def export(model: Path, path: Path) -> None:
    """The actor is a plain MLP: linear layers with ELU in between."""
    weights = torch.load(model, map_location="cpu", weights_only=True)["actor_state_dict"]
    if any("normalizer" in k for k in weights):
        raise SystemExit("[ERROR] This policy normalizes its observations, which is not supported here.")
    layers = sorted({int(k.split(".")[1]) for k in weights if k.startswith("mlp.")})

    nodes, params, x = [], [], "obs"
    for i in layers:
        for kind in ("weight", "bias"):
            params.append(numpy_helper.from_array(weights[f"mlp.{i}.{kind}"].numpy(), f"mlp.{i}.{kind}"))
        last = i == layers[-1]
        out = "actions" if last else f"linear_{i}"
        nodes.append(helper.make_node("Gemm", [x, f"mlp.{i}.weight", f"mlp.{i}.bias"], [out], transB=1))
        x = out
        if not last:
            nodes.append(helper.make_node("Elu", [x], [f"elu_{i}"]))
            x = f"elu_{i}"

    n_obs, n_act = weights[f"mlp.{layers[0]}.weight"].shape[1], weights[f"mlp.{layers[-1]}.weight"].shape[0]
    graph = helper.make_graph(
        nodes, "h1_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, n_obs])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, n_act])],
        params,
    )
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(proto)
    path.parent.mkdir(exist_ok=True)
    onnx.save(proto, path)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder under ./checkpoints")
    args = p.parse_args()
    run_dir = CHECKPOINTS_DIR / args.run
    path = run_dir / "exported" / "policy.onnx"
    if path.exists():
        raise SystemExit(f"[ERROR] {path} already exists.")
    export(latest_model(run_dir), path)
    print(f"[DONE] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
