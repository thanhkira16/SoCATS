"""Load a fixed-split chart-only network and its chart encoding."""
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/exit_consistency/frozen"))
from model import Net


def load_network(arm):
    if arm not in ("MOVE", "LIST", "JOINT"):
        raise ValueError("Expected MOVE, LIST or JOINT")
    folder = ROOT / "models"
    config = json.loads((folder / "networks.json").read_text())
    model = Net(arm, config["rescue"], config["width"])
    state = torch.load(folder / (arm.lower() + ".pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval(), config["charts"]


if __name__ == "__main__":
    for name in ("MOVE", "LIST", "JOINT"):
        network, charts = load_network(name)
        assert len(charts) == 10
        assert all(torch.isfinite(p).all() for p in network.parameters())
        print(name, sum(p.numel() for p in network.parameters()), "parameters")
