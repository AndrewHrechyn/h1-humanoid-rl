"""Draw the policy architecture for the README; layer sizes are read from a checkpoint.

    python scripts/make_arch_diagram.py     # writes assets/arch_policy.svg
"""

import sys
from html import escape
from pathlib import Path

import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
from common import CHECKPOINTS_DIR, latest_model  # noqa: E402

INK, INK2, LINE = "#191919", "#666666", "#9a9a9a"
BLUE, BLUE_BG = "#257de0", "#e8f1fc"
ORANGE, ORANGE_BG = "#f47230", "#fdeee6"
AQUA, AQUA_BG = "#00a888", "#e3f5f1"
GRAY_BG = "#f4f4f2"


class SVG:
    def __init__(self, w: int, h: int):
        self.w, self.h, self.el = w, h, []

    def text(self, x, y, t, size=12.5, col=INK2, anchor="start", weight="400"):
        self.el.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" '
                       f'fill="{col}">{escape(t)}</text>')

    def box(self, x, y, w, h, lines, fill="#ffffff", stroke=LINE, size=13):
        self.el.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" '
                       f'stroke-width="1.5"/>')
        y0 = y + h / 2 - (len(lines) - 1) * (size + 4) / 2 + size * 0.35
        for i, t in enumerate(lines):
            self.text(x + w / 2, y0 + i * (size + 4), t, size - (i > 0), INK2 if i else INK, "middle",
                      "400" if i else "600")

    def group(self, x, y, w, h, label):
        self.el.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="none" stroke="{LINE}" '
                       f'stroke-width="1.2" stroke-dasharray="6,4"/>')
        self.text(x + 12, y + 20, label, 12, INK2, weight="600")

    def arrow(self, *pts, dash=False):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        self.el.append(f'<path d="{d}" fill="none" stroke="{INK2}" stroke-width="1.6" marker-end="url(#a)"'
                       + (' stroke-dasharray="5,4"' if dash else "") + "/>")

    def save(self, path: Path, title: str):
        body = "\n".join(self.el)
        path.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" font-family="Segoe UI, Helvetica, Arial, sans-serif" role="img" '
            f'aria-label="{escape(title)}"><title>{escape(title)}</title><defs><marker id="a" viewBox="0 0 10 10" '
            f'refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" '
            f'fill="{INK2}"/></marker></defs><rect width="100%" height="100%" fill="#ffffff" rx="10"/>\n{body}\n</svg>\n',
            encoding="utf-8")


def sizes(weights: dict) -> tuple[list[int], int]:
    """Layer widths of an MLP and its number of weights and biases."""
    mats = [v for k, v in weights.items() if k.startswith("mlp.") and k.endswith("weight")]
    n = sum(v.numel() for k, v in weights.items() if k.startswith("mlp."))
    return [mats[0].shape[1]] + [m.shape[0] for m in mats], n


ckpt = torch.load(latest_model(CHECKPOINTS_DIR / "run_4096_envs"), map_location="cpu", weights_only=True)
actor, actor_n = sizes(ckpt["actor_state_dict"])
critic, critic_n = sizes(ckpt["critic_state_dict"])

s = SVG(1160, 660)
s.text(24, 34, f"H1 walking policy: an MLP with {actor_n:,} parameters", 18, INK, weight="700")

# ---- runs on the robot
s.group(16, 52, 1128, 330, "Control loop of the robot: policy.onnx plus the motor controller (tested in simulation only)")
s.box(32, 88, 232, 214, [
    f"Observation: {actor[0]} numbers", "pelvis linear velocity · 3", "pelvis angular velocity · 3", "gravity direction · 3",
    "command: vx, vy, turn rate · 3", "joint angles − default pose · 19", "joint velocities · 19", "previous action · 19",
], BLUE_BG, BLUE)
s.group(292, 112, 422, 166, "Actor MLP, 50 times per second")
mid = 206
x = 308
for i, n in enumerate(actor[1:-1]):
    s.box(x, mid - 34, 88, 68, [f"Linear {n}", "ELU"])
    if i:
        s.arrow((x - 12, mid), (x - 2, mid))
    x += 100
s.box(x, mid - 34, 90, 68, [f"Linear {actor[-1]}", "no activation"])
s.arrow((x - 12, mid), (x - 2, mid))
s.arrow((264, mid), (306, mid))
s.box(742, mid - 48, 172, 96, ["Joint targets", f"{actor[-1]} angles, rad", "default pose", "+ 0.5 × action"], ORANGE_BG, ORANGE)
s.arrow((698, mid), (740, mid))
s.box(942, mid - 48, 186, 96, ["PD motor control", "every physics step", "τ = kp · (target − q)", "− kd · q̇"], AQUA_BG, AQUA)
s.arrow((914, mid), (940, mid))
s.arrow((1035, mid + 48), (1035, 352), (148, 352), (148, 304))
s.text(590, 342, "the robot moves, sensors give the next observation", 12.5, INK2, "middle")
s.arrow((728, mid), (728, 322), (206, 322), (206, 304), dash=True)
s.text(590, 314, "the action is fed back as an input", 12, INK2, "middle")

# ---- training only
s.group(16, 398, 1128, 246, "Only during training (PPO)")
s.box(32, 434, 232, 76, ["Same observation", "+ noise on the sensor values"], BLUE_BG, BLUE)
s.box(306, 434, 408, 76, ["Critic MLP", " → ".join(str(n) for n in critic) + f", ELU · {critic_n:,} parameters"])
s.box(742, 434, 386, 76, ["Value V(s)", "expected future reward, baseline for GAE (λ 0.95)"])
s.arrow((264, 472), (304, 472))
s.arrow((714, 472), (740, 472))
s.box(32, 528, 1096, 100, [""], GRAY_BG)
s.text(52, 554, "Exploration", 13, INK, weight="600")
s.text(150, 554, "actions are sampled from a Gaussian: mean = actor output, one learned σ per joint. On the robot only the mean is used.")
s.text(52, 582, "Update", 13, INK, weight="600")
s.text(150, 582, "24 steps from each of 4,096 robots → 5 epochs × 4 mini-batches · clip 0.2 · γ 0.99 · entropy 0.01 · adaptive learning rate (KL 0.01)")
s.text(52, 610, "Delay variant", 13, INK, weight="600")
s.text(150, 610, "joint targets reach the motors 0–40 ms late; the network is the same and is not told the delay")

(PROJECT_DIR / "assets").mkdir(exist_ok=True)
s.save(PROJECT_DIR / "assets" / "arch_policy.svg", "H1 policy architecture: actor network, motor control loop and PPO critic")
