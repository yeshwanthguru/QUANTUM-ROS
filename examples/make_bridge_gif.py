"""Draw docs/bridge_flow.gif: a schematic of one request through the ROS 2 bridge.

Schematic only. It shows the message flow from examples/ros_bridge_check.py through
quantum_planner, not the results of any run.

    python3 examples/make_bridge_gif.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "bridge_flow.gif"

NODES = {
    "client": (0.15, 0.5, "ros_bridge_check.py\n(client)"),
    "planner": (0.5, 0.5, "quantum_planner\n(node)"),
    "backend": (0.85, 0.5, "backend\n(QAOA or IBM)"),
}

# (sender, receiver, label, caption)
STEPS = [
    ("client", "planner", "/waypoint_request", "Client publishes a 3-robot cost matrix."),
    ("planner", "planner", "", "Fallback (greedy) is computed on every 20 Hz tick."),
    ("planner", "backend", "submit", "Gate allows a quantum call; the job is sent without blocking."),
    ("backend", "planner", "result", "Plan returns; the planner applies it only if it beat the fallback."),
    ("planner", "client", "/assignment", "Assignment is published back to the client."),
    ("client", "client", "", "Client compares the plan's cost with greedy and the optimum."),
]

FRAMES_PER_STEP = 6
SIZE = (9, 4.5)


def draw(step_index: int, pulse: float) -> Image.Image:
    fig, ax = plt.subplots(figsize=SIZE, dpi=110)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    for key, (x, y, label) in NODES.items():
        active = step_index < len(STEPS) and key in (STEPS[step_index][0], STEPS[step_index][1])
        face = "#dbe9f6" if active else "#f4f4f4"
        edge = "#1f5fa8" if active else "#888888"
        ax.add_patch(FancyBboxPatch((x - 0.1, y - 0.13), 0.2, 0.26,
                                    boxstyle="round,pad=0.01", fc=face, ec=edge, lw=2))
        ax.text(x, y, label, ha="center", va="center", fontsize=10)

    if step_index < len(STEPS):
        sender, receiver, label, caption = STEPS[step_index]
        if sender != receiver:
            x0, y0 = NODES[sender][0], NODES[sender][1]
            x1, y1 = NODES[receiver][0], NODES[receiver][1]
            # Arrow runs between box edges, offset vertically so both directions stay visible.
            offset = 0.06 if x1 > x0 else -0.06
            start = (x0 + (0.1 if x1 > x0 else -0.1), y0 + offset)
            end = (x1 - (0.1 if x1 > x0 else -0.1), y1 + offset)
            ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18,
                                         color="#1f5fa8", lw=2))
            ax.text((x0 + x1) / 2, 0.67, label,
                    ha="center", fontsize=9, color="#1f5fa8")
        else:
            ax.text(NODES[sender][0], NODES[sender][1] - 0.22, "(local step)",
                    ha="center", fontsize=9, color="#555555")
        ax.text(0.5, 0.12, caption, ha="center", fontsize=10.5)

    ax.text(0.5, 0.92, "ROS 2 bridge: one request, schematic", ha="center",
            fontsize=12, weight="bold")
    ax.text(0.99, 0.02, "schematic, no run results", ha="right", fontsize=7, color="#777777")

    fig.canvas.draw()
    rgba = fig.canvas.buffer_rgba()
    img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), rgba, "raw", "RGBA", 0, 1).convert("RGB")
    plt.close(fig)
    return img


def main() -> None:
    frames = []
    for i in range(len(STEPS)):
        for _ in range(FRAMES_PER_STEP):
            frames.append(draw(i, pulse=0.0))
    frames.append(draw(len(STEPS), pulse=0.0))
    frames[0].save(OUT, save_all=True, append_images=frames[1:],
                   duration=600, loop=0, optimize=False)
    print(f"wrote {OUT} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
