"""Bloch spheres and performance dashboards for QAOA runs.

Bloch spheres show each qubit's reduced state after the QAOA circuit with the optimised
angles. They are exact, from the statevector, so they show the ideal (noise-free) state.
Dashboards plot benchmark rows from BenchmarkLog or run_qaoa_benchmark.
"""

from pathlib import Path
from typing import Sequence, Union

import matplotlib

matplotlib.use("Agg")  # headless: save files, never open windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from qiskit.circuit.library import QAOAAnsatz  # noqa: E402
from qiskit.quantum_info import DensityMatrix, Pauli, Statevector, partial_trace  # noqa: E402
from qiskit.visualization.bloch import Bloch  # noqa: E402

from quantum_ros.problem import Instance  # noqa: E402
from quantum_ros.qaoa import QAOAResult  # noqa: E402
from quantum_ros.qubo import build_qubo, to_ising  # noqa: E402


def reduced_bloch_vector(state: Statevector, qubit: int) -> np.ndarray:
    """Bloch vector (x, y, z) of one qubit, traced out from the full state."""
    n = state.num_qubits
    others = [q for q in range(n) if q != qubit]
    rho = partial_trace(state, others) if others else DensityMatrix(state)
    return np.array([rho.expectation_value(Pauli(p)).real for p in ("X", "Y", "Z")])


def qaoa_state(instance: Instance, result: QAOAResult, reps: int) -> Statevector:
    """Ideal statevector of the QAOA ansatz at the optimised angles."""
    qubo = build_qubo(instance)
    ansatz = QAOAAnsatz(cost_operator=to_ising(qubo), reps=reps).decompose(reps=3)
    return Statevector(ansatz.assign_parameters(list(result.params)))


def plot_bloch_grid(state: Statevector, path: Union[str, Path], qubits: Sequence[int] = (),
                    title: str = "Qubit states after QAOA (ideal)") -> Path:
    """Save one Bloch sphere per qubit in a grid. Default: every qubit, up to 9."""
    chosen = list(qubits) or list(range(min(state.num_qubits, 9)))
    cols = min(3, len(chosen))
    rows = int(np.ceil(len(chosen) / cols))
    fig = plt.figure(figsize=(4.2 * cols, 4.2 * rows))
    for i, q in enumerate(chosen):
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        b = Bloch(axes=ax)
        b.add_vectors(reduced_bloch_vector(state, q))
        b.render(title=f"q{q}")
    fig.suptitle(title)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_dashboard(rows: Sequence[dict], path: Union[str, Path], title: str = "QUANTUM-ROS benchmark") -> Path:
    """Three panels: approximation ratio per episode, valid-sample fraction, gain over greedy.

    rows: dicts with keys 'episode', 'label' (e.g. 'greedy', 'qaoa_ideal', 'qaoa_noisy'),
          'approx_ratio', 'valid_fraction' (may be None), 'gain_over_greedy'.
    """
    labels = sorted({r["label"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    for lab in labels:
        sub = [r for r in rows if r["label"] == lab]
        eps = [r["episode"] for r in sub]
        ar = [r["approx_ratio"] if r["approx_ratio"] is not None else np.nan for r in sub]
        axes[0].plot(eps, ar, marker="o", label=lab)
        gains = [r["gain_over_greedy"] for r in sub]
        axes[2].plot(eps, gains, marker="o", label=lab)

    for lab in labels:
        sub = [r for r in rows if r["label"] == lab and r["valid_fraction"] is not None]
        if sub:
            axes[1].plot([r["episode"] for r in sub], [r["valid_fraction"] for r in sub], marker="o", label=lab)

    axes[0].set(title="Approximation ratio (1 = optimal)", xlabel="episode", ylim=(0, 1.05))
    axes[1].set(title="Valid one-hot samples", xlabel="episode", ylim=(0, 1.05))
    axes[2].set(title="Gain over greedy (fraction)", xlabel="episode")
    axes[2].axhline(0, color="gray", lw=0.8)
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
