from quantum_ros.problem import Instance
from quantum_ros.qaoa import solve_qaoa
from quantum_ros.viz import plot_bloch_grid, plot_dashboard, qaoa_state


def _inst():
    return Instance(((1.0, 2.0, 9.0), (2.0, 9.0, 1.0), (9.0, 1.0, 2.0)))


def test_bloch_grid_writes_png(tmp_path):
    inst = _inst()
    res = solve_qaoa(inst, reps=1, shots=64, maxiter=10, seed=0)
    state = qaoa_state(inst, res, reps=1)
    out = plot_bloch_grid(state, tmp_path / "bloch.png")
    assert out.exists() and out.stat().st_size > 1000


def test_dashboard_writes_png(tmp_path):
    rows = [
        dict(episode=0, label="greedy", approx_ratio=1.0, valid_fraction=None, gain_over_greedy=0.0),
        dict(episode=0, label="qaoa_ideal", approx_ratio=0.9, valid_fraction=0.05, gain_over_greedy=0.02),
        dict(episode=1, label="qaoa_ideal", approx_ratio=1.0, valid_fraction=0.0, gain_over_greedy=0.0),
    ]
    out = plot_dashboard(rows, tmp_path / "dash.png")
    assert out.exists() and out.stat().st_size > 1000
