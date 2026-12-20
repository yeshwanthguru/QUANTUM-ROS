"""QUBO encoding of waypoint assignment, and its conversion to an Ising cost operator for QAOA.

Variable x[r][w] = 1 means robot r takes waypoint w. Qubit index q = r * n + w.
A valid assignment has exactly one 1 in every row (robot) and every column (waypoint).

f(x) = sum c[r][w] x[r][w] + P * sum_rows (sum_w x - 1)^2 + P * sum_cols (sum_r x - 1)^2

Using x^2 = x, each constraint (S - 1)^2 equals  -sum x_i + 2 sum_{i<j} x_i x_j + 1.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple

from qiskit.quantum_info import SparsePauliOp

from quantum_ros.problem import Assignment, Instance


@dataclass(frozen=True)
class QUBO:
    n: int
    linear: Dict[int, float]
    quadratic: Dict[Tuple[int, int], float]  # keys are (q, p) with q < p
    constant: float
    penalty: float

    @property
    def num_qubits(self) -> int:
        return self.n * self.n

    def energy(self, bits: Sequence[int]) -> float:
        """f(x) for a bitstring given as x[q] for q = 0..n*n-1."""
        e = self.constant
        for q, a in self.linear.items():
            e += a * bits[q]
        for (q, p), b in self.quadratic.items():
            e += b * bits[q] * bits[p]
        return e


def build_qubo(instance: Instance, penalty: Optional[float] = None) -> QUBO:
    n = instance.size
    costs = instance.costs
    if penalty is None:
        spread = max(max(r) for r in costs) - min(min(r) for r in costs)
        penalty = spread + 1.0  # large enough that any violation costs more than it can save

    def q(r: int, w: int) -> int:
        return r * n + w

    linear: Dict[int, float] = {}
    quadratic: Dict[Tuple[int, int], float] = {}
    constant = 0.0

    for r in range(n):
        for w in range(n):
            linear[q(r, w)] = linear.get(q(r, w), 0.0) + costs[r][w]

    constraints = []
    for r in range(n):
        constraints.append([q(r, w) for w in range(n)])  # row: one waypoint per robot
    for w in range(n):
        constraints.append([q(r, w) for r in range(n)])  # column: one robot per waypoint

    for members in constraints:
        constant += penalty  # the +1
        for i in members:
            linear[i] = linear.get(i, 0.0) - penalty
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                i, j = sorted((members[a], members[b]))
                quadratic[(i, j)] = quadratic.get((i, j), 0.0) + 2.0 * penalty

    return QUBO(n=n, linear=linear, quadratic=quadratic, constant=constant, penalty=penalty)


def to_ising(qubo: QUBO) -> SparsePauliOp:
    """Substitute x_q = (1 - Z_q) / 2 to get a Pauli-Z operator whose eigenvalues equal f(x)."""
    num_q = qubo.num_qubits
    const = qubo.constant
    z: Dict[int, float] = {}
    zz: Dict[Tuple[int, int], float] = {}

    for q, a in qubo.linear.items():
        const += a / 2.0
        z[q] = z.get(q, 0.0) - a / 2.0
    for (q, p), b in qubo.quadratic.items():
        const += b / 4.0
        z[q] = z.get(q, 0.0) - b / 4.0
        z[p] = z.get(p, 0.0) - b / 4.0
        zz[(q, p)] = zz.get((q, p), 0.0) + b / 4.0

    labels, coeffs = [], []
    identity = "I" * num_q
    labels.append(identity)
    coeffs.append(const)
    for q, c in z.items():
        if abs(c) > 1e-12:
            labels.append(_label(num_q, (q,)))
            coeffs.append(c)
    for (q, p), c in zz.items():
        if abs(c) > 1e-12:
            labels.append(_label(num_q, (q, p)))
            coeffs.append(c)
    return SparsePauliOp(labels, coeffs)


def _label(num_q: int, qubits: Iterable[int]) -> str:
    chars = ["I"] * num_q
    for q in qubits:
        chars[num_q - 1 - q] = "Z"  # Qiskit labels are little-endian
    return "".join(chars)


def decode(bits: Sequence[int], n: int) -> Optional[Assignment]:
    """Return the assignment if bits form a valid one-hot matrix, otherwise None."""
    result = []
    for r in range(n):
        row = bits[r * n:(r + 1) * n]
        if sum(row) != 1:
            return None
        result.append(list(row).index(1))
    if sorted(result) != list(range(n)):
        return None
    return tuple(result)


def bits_from_bitstring(bitstring: str, num_q: int) -> list:
    """Qiskit bitstrings print qubit n-1 first. Return bits indexed by qubit."""
    s = bitstring.replace(" ", "")
    return [int(s[num_q - 1 - q]) for q in range(num_q)]
