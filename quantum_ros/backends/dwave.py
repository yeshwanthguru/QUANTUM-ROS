"""D-Wave backend: submits the waypoint QUBO to any dimod sampler.

The QUBO is the same one QAOA uses (quantum_ros.qubo.build_qubo), so the two backends answer the same
question. The sampler is injected:

- default: dwave-neal's SimulatedAnnealingSampler, a classical sampler that runs locally. Nothing here
  reaches the D-Wave cloud, and no token is read.
- hardware: pass a dwave.system.DWaveSampler() yourself. That needs a D-Wave API token in your own
  environment (DWAVE_API_TOKEN, or the dwave config file). It is not run from this package, and its
  access uses the user's account and the QPU time allowance.

Like the other stand-in backends, latency is simulated: a result becomes ready `latency_s` after
submission, so the planner's deadline logic can be tested offline. Sampling itself runs synchronously.
Reverse annealing (warm start) is not implemented, so a warm_start raises.
"""

from typing import List, Optional

from quantum_ros.backends.base import Result
from quantum_ros.problem import Assignment, Instance
from quantum_ros.qubo import build_qubo, decode


def _default_sampler():
    try:
        from neal import SimulatedAnnealingSampler
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("the local D-Wave backend needs dwave-neal: pip install dwave-neal") from exc
    return SimulatedAnnealingSampler()


class DWaveQUBOBackend:
    def __init__(self, latency_s: float, sampler=None, num_reads: int = 128, seed: Optional[int] = None):
        self.latency_s = latency_s
        self.num_reads = num_reads
        self.seed = seed
        self._sampler = sampler if sampler is not None else _default_sampler()
        self.last_sampleset = None  # kept for logging: the raw dimod SampleSet of the most recent job
        self._pending: List[tuple] = []

    def submit(self, job_id: str, instance: Instance, now: float, warm_start=None) -> None:
        if warm_start is not None:
            raise NotImplementedError("warm start needs reverse annealing, which this backend does not do")
        import dimod

        qubo = build_qubo(instance)
        bqm = dimod.BinaryQuadraticModel(
            {q: float(a) for q, a in qubo.linear.items()},
            {(q, p): float(b) for (q, p), b in qubo.quadratic.items()},
            float(qubo.constant),
            dimod.BINARY,
        )
        kwargs = {"num_reads": self.num_reads}
        if self.seed is not None:
            kwargs["seed"] = self.seed
        sampleset = self._sampler.sample(bqm, **kwargs)
        self.last_sampleset = sampleset

        samples: List[Assignment] = []
        nq = qubo.num_qubits
        column = {v: i for i, v in enumerate(sampleset.variables)}
        for row, occurrences in zip(sampleset.record.sample, sampleset.record.num_occurrences):
            bits = [int(row[column[q]]) for q in range(nq)]
            assignment = decode(bits, instance.size)
            if assignment is None:
                continue
            samples.extend([assignment] * int(occurrences))
        # Best first, by the instance cost, as the other backends return them.
        from quantum_ros.problem import total_cost

        samples.sort(key=lambda a: total_cost(instance, a))
        self._pending.append((job_id, now + self.latency_s, tuple(samples)))

    def poll(self, now: float) -> List[Result]:
        done = [p for p in self._pending if p[1] <= now]
        self._pending = [p for p in self._pending if p[1] > now]
        return [Result(job_id=j, samples=s, finished_at=t) for j, t, s in done]
