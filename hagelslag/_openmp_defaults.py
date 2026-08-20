"""OpenMP defaults applied before the native module is first imported.

Both defaults below cost several times the solver's throughput if left alone,
and neither is discoverable from the outside, so they are set here rather than
left to whoever runs a scene. An explicitly set environment variable always
wins -- these only fill in a value that is otherwise absent.

Measured on an 8-physical-core Ryzen 9 5900HS (16 logical), 40k particles,
DFSPH pressure solve:

    threads   1     2     4     6     8    12    16
    ms/step 372   186   119   108    97   107   291

    OMP_WAIT_POLICY   default: 263, 212, 958 ms (three runs)
                       active: 146, 143, 140 ms

The DFSPH pressure solve runs a persistent parallel region with roughly four
synchronisation points per Jacobi iteration, and takes tens of iterations per
step, so a step crosses hundreds of barriers. Under the default *passive* wait
policy every one of those can park and rewake the whole team, which is both
slow and wildly variable -- hence the 958 ms outlier above. Spinning instead
makes the runtime stable and several times faster.

The thread default matters just as much: OpenMP's own default is one thread per
*logical* CPU, which on any SMT machine lands on the worst point of the curve
(291 ms at 16 threads against 97 ms at 8). SPH kernels are memory-bound and
gain nothing from a sibling hyperthread while paying full contention for it.
"""

from __future__ import annotations

import os
import re


def physical_core_count() -> int | None:
    """Physical cores, or None when the topology cannot be determined."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        return None
    cores: set[tuple[str, str]] = set()
    physical_id = core_id = None
    for line in text.splitlines():
        if match := re.match(r"physical id\s*:\s*(\d+)", line):
            physical_id = match.group(1)
        elif match := re.match(r"core id\s*:\s*(\d+)", line):
            core_id = match.group(1)
        elif not line.strip():
            if physical_id is not None and core_id is not None:
                cores.add((physical_id, core_id))
            physical_id = core_id = None
    if physical_id is not None and core_id is not None:
        cores.add((physical_id, core_id))
    return len(cores) or None


def apply() -> dict[str, str]:
    """Fill in absent OpenMP settings. Returns what this call established."""
    applied: dict[str, str] = {}
    if "OMP_WAIT_POLICY" not in os.environ:
        os.environ["OMP_WAIT_POLICY"] = "active"
        applied["OMP_WAIT_POLICY"] = "active"
    if "OMP_NUM_THREADS" not in os.environ:
        cores = physical_core_count()
        if cores:
            os.environ["OMP_NUM_THREADS"] = str(cores)
            applied["OMP_NUM_THREADS"] = str(cores)
    return applied
