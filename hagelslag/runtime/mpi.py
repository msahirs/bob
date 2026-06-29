from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any


def _local_rank_from_env(global_rank: int) -> int:
    for name in (
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "MPI_LOCALRANKID",
        "MV2_COMM_WORLD_LOCAL_RANK",
        "SLURM_LOCALID",
    ):
        value = os.environ.get(name)
        if value is not None:
            return int(value)
    return int(global_rank)


@dataclass(frozen=True, slots=True)
class MpiRuntime:
    enabled: bool = False
    rank: int = 0
    size: int = 1
    local_rank: int = 0
    comm: Any | None = None
    mpi4jax: Any | None = None
    mpi: Any | None = None

    @classmethod
    def serial(cls) -> "MpiRuntime":
        return cls()

    @classmethod
    def create(cls, *, required: bool = False) -> "MpiRuntime":
        try:
            from mpi4py import MPI
        except Exception:
            if required:
                raise RuntimeError("mpi4py is required because MPI mode was requested")
            return cls.serial()

        comm = MPI.COMM_WORLD
        rank = int(comm.Get_rank())
        size = int(comm.Get_size())
        if size <= 1 and not required:
            return cls(enabled=False, rank=rank, size=size, local_rank=_local_rank_from_env(rank), comm=comm, mpi=MPI)

        try:
            os.environ.setdefault("MPI4JAX_NO_WARN_JAX_VERSION", "1")
            import mpi4jax
        except Exception as exc:
            if required or size > 1:
                raise RuntimeError("mpi4jax is required for distributed JAX communication") from exc
            return cls(enabled=False, rank=rank, size=size, local_rank=_local_rank_from_env(rank), comm=comm, mpi=MPI)

        return cls(
            enabled=size > 1 or required,
            rank=rank,
            size=size,
            local_rank=_local_rank_from_env(rank),
            comm=comm,
            mpi4jax=mpi4jax,
            mpi=MPI,
        )

    @property
    def is_root(self) -> bool:
        return self.rank == 0

    @property
    def proc_null(self) -> int:
        if self.mpi is None:
            return -2
        return int(self.mpi.PROC_NULL)

    def barrier(self) -> None:
        if self.comm is not None and self.size > 1:
            self.comm.Barrier()

    def allreduce_min(self, value):
        if self.comm is None or self.size <= 1:
            return value
        return self.comm.allreduce(value, op=self.mpi.MIN)

    def allreduce_max(self, value):
        if self.comm is None or self.size <= 1:
            return value
        return self.comm.allreduce(value, op=self.mpi.MAX)

    def allreduce_sum(self, value):
        if self.comm is None or self.size <= 1:
            return value
        return self.comm.allreduce(value, op=self.mpi.SUM)


def root_print(runtime: MpiRuntime, *args, **kwargs) -> None:
    if runtime.is_root:
        print(*args, **kwargs)
