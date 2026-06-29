from __future__ import annotations

import pytest
import jax.numpy as jnp
from math import prod

from hagelslag.runtime.config import DamBreakConfig
from hagelslag.runtime.domain_decomposition import (
    DomainDecomposition,
    choose_domain_partitions,
    index_to_rank,
    rank_to_index,
)
from hagelslag.runtime.mpi import MpiRuntime


def test_choose_partitions_follows_domain_aspect_ratio() -> None:
    partitions = choose_domain_partitions(2, (1.0, 0.5, 0.5))
    assert partitions == (2, 1, 1)


def test_auto_partition_avoids_empty_fluid_half() -> None:
    cfg = DamBreakConfig(
        domain_max=(1.0, 1.0, 1.0),
        fluid_min=(0.1, 0.1, 0.1),
        fluid_max=(0.4, 0.9, 0.9),
        fluid_counts=(4, 4, 4),
    )
    runtime = MpiRuntime(enabled=True, rank=0, size=2, comm="dummy", mpi4jax="dummy")
    decomp = DomainDecomposition.from_config(cfg, runtime)
    assert decomp.partitions != (2, 1, 1)


def test_rank_index_round_trip() -> None:
    partitions = (2, 3, 4)
    for rank in range(prod(partitions)):
        index = rank_to_index(rank, partitions)
        assert index_to_rank(index, partitions) == rank


def test_domain_masks_are_half_open_except_global_upper_face() -> None:
    cfg = DamBreakConfig(
        domain_min=(0.0, 0.0, 0.0),
        domain_max=(1.0, 1.0, 1.0),
        mpi_domain_partitions=(2, 1, 1),
    )
    points = jnp.asarray(
        [
            [0.25, 0.5, 0.5],
            [0.5, 0.5, 0.5],
            [1.0, 0.5, 0.5],
        ],
        dtype=jnp.float32,
    )
    left = DomainDecomposition.from_config(
        cfg,
        MpiRuntime(enabled=True, rank=0, size=2, comm="dummy", mpi4jax="dummy"),
    )
    right = DomainDecomposition.from_config(
        cfg,
        MpiRuntime(enabled=True, rank=1, size=2, comm="dummy", mpi4jax="dummy"),
    )

    assert bool(jnp.array_equal(left.owned_mask(points), jnp.asarray([True, False, False])))
    assert bool(jnp.array_equal(right.owned_mask(points), jnp.asarray([False, True, True])))


def test_halo_width_must_cover_support_radius() -> None:
    with pytest.raises(ValueError, match="mpi_halo_width"):
        DamBreakConfig(particle_diameter=0.1, support_radius=0.2, mpi_halo_width=0.15)
