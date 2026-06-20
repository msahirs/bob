import argparse
import math
import os
import time
from statistics import median
from functools import partial

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPI4JAX_NO_WARN_JAX_VERSION", "1")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
)
os.environ.setdefault("OMP_NUM_THREADS", "1")

from mpi4py import MPI

mpi_comm = MPI.COMM_WORLD
mpi_rank = mpi_comm.Get_rank()
mpi_size = mpi_comm.Get_size()

import jax

jax.config.update("jax_enable_x64", os.environ.get("CHECK_JAX_X64", "1") != "0")

import jax.numpy as jnp
import mpi4jax


def factor_grid(size):
    px = int(math.sqrt(size))
    while size % px:
        px -= 1
    return px, size // px


nproc_x, nproc_y = factor_grid(mpi_size)
proc_idx = (mpi_rank // nproc_y, mpi_rank % nproc_y)


def rank_of(ix, iy):
    if ix < 0 or ix >= nproc_x or iy < 0 or iy >= nproc_y:
        return MPI.PROC_NULL
    return ix * nproc_y + iy


neighbors = {
    "north": rank_of(proc_idx[0] - 1, proc_idx[1]),
    "south": rank_of(proc_idx[0] + 1, proc_idx[1]),
    "west": rank_of(proc_idx[0], proc_idx[1] - 1),
    "east": rank_of(proc_idx[0], proc_idx[1] + 1),
    "northwest": rank_of(proc_idx[0] - 1, proc_idx[1] - 1),
    "northeast": rank_of(proc_idx[0] - 1, proc_idx[1] + 1),
    "southwest": rank_of(proc_idx[0] + 1, proc_idx[1] - 1),
    "southeast": rank_of(proc_idx[0] + 1, proc_idx[1] + 1),
}


def exact_solution(x, y):
    return jnp.sin(jnp.pi * x) * jnp.cos(jnp.pi * (y - 0.5))


def q1_fe_stiffness_apply_ghosted(u):
    """Apply assembled Q1 finite-element stiffness on a structured quad mesh."""
    center = u[1:-1, 1:-1]
    neighbor_sum = (
        u[:-2, :-2]
        + u[:-2, 1:-1]
        + u[:-2, 2:]
        + u[1:-1, :-2]
        + u[1:-1, 2:]
        + u[2:, :-2]
        + u[2:, 1:-1]
        + u[2:, 2:]
    )
    return (8.0 / 3.0) * center - (1.0 / 3.0) * neighbor_sum


def q1_fe_stiffness_apply_local_dirichlet(u):
    """Apply the rank-local FE block with zero values outside this rank."""
    return q1_fe_stiffness_apply_ghosted(jnp.pad(u, ((1, 1), (1, 1))))


def local_shape_and_offset(nx, ny):
    if nx % nproc_x or ny % nproc_y:
        raise ValueError(f"nx, ny must divide MPI grid {nproc_x}x{nproc_y}")
    local_nx = nx // nproc_x
    local_ny = ny // nproc_y
    ix, iy = proc_idx
    return local_nx, local_ny, ix * local_nx, iy * local_ny


def build_local_fields(nx, ny):
    local_nx, local_ny, start_x, start_y = local_shape_and_offset(nx, ny)
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    h = jnp.asarray(1.0 / (nx + 1), dtype=dtype)
    ix = jnp.arange(start_x, start_x + local_nx + 2, dtype=dtype)
    iy = jnp.arange(start_y, start_y + local_ny + 2, dtype=dtype)
    x = ix[:, None] * h
    y = iy[None, :] * h
    exact_ghosted = exact_solution(x, y)
    return q1_fe_stiffness_apply_ghosted(exact_ghosted), exact_ghosted[1:-1, 1:-1]


def build_domain_masks(local_nx, local_ny):
    """Return masks for MPI-coupled interface nodes and private local nodes."""
    interface = [[False for _ in range(local_ny)] for _ in range(local_nx)]

    if neighbors["north"] != MPI.PROC_NULL:
        interface[0] = [True for _ in range(local_ny)]
    if neighbors["south"] != MPI.PROC_NULL:
        interface[-1] = [True for _ in range(local_ny)]
    if neighbors["west"] != MPI.PROC_NULL:
        for row in interface:
            row[0] = True
    if neighbors["east"] != MPI.PROC_NULL:
        for row in interface:
            row[-1] = True

    interface = jnp.asarray(interface)
    return interface, jnp.logical_not(interface)


def _sendrecv_or_zero(send_arr, recv_arr, peer):
    if peer == MPI.PROC_NULL:
        return jnp.zeros_like(recv_arr)
    return mpi4jax.sendrecv(send_arr, recv_arr, source=peer, dest=peer, comm=mpi_comm)


@jax.jit
def exchange_ghosts(interior):
    """Return local array with a one-node ghost layer around interior."""
    out = jnp.pad(interior, ((1, 1), (1, 1)))
    top = _sendrecv_or_zero(interior[0, :], jnp.empty_like(interior[0, :]), neighbors["north"])
    bottom = _sendrecv_or_zero(interior[-1, :], jnp.empty_like(interior[-1, :]), neighbors["south"])
    left = _sendrecv_or_zero(interior[:, 0], jnp.empty_like(interior[:, 0]), neighbors["west"])
    right = _sendrecv_or_zero(interior[:, -1], jnp.empty_like(interior[:, -1]), neighbors["east"])
    nw = _sendrecv_or_zero(interior[0, 0], jnp.empty_like(interior[0, 0]), neighbors["northwest"])
    ne = _sendrecv_or_zero(interior[0, -1], jnp.empty_like(interior[0, -1]), neighbors["northeast"])
    sw = _sendrecv_or_zero(interior[-1, 0], jnp.empty_like(interior[-1, 0]), neighbors["southwest"])
    se = _sendrecv_or_zero(interior[-1, -1], jnp.empty_like(interior[-1, -1]), neighbors["southeast"])
    out = out.at[0, 1:-1].set(top)
    out = out.at[-1, 1:-1].set(bottom)
    out = out.at[1:-1, 0].set(left)
    out = out.at[1:-1, -1].set(right)
    out = out.at[0, 0].set(nw)
    out = out.at[0, -1].set(ne)
    out = out.at[-1, 0].set(sw)
    out = out.at[-1, -1].set(se)
    return out


@jax.jit
def distributed_fe_apply(interior):
    return q1_fe_stiffness_apply_ghosted(exchange_ghosts(interior))


@jax.jit
def global_dot(a, b):
    local = jnp.sum(a * b)
    return mpi4jax.allreduce(local, op=MPI.SUM, comm=mpi_comm)


@jax.jit
def global_masked_dot(a, b, mask):
    local = jnp.sum(jnp.where(mask, a * b, 0.0))
    return mpi4jax.allreduce(local, op=MPI.SUM, comm=mpi_comm)


@partial(jax.jit, static_argnums=(2,))
def local_fe_cg(rhs, active_mask, iters):
    """Solve a rank-local FE block approximately, with no MPI communication."""
    rhs = jnp.where(active_mask, rhs, 0.0)
    x = jnp.zeros_like(rhs)
    r = rhs
    p = r
    rs = jnp.sum(r * r)

    def body(_, state):
        x, r, p, rs = state
        ap = jnp.where(active_mask, q1_fe_stiffness_apply_local_dirichlet(p), 0.0)
        denom = jnp.sum(p * ap)
        active = (rs > 0.0) & (denom != 0.0)
        alpha = jnp.where(active, rs / denom, 0.0)
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = jnp.sum(r * r)
        beta = jnp.where((rs > 0.0) & active, rs_new / rs, 0.0)
        p = r + beta * p
        return x, r, p, rs_new

    x, _r, _p, _rs = jax.lax.fori_loop(0, iters, body, (x, r, p, rs))
    return jnp.where(active_mask, x, 0.0)


@partial(jax.jit, static_argnums=(3,))
def schur_rhs(load, interface_mask, interior_mask, local_iters):
    """Build b_B - A_BI A_II^-1 b_I for interface-only CG."""
    interior = local_fe_cg(jnp.where(interior_mask, load, 0.0), interior_mask, local_iters)
    residual = load - distributed_fe_apply(interior)
    return jnp.where(interface_mask, residual, 0.0)


@partial(jax.jit, static_argnums=(3,))
def schur_apply(interface_values, interface_mask, interior_mask, local_iters):
    """Apply the interface Schur complement with local interior elimination."""
    interface_values = jnp.where(interface_mask, interface_values, 0.0)
    interior_rhs = -jnp.where(
        interior_mask,
        q1_fe_stiffness_apply_local_dirichlet(interface_values),
        0.0,
    )
    interior = local_fe_cg(interior_rhs, interior_mask, local_iters)
    full_field = interface_values + interior
    return jnp.where(interface_mask, distributed_fe_apply(full_field), 0.0)


@partial(jax.jit, static_argnums=(3, 4))
def distributed_schur_cg(
    load,
    interface_mask,
    interior_mask,
    interface_iters,
    local_iters,
):
    """Solve by keeping MPI CG on the smaller subdomain-interface problem."""
    rhs = schur_rhs(load, interface_mask, interior_mask, local_iters)
    x = jnp.zeros_like(load)
    r = rhs
    p = r
    rs = global_masked_dot(r, r, interface_mask)

    def body(_, state):
        x, r, p, rs = state
        ap = schur_apply(p, interface_mask, interior_mask, local_iters)
        denom = global_masked_dot(p, ap, interface_mask)
        active = (rs > 0.0) & (denom != 0.0)
        alpha = jnp.where(active, rs / denom, 0.0)
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = global_masked_dot(r, r, interface_mask)
        beta = jnp.where((rs > 0.0) & active, rs_new / rs, 0.0)
        p = r + beta * p
        return x, r, p, rs_new

    interface, _r, _p, _rs = jax.lax.fori_loop(0, interface_iters, body, (x, r, p, rs))

    interior_rhs = jnp.where(
        interior_mask,
        load - q1_fe_stiffness_apply_local_dirichlet(interface),
        0.0,
    )
    interior = local_fe_cg(interior_rhs, interior_mask, local_iters)
    solution = jnp.where(interface_mask, interface, interior)
    residual = load - distributed_fe_apply(solution)
    return solution, jnp.sqrt(global_dot(residual, residual))


@partial(jax.jit, static_argnums=(1,))
def distributed_cg(load, iters):
    x = jnp.zeros_like(load)
    r = load - distributed_fe_apply(x)
    p = r
    rs = global_dot(r, r)

    def body(_, state):
        x, r, p, rs = state
        ap = distributed_fe_apply(p)
        alpha = rs / global_dot(p, ap)
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = global_dot(r, r)
        beta = rs_new / rs
        p = r + beta * p
        return x, r, p, rs_new

    x, r, _p, rs = jax.lax.fori_loop(0, iters, body, (x, r, p, rs))
    return x, jnp.sqrt(rs)


def run(nx, ny, method, iters, interface_iters, local_iters, repeats):
    load, exact = build_local_fields(nx, ny)
    h = 1.0 / (nx + 1)
    local_nx, local_ny, _start_x, _start_y = local_shape_and_offset(nx, ny)
    interface_mask, interior_mask = build_domain_masks(local_nx, local_ny)

    if method == "cg":
        solve = lambda: distributed_cg(load, iters)
    elif method == "schur":
        solve = lambda: distributed_schur_cg(
            load,
            interface_mask,
            interior_mask,
            interface_iters,
            local_iters,
        )
    else:
        raise ValueError(f"unknown method: {method}")

    u, res = solve()
    u.block_until_ready()
    mpi_comm.Barrier()

    times = []
    for _ in range(repeats):
        mpi_comm.Barrier()
        t0 = time.perf_counter()
        u, res = solve()
        u.block_until_ready()
        mpi_comm.Barrier()
        times.append(time.perf_counter() - t0)

    err2 = h * h * global_dot(u - exact, u - exact)
    err_l2 = jnp.sqrt(err2)
    err_l2.block_until_ready()
    interface_unknowns = int(interface_mask.sum())
    interior_unknowns = int(interior_mask.sum())
    return (
        local_nx,
        local_ny,
        interface_unknowns,
        interior_unknowns,
        min(times),
        float(median(times)),
        float(res),
        float(err_l2),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nx", type=int, default=128)
    parser.add_argument("--ny", type=int, default=128)
    parser.add_argument("--method", choices=("schur", "cg"), default="schur")
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--interface-iters", type=int, default=80)
    parser.add_argument("--local-iters", type=int, default=80)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    local_nx, local_ny, n_interface, n_interior, best, med, res, err = run(
        args.nx,
        args.ny,
        args.method,
        args.iters,
        args.interface_iters,
        args.local_iters,
        args.repeats,
    )
    if mpi_rank == 0:
        solver = (
            f"CG {args.iters} iterations"
            if args.method == "cg"
            else f"Schur interface CG {args.interface_iters} iterations, local FE CG {args.local_iters} iterations"
        )
        print(
            f"{nproc_x}x{nproc_y} MPI grid | "
            f"{local_nx}x{local_ny} local unknowns/rank | "
            f"{n_interface} interface + {n_interior} local unknowns/rank | "
            f"{solver} | "
            f"best {best:.6f}s | "
            f"median {med:.6f}s | "
            f"res {res:.3e} | "
            f"L2 err {err:.3e}"
        )


if __name__ == "__main__":
    main()
