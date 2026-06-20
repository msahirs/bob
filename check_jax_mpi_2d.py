import argparse
import math
import os
import sys
import time
from functools import partial
from statistics import median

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


def parse_proc_grid(value):
    try:
        px_s, py_s = value.lower().split("x", 1)
        px, py = int(px_s), int(py_s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("process grid must be formatted as PXxPY") from exc
    if px <= 0 or py <= 0:
        raise argparse.ArgumentTypeError("process grid dimensions must be positive")
    if px * py != mpi_size:
        raise argparse.ArgumentTypeError(f"process grid {px}x{py} does not match {mpi_size} MPI ranks")
    return px, py


_early_parser = argparse.ArgumentParser(add_help=False)
_early_parser.add_argument("--proc-grid", type=parse_proc_grid, default=None)
_early_args, _remaining_argv = _early_parser.parse_known_args()
sys.argv = [sys.argv[0], *_remaining_argv]

nproc_x, nproc_y = _early_args.proc_grid or factor_grid(mpi_size)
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
}

TAG_NORTH = 101
TAG_SOUTH = 102
TAG_WEST = 103
TAG_EAST = 104


def exact_solution(x, y):
    return jnp.sin(jnp.pi * x) * jnp.cos(jnp.pi * (y - 0.5))


def build_q1_sparse_operator(local_nx, local_ny, hx, hy):
    """Build a fixed-width sparse Q1 stiffness matrix over the ghosted vector.

    The storage is ELLPACK-like: each owned row stores its nine nonzero column
    indices into the flattened ghosted field plus the corresponding values.
    Physical Dirichlet boundaries are represented by zero-valued ghost nodes.
    """
    ax = hy / hx
    ay = hx / hy
    diagonal = -((ax + ay) / 6.0)
    x_axis = (ay - 2.0 * ax) / 3.0
    y_axis = (ax - 2.0 * ay) / 3.0
    center = (4.0 / 3.0) * (ax + ay)
    row_values = jnp.asarray(
        [
            diagonal,
            x_axis,
            diagonal,
            y_axis,
            center,
            y_axis,
            diagonal,
            x_axis,
            diagonal,
        ],
        dtype=hx.dtype,
    )

    offsets_i = jnp.asarray([-1, -1, -1, 0, 0, 0, 1, 1, 1], dtype=jnp.int32)
    offsets_j = jnp.asarray([-1, 0, 1, -1, 0, 1, -1, 0, 1], dtype=jnp.int32)
    row_i = jnp.arange(1, local_nx + 1, dtype=jnp.int32)[:, None, None]
    row_j = jnp.arange(1, local_ny + 1, dtype=jnp.int32)[None, :, None]
    ghosted_ny = jnp.asarray(local_ny + 2, dtype=jnp.int32)
    cols = (row_i + offsets_i) * ghosted_ny + (row_j + offsets_j)
    vals = jnp.broadcast_to(row_values, cols.shape)
    return cols, vals


@jax.jit
def sparse_matvec_ghosted(ghosted, cols, vals):
    """Apply the explicit sparse operator to a ghosted local vector."""
    flat = jnp.ravel(ghosted)
    return jnp.sum(vals * flat[cols], axis=-1)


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
    hx = jnp.asarray(1.0 / (nx + 1), dtype=dtype)
    hy = jnp.asarray(1.0 / (ny + 1), dtype=dtype)
    ix = jnp.arange(start_x, start_x + local_nx + 2, dtype=dtype)
    iy = jnp.arange(start_y, start_y + local_ny + 2, dtype=dtype)
    x = ix[:, None] * hx
    y = iy[None, :] * hy
    exact_ghosted = exact_solution(x, y)
    sparse_cols, sparse_vals = build_q1_sparse_operator(local_nx, local_ny, hx, hy)
    load = sparse_matvec_ghosted(exact_ghosted, sparse_cols, sparse_vals)
    return load, exact_ghosted[1:-1, 1:-1], hx, hy, sparse_cols, sparse_vals


def _sendrecv_or_zero(send_arr, recv_arr, peer, *, sendtag, recvtag):
    if peer == MPI.PROC_NULL:
        return jnp.zeros_like(recv_arr)
    return mpi4jax.sendrecv(
        send_arr,
        recv_arr,
        source=peer,
        dest=peer,
        sendtag=sendtag,
        recvtag=recvtag,
        comm=mpi_comm,
    )


@jax.jit
def exchange_ghosts(interior):
    """Return a local FE vector with the one-layer MPI halo filled."""
    out = jnp.pad(interior, ((1, 1), (1, 1)))

    top = _sendrecv_or_zero(
        interior[0, :],
        jnp.empty_like(interior[0, :]),
        neighbors["north"],
        sendtag=TAG_NORTH,
        recvtag=TAG_SOUTH,
    )
    bottom = _sendrecv_or_zero(
        interior[-1, :],
        jnp.empty_like(interior[-1, :]),
        neighbors["south"],
        sendtag=TAG_SOUTH,
        recvtag=TAG_NORTH,
    )
    out = out.at[0, 1:-1].set(top)
    out = out.at[-1, 1:-1].set(bottom)

    left = _sendrecv_or_zero(
        out[:, 1],
        jnp.empty_like(out[:, 1]),
        neighbors["west"],
        sendtag=TAG_WEST,
        recvtag=TAG_EAST,
    )
    right = _sendrecv_or_zero(
        out[:, -2],
        jnp.empty_like(out[:, -2]),
        neighbors["east"],
        sendtag=TAG_EAST,
        recvtag=TAG_WEST,
    )
    out = out.at[:, 0].set(left)
    out = out.at[:, -1].set(right)
    return out


@jax.jit
def distributed_fe_apply(interior, sparse_cols, sparse_vals):
    return sparse_matvec_ghosted(exchange_ghosts(interior), sparse_cols, sparse_vals)


@jax.jit
def global_dot(a, b):
    local = jnp.sum(a * b)
    return mpi4jax.allreduce(local, op=MPI.SUM, comm=mpi_comm)


@partial(jax.jit, static_argnums=(3,))
def distributed_cg(load, sparse_cols, sparse_vals, iters):
    """Sparse distributed FE CG: one halo exchange and two reductions per iteration."""
    x = jnp.zeros_like(load)
    r = load
    p = r
    rs = global_dot(r, r)

    def body(_, state):
        x, r, p, rs = state
        ap = distributed_fe_apply(p, sparse_cols, sparse_vals)
        denom = global_dot(p, ap)
        active = (rs > 0.0) & (denom != 0.0)
        alpha = jnp.where(active, rs / denom, 0.0)
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = global_dot(r, r)
        beta = jnp.where((rs > 0.0) & active, rs_new / rs, 0.0)
        p = r + beta * p
        return x, r, p, rs_new

    x, r, _p, rs = jax.lax.fori_loop(0, iters, body, (x, r, p, rs))
    return x, jnp.sqrt(rs)


@partial(jax.jit, static_argnums=(3,))
def repeated_sparse_apply(x, sparse_cols, sparse_vals, iters):
    """Sparse FE apply benchmark: halo exchanges only, no per-iteration reductions."""
    def body(_, v):
        return v - 0.1 * distributed_fe_apply(v, sparse_cols, sparse_vals)

    return jax.lax.fori_loop(0, iters, body, x)


def interface_unknowns(local_nx, local_ny):
    row_halos = int(neighbors["north"] != MPI.PROC_NULL) + int(neighbors["south"] != MPI.PROC_NULL)
    col_halos = int(neighbors["west"] != MPI.PROC_NULL) + int(neighbors["east"] != MPI.PROC_NULL)
    corner_duplicates = row_halos * col_halos
    return row_halos * local_ny + col_halos * local_nx - corner_duplicates


def resolve_global_shape(args):
    if (args.local_nx is None) != (args.local_ny is None):
        raise ValueError("--local-nx and --local-ny must be provided together")
    if args.local_nx is not None:
        if args.local_nx <= 0 or args.local_ny <= 0:
            raise ValueError("local grid dimensions must be positive")
        return args.local_nx * nproc_x, args.local_ny * nproc_y
    return args.nx, args.ny


def run(nx, ny, iters, repeats, mode):
    load, exact, hx, hy, sparse_cols, sparse_vals = build_local_fields(nx, ny)
    cell_area = hx * hy
    local_nx, local_ny, _start_x, _start_y = local_shape_and_offset(nx, ny)

    if mode == "solve":
        run_kernel = lambda: distributed_cg(load, sparse_cols, sparse_vals, iters)
    elif mode == "apply":
        run_kernel = lambda: (repeated_sparse_apply(exact, sparse_cols, sparse_vals, iters), jnp.asarray(0.0, dtype=exact.dtype))
    else:
        raise ValueError(f"unknown mode: {mode}")

    u, res = run_kernel()
    u.block_until_ready()
    mpi_comm.Barrier()

    times = []
    for _ in range(repeats):
        mpi_comm.Barrier()
        t0 = time.perf_counter()
        u, res = run_kernel()
        u.block_until_ready()
        mpi_comm.Barrier()
        times.append(time.perf_counter() - t0)

    apply_residual = distributed_fe_apply(exact, sparse_cols, sparse_vals) - load
    apply_err_l2 = jnp.sqrt(cell_area * global_dot(apply_residual, apply_residual))
    if mode == "solve":
        result_norm_l2 = jnp.sqrt(cell_area * global_dot(u - exact, u - exact))
    else:
        result_norm_l2 = jnp.sqrt(cell_area * global_dot(u, u))
    apply_err_l2.block_until_ready()
    result_norm_l2.block_until_ready()

    interface_count = interface_unknowns(local_nx, local_ny)
    return (
        local_nx,
        local_ny,
        interface_count,
        local_nx * local_ny - interface_count,
        min(times),
        float(median(times)),
        float(res),
        float(result_norm_l2),
        float(apply_err_l2),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--proc-grid", type=parse_proc_grid, default=(nproc_x, nproc_y))
    parser.add_argument("--nx", type=int, default=128)
    parser.add_argument("--ny", type=int, default=128)
    parser.add_argument("--local-nx", type=int, default=None)
    parser.add_argument("--local-ny", type=int, default=None)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--mode", choices=("solve", "apply"), default="solve")
    args = parser.parse_args()

    nx, ny = resolve_global_shape(args)
    local_nx, local_ny, n_interface, n_interior, best, med, res, norm, apply_err = run(
        nx,
        ny,
        args.iters,
        args.repeats,
        args.mode,
    )
    if mpi_rank == 0:
        kernel = (
            f"distributed sparse FE CG {args.iters} iterations"
            if args.mode == "solve"
            else f"distributed sparse FE apply {args.iters} iterations"
        )
        print(
            f"{nproc_x}x{nproc_y} MPI grid | "
            f"{local_nx}x{local_ny} local unknowns/rank | "
            f"{n_interface} interface + {n_interior} private unknowns/rank | "
            f"{kernel} | "
            f"best {best:.6f}s | "
            f"median {med:.6f}s | "
            f"res {res:.3e} | "
            f"{'L2 err' if args.mode == 'solve' else 'L2 norm'} {norm:.3e} | "
            f"apply err {apply_err:.3e}"
        )


if __name__ == "__main__":
    main()
