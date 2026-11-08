# stackdemo

A small Fortran demonstrator of an **extensible GPU stack** built on the CUDA virtual memory
management (VMM) API, used from **OpenACC** code, with **CUDA graphs** and **CUDA-aware MPI**.

The demonstrator shows three things:

- arrays on the stack keep their addresses while the stack grows;
- a CUDA graph captured once stays valid when the stack grows, and can be replayed;
- arrays that straddle two physical allocations can be sent and received with CUDA-aware MPI
  between nodes. This needs DMA-BUF and UCX 1.23 or later with
  [openucx/ucx#12186](https://github.com/openucx/ucx/pull/12186) (see [Requirements](#requirements)).

## The stack (`stack_mod.F90`)

```fortran
USE STACK_MOD
REAL, POINTER :: X (:)

CALL STACK_ALLOC (X, N)     ! X points to N elements of device memory, usable in OpenACC regions
!$ACC PARALLEL LOOP PRESENT (X)
...
CALL STACK_FREE (X)         ! LIFO: X must be the last array allocated
...
CALL STACK_FINAL            ! releases everything (the stack must be empty)
```

How it works:

- **Address reservation.** On the first `STACK_ALLOC`, the stack reserves a large range of device
  addresses (`RESERVE`, 16 GiB) with `cuMemAddressReserve`. This uses no memory.
- **On-demand mapping.** Physical memory is mapped into the range when the top of the stack
  passes the end of the mapped part. It comes `CHUNK` bytes (64 MiB) at a time, each chunk a
  physical allocation of its own (`cuMemCreate`, `cuMemMap`, `cuMemSetAccess`).
- **Addresses never move.** Chunks are mapped one after the other in the reserved range, so
  existing arrays keep their addresses when the stack grows. Device pointers held elsewhere stay
  valid, for example in CUDA graphs or in MPI registration caches.
- **Chunks are kept.** `STACK_FREE` keeps the chunks mapped, and later allocations reuse them.
  `STACK_FINAL` unmaps the chunks and frees the address range.
- **Arrays crossing chunks.** An array may cross a chunk boundary. It is contiguous in device
  addresses but spans two physical allocations; `STACK_ALLOC` says so.
- **OpenACC.** The stack keeps a host *mirror* of the reserved range, and declares it to OpenACC
  once with `acc_map_data`. The arrays returned are host pointers into the mirror, so
  `PRESENT (X)`, `UPDATE HOST (X)` and `HOST_DATA USE_DEVICE (X)` work as for any OpenACC
  array. The mirror is only touched by host copies (`UPDATE HOST`), so the system does not back
  the rest of it with memory.
- **GPUDirect RDMA.** Chunks are created with `gpuDirectRDMACapable = 1`, so MPI can transfer
  them directly between the GPU and the network card.

Limitations: rank-1 default `REAL` arrays only; LIFO only; one stack per process; not
thread-safe; at most `MAXDEPTH` (1000) live arrays. Set `LVERBOSE = .FALSE.` to silence the
messages.

## The demonstrator (`stack_demo.F90`)

It runs on 2 MPI ranks, with one GPU each.

0. **Warm-up.** A series of 5 arrays of various sizes is allocated, filled on the GPU and freed
   in reverse order. The stack maps 5 chunks (320 MiB), which it keeps.
1. **Allocation.** `A`, `B` and `R` are allocated in memory already mapped, at other offsets than
   the arrays of step 0. `B` and `R` each cross a chunk boundary.
2. **Capture.** Two OpenACC kernels (`A = A + 1`, `B = B + 1`), launched on async queue 1, are
   captured into a CUDA graph. The capture runs on the CUDA stream of that queue
   (`acc_get_cuda_stream`). The graph is instantiated once.
3. **Replay and exchange.** The graph is replayed twice. Each rank then sends `B` to the other
   one, which receives it in `R` (`MPI_Sendrecv` on device addresses, through
   `HOST_DATA USE_DEVICE`). `A` and `R` are checked on the host.
4. **Growth.** A 190 MiB array is allocated, so the stack maps new chunks. Then `R2` is
   allocated, crossing another chunk boundary.
5. **Replay after growth.** The same graph is replayed 3 more times, without capturing it again:
   `A` and `B` have not moved. `B` is exchanged into `R2`, and the values are checked again.
6. **Release.** Everything is freed and released.

The CUDA runtime calls (stream capture, graphs) go through `BIND (C)` interfaces, so neither
CUDA Fortran nor `-cuda` is needed. Only OpenACC and the CUDA driver and runtime libraries are
used.

## Requirements

- An NVIDIA HPC SDK: nvfortran with OpenACC.
- CUDA-aware Open MPI with UCX.
- For MPI transfers of arrays that cross chunk boundaries, between nodes:
  - **DMA-BUF registration of GPU memory.** This needs NVIDIA's open GPU kernel modules, a Linux
    kernel ≥ 5.12, and a recent OFED or rdma-core. Check with
    `cuDeviceGetAttribute (CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED)` and with `ucx_info -d`, which
    lists `dmabuf` for the `cuda_cpy` and `mlx5_*` memory domains.
  - **UCX ≥ 1.23 with [#12186](https://github.com/openucx/ucx/pull/12186).** On the `v1.23.x`
    branch it is [#12188](https://github.com/openucx/ucx/pull/12188). Older UCX releases, such
    as the one of HPC-X 2.25.1, register only the first physical allocation of the buffer. The
    transfer then fails with `Remote access error` on `RDMA_READ`.
  - With registration through `nvidia_peermem` (`ibv_reg_mr`), registering a range that spans
    two physical allocations fails with `Bad address`, whatever the UCX version. Setting
    `UCX_IB_GPU_DIRECT_RDMA=no` stages the transfers through host memory and works, but more
    slowly.

## Build and run

`run_ag.sh` is a Slurm batch script for ECMWF's GH200 system (`ag`). It builds with NVHPC 26.1
and its HPC-X 2.25.1, then runs on 2 nodes with 1 GPU each:

```sh
sbatch run_ag.sh          # output in stackdemo_<jobid>.out
```

It loads a UCX built from the `v1.23.x` branch (`/perm/sor/install/ucx-test/aarch64/ucx-v1.23.x`)
with `LD_PRELOAD`, in place of the UCX of HPC-X. The UCX build options were
`contrib/configure-release --enable-mt --with-cuda=<CUDA> --with-verbs --with-mlx5`.

Notes for other systems:

- **`mpif.h`.** The demonstrator uses `INCLUDE 'mpif.h'` rather than `USE MPI`. On aarch64, the
  HPC-X of NVHPC 26.1 ships Fortran modules built with gfortran, and its wrappers call gfortran;
  `OMPI_FC=nvfortran` selects nvfortran.
- **`--bind-to none`.** It is needed on `ag`, where Open MPI otherwise fails to bind rank 0
  (`hwloc_set_cpubind`).
- **GPU architecture.** Adapt `-gpu=cc90`, and `-gpu=cc80` for A100.
- **GPU selection.** Each rank takes the GPU given by its local rank
  (`OMPI_COMM_WORLD_LOCAL_RANK`) modulo the number of GPUs of the node.

## Expected output

`stackdemo_50074722.out` is a run on two GH200 nodes. Its main lines (rank 0):

```
=== 0. allocate a series of arrays, fill them, free them
...
STACK_FREE: 9000000 elements; used 0.0 MiB, mapped 320.0 MiB (kept)
=== 1. allocate A, B, R on the stack
STACK_ALLOC: 16000000 elements (61.0 MiB) at offset 60000000 (device 0x343938700); used 118.3 MiB, mapped 320.0 MiB
STACK_ALLOC:   this array crosses the chunk boundary at 64.0 MiB (two physical allocations)
...
graph captured: 2 node(s) (A = A + 1, B = B + 1)
CHECK after 2 replays: rank 0 wrong values in A 0, in received buffer 0; all ranks: OK
=== 4. grow the stack: BIG, then R2
STACK: mapped 64.0 MiB of device memory at offset 320.0 MiB (device 0x354000000 to 0x357FFFFFF); mapped now 384.0 MiB
...
CHECK after 5 replays: rank 0 wrong values in A 0, in received buffer 0; all ranks: OK
...
DEMO DONE
```

## Files

| File | Contents |
|---|---|
| `stack_mod.F90` | the stack: `STACK_ALLOC`, `STACK_FREE`, `STACK_FINAL`, `LVERBOSE` |
| `stack_demo.F90` | the demonstrator (2 MPI ranks) |
| `run_ag.sh` | build and run on ECMWF's GH200 system |
| `stackdemo_50074722.out` | output of a run on two GH200 nodes |
