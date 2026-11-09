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

## AMD port

`stack_mod_hip.F90` and `stack_demo_hip.F90` are the AMD version, made by following
`PORTING_AMD.md`. They use OpenMP target offload, the HIP VMM API, hipBLAS and HIP graphs. The
NVIDIA files are unchanged.

- **Stack.** `hipMemAddressReserve`, `hipMemCreate`, `hipMemMap` and `hipMemSetAccess` replace
  the CUDA driver calls. `omp_target_associate_ptr` on the host mirror replaces `acc_map_data`.
  The kernels use `MAP (PRESENT, ALLOC: X)`; device addresses come from
  `TARGET DATA USE_DEVICE_ADDR`. The device is the OpenMP default device, also made the current
  HIP device. `-DSTACK_CHUNK_MIB=<n>` sets `CHUNK` (default 64). `STACK_NCHUNKS (X)` returns the
  number of chunks (physical allocations) spanned by a contiguous section `X` of a stack array.
- **Layout check.** `hip/hip_layout_check.c` and `hip/hip_layout_check.F90` print the sizes,
  offsets and enum values of the HIP structures; `run_mi250.sh` diffs the two. In HIP,
  `allocFlags` is 4 bytes (no `reserved[4]`); the enum values are the same as in CUDA.
- **What the graph contains.** On NVIDIA the graph holds two OpenACC kernels. On AMD it holds a
  grouped SGEMM, as ecTrans does for its Legendre transforms (`hicblas_gemm.hip.cpp`): kernels
  generated from OpenMP directives cannot be captured into HIP graphs (LLVM's offload runtime
  launches them outside HIP; reproducer in `~/rocm-bugs/omp-hip-graph-capture`), while hipBLAS
  calls can.

### The AMD demonstrator (`stack_demo_hip.F90`)

Grouped GEMM, with the conventions of ecTrans: 8 groups, a fixed number of rows `M = 1000` (the
fields), `K` and `N` varying with the group (2500 to 1800 and 1800 to 1380). For group `g`,
`C_g (M, N_g) = A_g (M, K_g) * B_g (K_g, N_g) + C_g`. The blocks of all the groups are stored one
after the other, column-major, in three arrays of the stack, `A`, `B` and `C`. One
`hipblasSgemm` per group (`alpha = 1`, `beta = 1`) is called through `BIND (C)` interfaces.

0. **Warm-up**, as on NVIDIA: the stack maps 5 chunks (320 MiB), which it keeps.
1. **Allocation.** `A` (65.6 MiB), `B` (105.3 MiB), `C` and `R` (48.5 MiB each) in memory
   already mapped. With 64 MiB chunks, each crosses a chunk boundary, and so do three of the
   GEMM blocks: `A` of group 8, `B` of group 5, `C` of group 4. Each of these GEMMs reads or writes
   across two physical allocations. `A` and `B` are filled by OpenMP kernels; `C = 0`.
2. **Capture.** The 8 SGEMMs are recorded on a HIP stream (`hipblasSetStream`, capture mode
   global, as in ecTrans) into one graph, instantiated once. The calls are made inside
   `TARGET DATA USE_DEVICE_ADDR (A, B, C)`, where `C_LOC (A (offset + 1))` is the device address
   of a block. `C` is checked to be still 0:
   nothing ran during the capture.
3. **Replay and exchange.** The graph is replayed twice. With `beta = 1`, each replay adds
   `A_g * B_g` to `C_g`. `C` is sent to the other rank, which receives it in `R`
   (`MPI_Sendrecv` on device addresses).
4. **Growth.** A 202 MiB array is allocated, so the stack maps new chunks; then `R2`, crossing
   the 512 MiB boundary.
5. **Replay after growth.** The same graph is replayed 3 more times, without capturing it again;
   `C` is exchanged into `R2`.
6. **Release.**

The values are small integers, so single-precision results are exact. `A_g` is rank 1,
`A_g (i, k) = f (i) g_g (k)`, and `B_g` depends on the rank. So the expected
`C_g (i, j) = nrep f (i) h_g (j)` is cheap to compute on the host, for this rank (`C`) and for
the peer (`R`, `R2`). Every element of `C` and of the received buffer is checked.

### Results on MI250

System: a cluster with one node per GPU partition. The runs used partition `MI250`, node
`electra018` (gfx90a). The two ranks run on two GCDs of the same node, so MPI goes through UCX's
`rocm_ipc`/`rocm_copy` transports, not the network. Toolchain: AFAR 24.3.0 `amdflang`
(flang 24.0.0git, OpenMP offload), its HIP runtime and hipBLAS, Open MPI 5.0.11
(module `openmpi/afar-24.3.0/5.0.11`), `UCX_TLS=self,sm,rocm`.

UCX: the UCX of the module (1.22.0), or a UCX built from master `72895c480` plus the four draft
ROCm VMM pull requests, preloaded in its place (as on NVIDIA). The four PRs are
[#12137](https://github.com/openucx/ucx/pull/12137) (memory-type detection: ROCr reports VMM
memory as `HSA_EXT_POINTER_TYPE_HSA_VMEM`),
[#12138](https://github.com/openucx/ucx/pull/12138) (no CPU copy of VMM memory in `rocm_copy`),
[#12139](https://github.com/openucx/ucx/pull/12139) (UCM hooks on `hsa_amd_vmem_map`/`unmap`)
and [#12140](https://github.com/openucx/ucx/pull/12140) (`rocm_ipc` sharing of VMM memory
through dma-buf). Merging them on current master conflicts (#12139), so they were merged on their
common base. The only conflict there was the list of `AC_CHECK_FUNCS` in `config/m4/rocm.m4`,
resolved by taking both lists. The build used the configure options of UCX 1.22.0 (`ucx_info -b`).
It is installed in `~/ucx-vmm/install` (source in `~/ucx-vmm/src`, branch `vmm-series`).

Current demonstrator (grouped SGEMM graph), patched UCX, job 8881 (`stackdemo_hip_8881.out`):

| Test | CHUNK 1024 MiB (no array crosses a chunk) | CHUNK 64 MiB (A, B, C, R, R2 and 3 GEMM blocks cross chunks) |
|---|---|---|
| HIP struct layout, C vs Fortran | OK | OK |
| Graph capture of 8 `hipblasSgemm` | OK: 8 nodes; nothing run during capture | OK: 8 nodes; nothing run during capture |
| 2 replays, then `MPI_Sendrecv` of `C` into `R` | OK | OK |
| Stack growth, 3 more replays of the same graph, `MPI_Sendrecv` into `R2` | OK | OK |
| End | `DEMO DONE`, exit code 0 | `DEMO DONE`, exit code 0 |

Earlier version (graph of two OpenMP kernels), jobs 8853 and 8856:

| Test | UCX 1.22.0 (job 8853) | UCX master + #12137–#12140 (job 8856) |
|---|---|---|
| HIP graph capture of OpenMP `NOWAIT` kernels | **fails**: 0 nodes | **fails**: 0 nodes |
| `MPI_Sendrecv` of device addresses, CHUNK 1024 and 64 MiB | **segfault** in UCX | OK |

- **OpenMP kernels in graphs.** LLVM's OpenMP offload runtime launches kernels on HSA queues,
  not on HIP streams, so a HIP stream capture sees none of them. `!$OMP INTEROP INIT
  (TARGETSYNC: …)` returns no interop object for AMDGPU. This is why the graph now holds hipBLAS
  calls.
- **MPI with UCX 1.22.0.** `Segmentation fault, Invalid permissions` at the device address of the
  buffer, in `ucs_x86_nt_buffer_transfer` ← `uct_mm_ep_am_bcopy` ← `ucp_proto_rndv_send_start`.
  UCX takes VMM memory for host memory and copies it with the CPU, even when each array lies in
  one physical allocation.
- **MPI with the patched UCX.** `UCX_PROTO_INFO=y` (job 8856) shows the buffers detected as
  `rocm/GPU0`, `rocm/GPU1`. Large messages use
  `rendezvous zero-copy read from remote | rocm_ipc/rocm_ipc`. So `rocm_ipc` maps the peer's
  range, spanning two physical allocations, and the received values are correct.
- **Not tested here:** transfers between nodes (no partition has two nodes), so neither RDMA
  registration (`ibv_reg_dmabuf_mr`) of a range that spans two allocations nor the network
  path; DGEMM (the stack handles default `REAL` only).

Build and run: `sbatch run_mi250.sh` (output in `stackdemo_hip_<jobid>.out`).

## Files

| File | Contents |
|---|---|
| `stack_mod.F90` | the stack: `STACK_ALLOC`, `STACK_FREE`, `STACK_FINAL`, `LVERBOSE` |
| `stack_demo.F90` | the demonstrator (2 MPI ranks) |
| `run_ag.sh` | build and run on ECMWF's GH200 system |
| `stackdemo_50074722.out` | output of a run on two GH200 nodes |
| `stack_mod_hip.F90`, `stack_demo_hip.F90` | AMD version (OpenMP offload, HIP VMM, HIP graph of grouped hipBLAS SGEMMs) |
| `hip/hip_layout_check.{c,F90}` | layout check of the HIP structures |
| `run_mi250.sh` | build and run on the MI250 node (AFAR 24.3.0, Open MPI 5.0.11, patched UCX preloaded) |
| `stackdemo_hip_8853.out` | MI250 run with UCX 1.22.0, earlier OpenMP-kernel version (MPI fails) |
| `stackdemo_hip_8856.out` | MI250 run with the patched UCX, earlier OpenMP-kernel version (`UCX_PROTO_INFO=y`) |
| `stackdemo_hip_8881.out` | MI250 run of the grouped SGEMM graph, patched UCX (all checks OK) |
