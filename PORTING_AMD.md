# Porting stackdemo to AMD GPUs: note for the coding agent

This note is for the agent that will port `stackdemo` to AMD GPUs (HIP/ROCm). Read `README.md`
first: it describes the stack and the demonstrator. Nothing below has been tried on AMD
hardware. ROCm was not available where this note was written, so every HIP name, enum value and
structure layout below must be checked against the ROCm headers of the target system
(`hip/hip_runtime_api.h`, `hip/driver_types.h`).

## Goal

Keep the same program and the same behaviour on AMD GPUs:

1. an extensible stack on the HIP virtual memory API: reserve once, map chunks on demand,
   addresses never move;
2. arrays usable in directive-based offload regions, through one mapping of the whole range;
3. kernels captured into a HIP graph and replayed before and after the stack grows;
4. GPU-aware MPI exchanges, between two nodes, of arrays that cross chunk boundaries;
5. the same output and checks (`CHECK ... all ranks: OK`, `DEMO DONE`).

## Ask the user (Philippe) first

These choices change the code. Do not guess them.

1. **Target system and GPU.** For example LUMI (MI250X) or an MI300A/MI300X system. Find the
   ROCm version, the network (Slingshot or InfiniBand) and the Slurm partition and account.
2. **Offload model.** nvfortran does not target AMD GPUs. The options are:
   - **OpenACC with HPE Cray CCE Fortran.** This is closest to the current code. Check that
     `acc_map_data` is supported, and how to get the HIP stream of an async queue: CCE may
     provide `acc_get_hip_stream`, or something else. Look it up in the CCE documentation,
     don't assume it.
   - **OpenACC with GCC** (amdgcn offload). Same questions. GCC OpenACC performance on AMD may
     be poor.
   - **OpenMP target offload**, with CCE, AMD's flang (`amdflang`) or GCC.
     - `omp_target_associate_ptr` replaces `acc_map_data`.
     - `use_device_ptr`/`use_device_addr` replace `HOST_DATA USE_DEVICE`.
     - `target update from` replaces `UPDATE HOST`.
     - The HIP stream of a `nowait` region can be obtained through the OpenMP interop API
       (`omp_get_interop_ptr` with `omp_ipr_targetsync`), if the compiler supports it.

   Propose one, with its trade-offs, and wait for the user's choice. If the user wants to keep
   both NVIDIA and AMD in one source, discuss preprocessor macros (`#ifdef`) around the
   vendor-specific interfaces only.
3. **MPI.** Cray MPICH (`MPICH_GPU_SUPPORT_ENABLED=1`) or Open MPI + UCX built with ROCm.

## API mapping

### Stack (`stack_mod.F90`): CUDA driver VMM API to HIP

| CUDA driver | HIP | Notes |
|---|---|---|
| `cuCtxGetCurrent`, `cuCtxGetDevice` | `hipGetDevice` | no context handling in HIP; initialise the offload runtime first, then ask which device it uses |
| `cuMemGetAllocationGranularity` | `hipMemGetAllocationGranularity` | check that `CHUNK` (64 MiB) is a multiple |
| `cuMemAddressReserve` | `hipMemAddressReserve` | |
| `cuMemCreate` | `hipMemCreate` | |
| `cuMemMap` | `hipMemMap` | |
| `cuMemSetAccess` | `hipMemSetAccess` | |
| `cuMemRelease` | `hipMemRelease` | |
| `cuMemUnmap` | `hipMemUnmap` | one call per chunk, as now |
| `cuMemAddressFree` | `hipMemAddressFree` | |
| `cuMemGetInfo_v2` | `hipMemGetInfo` | |
| `cuGetErrorString` | `hipGetErrorString` | HIP returns the string directly, like `cudaGetErrorString` |
| `CUmemAllocationProp` | `hipMemAllocationProp` | check the layout (see below) |
| `CUmemAccessDesc`, `CUmemLocation` | `hipMemAccessDesc`, `hipMemLocation` | |

Points to check:

- **VMM support.** `hipDeviceGetAttribute (hipDeviceAttributeVirtualMemoryManagementSupported)`
  must return 1. Abort with a clear message otherwise. VMM support in HIP is recent: use a recent
  ROCm (6.x).
- **Structure layout.** The Fortran `BIND (C)` copies of `hipMemAllocationProp`,
  `hipMemLocation` and `hipMemAccessDesc` must match the C layout exactly. Write a tiny C program
  that prints `sizeof` and `offsetof` of every field. Compare them with `C_SIZEOF` on the
  Fortran side, and keep that check in the repo as a test.
  - In CUDA, `allocFlags` is 8 bytes: `compressionType`, `gpuDirectRDMACapable`, `usage`,
    `reserved[4]`. The code sets `gpuDirectRDMACapable` by writing 256 into a 64-bit integer.
    In HIP the struct may be shorter, or the field may be ignored, so check.
- **Enum values.** Check the HIP values of `hipMemAllocationTypePinned`,
  `hipMemLocationTypeDevice` and `hipMemAccessFlagsProtReadWrite` in the headers. Do not copy the
  CUDA values (1, 1 and 3).
- **Linking.** Link with `-lamdhip64`. The HIP symbols are not versioned like
  `cuMemGetInfo_v2`; check the exported names with `nm -D libamdhip64.so`.

### Offload mapping of the stack

The stack declares its whole reserved range once (`acc_map_data` on a host mirror). Then
`PRESENT (X)` works for every array, wherever it lies in the range.

- **OpenACC (CCE or GCC).** Check that `acc_map_data` accepts a 16 GiB range of device addresses
  of which only a part is mapped. The current code relies on this, and it works with nvfortran.
- **OpenMP.** `omp_target_associate_ptr (host_mirror, device_base, RESERVE, 0, device)`. Check
  the same thing, and that `omp_target_disassociate_ptr` is called in `STACK_FINAL`.
- **Host mirror.** The mirror is a 16 GiB `ALLOCATABLE` that is never touched except by
  `UPDATE HOST`, so the system does not back it with memory. Check that the compiler does not
  initialise it, and that the system allows this overcommit.
- **MI300A.** On MI300A (APU, unified memory), check how the compiler treats a mapped range that
  host code could also access directly. Prefer explicit mapping, as on discrete GPUs.

### CUDA graphs (`stack_demo.F90`) to HIP graphs

| CUDA runtime | HIP |
|---|---|
| `cudaStreamBeginCapture` | `hipStreamBeginCapture` |
| `cudaStreamEndCapture` | `hipStreamEndCapture` |
| `cudaGraphGetNodes` | `hipGraphGetNodes` |
| `cudaGraphInstantiateWithFlags` | `hipGraphInstantiateWithFlags` |
| `cudaGraphLaunch` | `hipGraphLaunch` |
| `cudaStreamSynchronize` | `hipStreamSynchronize` |
| `cudaGraphExecDestroy`, `cudaGraphDestroy` | `hipGraphExecDestroy`, `hipGraphDestroy` |
| `cudaStreamCaptureModeRelaxed` (2) | `hipStreamCaptureModeRelaxed`: check its value |
| `acc_get_cuda_stream` | depends on the compiler (see "Ask the user") |

The capture works only if the offload runtime launches the captured kernels on that stream, and
makes no call that is illegal during capture: no synchronisation, no stream query, no blocking
copy. With nvfortran this works for the two `PARALLEL LOOP ... ASYNC (1)` loops. With another
compiler, check it first on a minimal case: capture one kernel, replay it, check the values. If
it fails, report the error to the user rather than working around it with hand-written HIP
kernels.

### MPI exchanges of arrays crossing chunks

This was the hard part on NVIDIA. Arrays crossing chunk boundaries span two physical
allocations. MPI must register the exact range for RDMA, not just the allocation of its first
byte.

- **On NVIDIA it needs two things:**
  - DMA-BUF registration (`ibv_reg_dmabuf_mr`);
  - UCX ≥ 1.23 with [openucx/ucx#12186](https://github.com/openucx/ucx/pull/12186) (backport
    #12188 on `v1.23.x`).

  Older UCX widens the registration to the allocation that `cuMemGetAddressRange` returns, which
  is only the first one. The transfer then fails with `Remote access error`. With
  `nvidia_peermem` (`ibv_reg_mr`), registering such a range fails with `Bad address`.
- **On AMD the same questions arise.**
  - **Open MPI + UCX with ROCm.** Check how UCX's `rocm_copy`/`rocm_ipc` memory domains find the
    allocation of a pointer, and register it. [openucx/ucx#12138](https://github.com/openucx/ucx/pull/12138)
    is a ROCm change that may be relevant: read it before testing.
  - **Cray MPICH on Slingshot (libfabric `cxi`).** Check how GPU memory is registered (DMA-BUF or
    another path), and whether a range spanning two `hipMemCreate` allocations is accepted.
- **Recommended order:**
  1. Port `vmm_verbs_check.c` (in `/perm/sor/gpu_vmm_doublestack/vmm-span-checks/`, not in this
     repo). It needs no MPI. For an InfiniBand network, it registers a range straddling two
     allocations with `ibv_reg_mr` and with DMA-BUF (`hipMemGetHandleForAddressRange`, if it
     exists, plus `ibv_reg_dmabuf_mr`). On Slingshot, ask the user how to test registration
     without MPI.
  2. Run the demonstrator with one allocation per array first: set `CHUNK` large enough that no
     array crosses a boundary. This separates porting bugs from the registration question.
  3. Then run with arrays crossing chunks. If it fails, report the exact MPI/UCX error and the
     versions. Do not split messages at chunk boundaries: the user has rejected that workaround.

## Practical rules (from the user's instructions)

- Run git as `/bin/git`. Do not add any AI attribution to commits. Commit or push only when the
  user asks.
- Keep the NVIDIA version working. Propose the AMD port as new files (for example
  `stack_mod_hip.F90`, `stack_demo_hip.F90`, `run_<system>.sh`), or as `#ifdef` sections, after
  agreeing with the user.
- Keep the test tooling minimal; no side investigations without asking.
- Put `timeout` in front of every `mpirun`/`srun`: failed registrations can make MPI hang instead
  of aborting.
- Submit jobs one at a time from a directory if the script rebuilds binaries there, or give
  binaries a job-specific name, as `run_ag.sh` does.
- Report results as tables: what works and what fails, with job ids, nodes and exact error
  messages.

## Deliverables

1. The AMD versions of the stack module, the demonstrator and the run script.
2. A layout check of the HIP structures (C and Fortran sizes and offsets).
3. A short results section added to `README.md`: system, compiler, ROCm and MPI versions, and the
   results of the two runs (arrays inside one chunk, arrays crossing chunks).
