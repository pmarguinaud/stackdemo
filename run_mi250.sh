#!/bin/bash
#SBATCH --job-name=stackdemo_hip
#SBATCH --partition=MI250
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --time=00:15:00
#SBATCH --output=stackdemo_hip_%j.out
# MI250 (electra018, gfx90a): builds the AMD version (AFAR 24.3.0 amdflang, OpenMP offload, HIP VMM)
# and the HIP layout check, then runs the demonstrator (HIP graph of grouped hipBLAS SGEMMs) on
# 2 GPUs (GCDs) of the node, twice:
#   1. CHUNK = 1024 MiB: every array lies in one physical allocation;
#   2. CHUNK = 64 MiB (as on NVIDIA): A, B, C, R, R2 and some GEMM blocks cross chunk boundaries.
# The partition has a single node, so the two MPI ranks share it: MPI moves GPU buffers through
# UCX's rocm_ipc / rocm_copy transports, not through the network.
# UCX: Open MPI uses UCX 1.22.0, which takes HIP VMM memory (hipMemCreate/hipMemMap) for host
# memory. U is a UCX built from master 72895c480 + the draft ROCm VMM series #12137, #12138,
# #12139, #12140; it is preloaded in place of UCX 1.22.0. Build options: those of UCX 1.22.0
# (ucx_info -b), with --prefix=$U. Set U= (empty) to run with UCX 1.22.0.
# Usage, from this directory: sbatch run_mi250.sh

type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load afar/24.3.0 openmpi/afar-24.3.0/5.0.11
export OMPI_FC=amdflang            # the Open MPI wrappers call /opt/rocm-7.2.2/llvm/bin/flang
export UCX_TLS=self,sm,rocm        # the module sets sm,dc_x: no ROCm transport for GPU buffers
U=${U-$HOME/ucx-vmm/install}
PRE=
if [ -n "$U" ]; then
  export PATH=$U/bin:$PATH LD_LIBRARY_PATH=$U/lib:$LD_LIBRARY_PATH
  PRE=$U/lib/libucs.so.0:$U/lib/libucm.so.0:$U/lib/libuct.so.0:$U/lib/libucp.so.0
fi
J=${SLURM_JOB_ID:-x}
cd ${SLURM_SUBMIT_DIR:-$(dirname $0)}

echo "=== versions"
amdflang --version | head -1
ompi_info --version | head -1
ucx_info -v | head -2
ucx_info -d | grep -E 'Transport: rocm|Memory domain: rocm' | sort -u
echo "SLURM ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-unset} on $(hostname)"

echo "=== build"
B=build_hip_$J; mkdir -p $B/c64 $B/c1024
F="-O2 -fopenmp --offload-arch=gfx90a"
set -x
for C in 64 1024; do
  mpifort $F -DSTACK_CHUNK_MIB=$C -module-dir $B/c$C -c stack_mod_hip.F90 -o $B/c$C/stack_mod_hip.o || exit 1
  mpifort $F -module-dir $B/c$C -c stack_demo_hip.F90 -o $B/c$C/stack_demo_hip.o || exit 1
  mpifort $F $B/c$C/stack_mod_hip.o $B/c$C/stack_demo_hip.o -L$ROCM_PATH/lib -lhipblas -lamdhip64 \
    -o $B/stack_demo_hip_c$C || exit 1
done
amdclang -D__HIP_PLATFORM_AMD__ -I$ROCM_PATH/include hip/hip_layout_check.c -o $B/layout_c || exit 1
amdflang $F -module-dir $B/c64 hip/hip_layout_check.F90 $B/c64/stack_mod_hip.o \
  -L$ROCM_PATH/lib -lamdhip64 -o $B/layout_f || exit 1
set +x

echo "=== HIP layout check (C vs Fortran)"
$B/layout_c > $B/layout_c.txt; $B/layout_f > $B/layout_f.txt
cat $B/layout_c.txt
if diff $B/layout_c.txt $B/layout_f.txt; then echo "LAYOUT CHECK: OK"; else echo "LAYOUT CHECK: DIFFERENT"; fi

for C in 1024 64; do
  echo "=== run with CHUNK = $C MiB"
  timeout -k 10 300 mpirun -n 2 --bind-to none -x UCX_TLS -x LD_LIBRARY_PATH -x LD_PRELOAD=$PRE \
    ./$B/stack_demo_hip_c$C
  echo "mpirun exit code (CHUNK = $C MiB): $?"
done
rm -rf $B
