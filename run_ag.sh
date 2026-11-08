#!/bin/bash
#SBATCH --job-name=stackdemo
#SBATCH --partition=gpu
#SBATCH --qos=ng
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=stackdemo_%j.out
# ag (GH200): compiles stack_demo (NVHPC 26.1, HPC-X 2.25.1) and runs it on 2 nodes, 1 GPU each,
# with UCX v1.23.x (contains #12188 = backport of #12186) preloaded: MPI buffers cross chunks.
# Usage, from this directory: sbatch run_ag.sh

NVHPC_ROOT=/usr/local/apps/nvidia/26.1/Linux_aarch64/26.1
CUDA_HOME=$NVHPC_ROOT/cuda/13.1
U=/perm/sor/install/ucx-test/aarch64/ucx-v1.23.x
J=${SLURM_JOB_ID:-x}
export PATH=$NVHPC_ROOT/compilers/bin:$PATH
export LD_LIBRARY_PATH=$NVHPC_ROOT/compilers/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
source $NVHPC_ROOT/comm_libs/13.1/hpcx/latest/hpcx-init.sh
hpcx_load
export OMPI_FC=nvfortran   # the HPC-X wrappers of NVHPC 26.1 on aarch64 call gfortran
cd ${SLURM_SUBMIT_DIR:-$(dirname $0)}

echo "=== build"
B=build_$J; mkdir -p $B
set -x
mpif90 -O2 -acc=gpu -gpu=cc90 -Minfo=accel -module $B -c stack_mod.F90 -o $B/stack_mod.o || exit 1
mpif90 -O2 -acc=gpu -gpu=cc90 -Minfo=accel -module $B -c stack_demo.F90 -o $B/stack_demo.o || exit 1
mpif90 -acc=gpu -gpu=cc90 $B/stack_mod.o $B/stack_demo.o -o $B/stack_demo \
  -L$CUDA_HOME/lib64 -lcudart -L$CUDA_HOME/lib64/stubs -lcuda || exit 1
set +x

echo "=== run on $(scontrol show hostnames $SLURM_JOB_NODELIST | tr '\n' ' ')"
PRE=$U/lib/libucs.so.0:$U/lib/libucm.so.0:$U/lib/libuct.so.0:$U/lib/libucp.so.0
timeout -k 10 300 mpirun -n 2 --bind-to none -x LD_LIBRARY_PATH -x LD_PRELOAD=$PRE ./$B/stack_demo
echo "mpirun exit code: $?"
rm -rf $B
