PROGRAM STACK_DEMO

! Demonstrator: extensible GPU stack (STACK_MOD) + CUDA graph + CUDA-aware MPI, 2 ranks.
!
! 0. A series of arrays of other sizes is allocated on the stack, filled on the GPU, then freed
!    (LIFO): the stack maps 5 chunks, which it keeps for the next allocations.
! 1. A, B and R are allocated on the stack, in memory already mapped by step 0; B and R cross chunk boundaries (each spans two
!    physical allocations).
! 2. Two OpenACC kernels working on A and B are captured, on the CUDA stream of OpenACC queue 1,
!    into a CUDA graph, which is instantiated once.
! 3. The graph is replayed; then each rank sends B to the other one, which receives it in R
!    (MPI_Sendrecv on device addresses).
! 4. The stack grows: a big array is allocated (new chunks are mapped at the end of the reserved
!    range), then a receive buffer R2, crossing a chunk boundary too.
! 5. The same graph is replayed again: A and B have not moved, so it is still valid. Then B is
!    exchanged again, into R2.
! The values of A, R and R2 are checked on the host after each exchange.

USE ISO_C_BINDING
USE OPENACC

USE STACK_MOD

IMPLICIT NONE

! mpif.h rather than USE MPI: the HPC-X of NVHPC 26.1 on aarch64 has a gfortran mpi.mod
INCLUDE 'mpif.h'

INTERFACE

! OpenACC: CUDA stream of an async queue (void *acc_get_cuda_stream (long long))
TYPE (C_PTR) FUNCTION ACC_GET_CUDA_STREAM_C (IASYNC) BIND (C, NAME='acc_get_cuda_stream')
  IMPORT
  INTEGER (C_LONG_LONG), VALUE :: IASYNC
END FUNCTION

! CUDA runtime: stream capture and graphs
INTEGER (C_INT) FUNCTION CUDASTREAMBEGINCAPTURE (STREAM, MODE) BIND (C, NAME='cudaStreamBeginCapture')
  IMPORT
  TYPE (C_PTR), VALUE :: STREAM
  INTEGER (C_INT), VALUE :: MODE
END FUNCTION

INTEGER (C_INT) FUNCTION CUDASTREAMENDCAPTURE (STREAM, GRAPH) BIND (C, NAME='cudaStreamEndCapture')
  IMPORT
  TYPE (C_PTR), VALUE :: STREAM
  TYPE (C_PTR) :: GRAPH
END FUNCTION

INTEGER (C_INT) FUNCTION CUDAGRAPHGETNODES (GRAPH, NODES, NUMNODES) BIND (C, NAME='cudaGraphGetNodes')
  IMPORT
  TYPE (C_PTR), VALUE :: GRAPH, NODES
  INTEGER (C_SIZE_T) :: NUMNODES
END FUNCTION

INTEGER (C_INT) FUNCTION CUDAGRAPHINSTANTIATEWITHFLAGS (EXEC, GRAPH, FLAGS) &
              & BIND (C, NAME='cudaGraphInstantiateWithFlags')
  IMPORT
  TYPE (C_PTR) :: EXEC
  TYPE (C_PTR), VALUE :: GRAPH
  INTEGER (C_LONG_LONG), VALUE :: FLAGS
END FUNCTION

INTEGER (C_INT) FUNCTION CUDAGRAPHLAUNCH (EXEC, STREAM) BIND (C, NAME='cudaGraphLaunch')
  IMPORT
  TYPE (C_PTR), VALUE :: EXEC, STREAM
END FUNCTION

INTEGER (C_INT) FUNCTION CUDASTREAMSYNCHRONIZE (STREAM) BIND (C, NAME='cudaStreamSynchronize')
  IMPORT
  TYPE (C_PTR), VALUE :: STREAM
END FUNCTION

INTEGER (C_INT) FUNCTION CUDAGRAPHEXECDESTROY (EXEC) BIND (C, NAME='cudaGraphExecDestroy')
  IMPORT
  TYPE (C_PTR), VALUE :: EXEC
END FUNCTION

INTEGER (C_INT) FUNCTION CUDAGRAPHDESTROY (GRAPH) BIND (C, NAME='cudaGraphDestroy')
  IMPORT
  TYPE (C_PTR), VALUE :: GRAPH
END FUNCTION

TYPE (C_PTR) FUNCTION CUDAGETERRORSTRING (IERR) BIND (C, NAME='cudaGetErrorString')
  IMPORT
  INTEGER (C_INT), VALUE :: IERR
END FUNCTION

END INTERFACE

INTEGER (C_INT), PARAMETER :: CUDASTREAMCAPTUREMODERELAXED = 2
INTEGER, PARAMETER :: IQ = 1                     ! OpenACC queue whose stream is captured

! Sizes in elements (REAL, 4 bytes); the stack maps 64 MiB chunks
INTEGER, PARAMETER :: NA = 15000000              ! [  0.0,  57.2) MiB
INTEGER, PARAMETER :: NB = 16000000              ! [ 57.2, 118.3) MiB: crosses 64 MiB
INTEGER, PARAMETER :: NBIG = 50000000            ! [179.4, 370.1) MiB: stack growth beyond 320 MiB
                                                 ! R  [118.3, 179.4) MiB: crosses 128 MiB
                                                 ! R2 [370.1, 431.1) MiB: crosses 384 MiB
! Step 0: 282 MiB in all, so 5 chunks (320 MiB) mapped
INTEGER, PARAMETER :: NW = 5
INTEGER, PARAMETER :: NWSIZE (NW) = [9000000, 23500000, 4100000, 31000000, 6300000]

TYPE TPTR
  REAL, POINTER :: P (:)
END TYPE
TYPE (TPTR) :: W (NW)
REAL, POINTER :: A (:), B (:), R (:), BIG (:), R2 (:)
INTEGER :: K
TYPE (C_PTR) :: STREAM, GRAPH, EXEC
INTEGER (C_SIZE_T) :: INODES
INTEGER :: IRANK, ISIZE, IPEER, ILOCAL, IERR, IREP, NREP, J, NBAD, NBADALL
CHARACTER (16) :: CLOCAL

CALL MPI_INIT (IERR)
CALL MPI_COMM_RANK (MPI_COMM_WORLD, IRANK, IERR)
CALL MPI_COMM_SIZE (MPI_COMM_WORLD, ISIZE, IERR)
IF (ISIZE /= 2) THEN
  IF (IRANK == 0) PRINT '(A)', 'run with 2 MPI ranks'
  CALL MPI_ABORT (MPI_COMM_WORLD, 1, IERR)
ENDIF
IPEER = 1 - IRANK
LVERBOSE = IRANK == 0                            ! stack messages from rank 0 only

! One GPU per rank: local rank modulo the number of GPUs of the node
CALL GET_ENVIRONMENT_VARIABLE ('OMPI_COMM_WORLD_LOCAL_RANK', CLOCAL)
ILOCAL = 0
IF (CLOCAL /= '') READ (CLOCAL, *) ILOCAL
CALL ACC_SET_DEVICE_NUM (MOD (ILOCAL, ACC_GET_NUM_DEVICES (ACC_DEVICE_NVIDIA)), ACC_DEVICE_NVIDIA)

CALL SAY ('=== 0. allocate a series of arrays, fill them, free them')
DO K = 1, NW
  CALL STACK_ALLOC (W (K)%P, NWSIZE (K))
  CALL FILL (W (K)%P, NWSIZE (K), REAL (K))
ENDDO
DO K = NW, 1, -1
  CALL STACK_FREE (W (K)%P)
ENDDO

CALL SAY ('=== 1. allocate A, B, R on the stack')
CALL STACK_ALLOC (A, NA)
CALL STACK_ALLOC (B, NB)
CALL STACK_ALLOC (R, NB)

!$ACC PARALLEL LOOP PRESENT (A) ASYNC (IQ)
DO J = 1, NA
  A (J) = 0.
ENDDO
!$ACC PARALLEL LOOP PRESENT (B) ASYNC (IQ)
DO J = 1, NB
  B (J) = REAL (MOD (J, 1000) + 1000 * IRANK)
ENDDO
!$ACC WAIT (IQ)

CALL SAY ('=== 2. capture a CUDA graph on the stream of OpenACC queue 1')
STREAM = ACC_GET_CUDA_STREAM_C (INT (IQ, C_LONG_LONG))
CALL CKRT (CUDASTREAMBEGINCAPTURE (STREAM, CUDASTREAMCAPTUREMODERELAXED), 'cudaStreamBeginCapture')

!$ACC PARALLEL LOOP PRESENT (A) ASYNC (IQ)
DO J = 1, NA
  A (J) = A (J) + 1.
ENDDO
!$ACC PARALLEL LOOP PRESENT (B) ASYNC (IQ)
DO J = 1, NB
  B (J) = B (J) + 1.
ENDDO

CALL CKRT (CUDASTREAMENDCAPTURE (STREAM, GRAPH), 'cudaStreamEndCapture')
CALL CKRT (CUDAGRAPHGETNODES (GRAPH, C_NULL_PTR, INODES), 'cudaGraphGetNodes')
CALL CKRT (CUDAGRAPHINSTANTIATEWITHFLAGS (EXEC, GRAPH, 0_C_LONG_LONG), 'cudaGraphInstantiate')
IF (IRANK == 0) PRINT '(A,I0,A)', 'graph captured: ', INODES, ' node(s) (A = A + 1, B = B + 1)'

CALL SAY ('=== 3. replay the graph twice, exchange B into R')
NREP = 0
DO IREP = 1, 2
  CALL CKRT (CUDAGRAPHLAUNCH (EXEC, STREAM), 'cudaGraphLaunch')
  NREP = NREP + 1
ENDDO
CALL CKRT (CUDASTREAMSYNCHRONIZE (STREAM), 'cudaStreamSynchronize')
CALL EXCHANGE (B, R, NB)
CALL CHECK ('after 2 replays', A, NA, R, NB)

CALL SAY ('=== 4. grow the stack: BIG, then R2')
CALL STACK_ALLOC (BIG, NBIG)
!$ACC PARALLEL LOOP PRESENT (BIG)
DO J = 1, NBIG
  BIG (J) = -1.
ENDDO
CALL STACK_ALLOC (R2, NB)

CALL SAY ('=== 5. replay the same graph 3 times, exchange B into R2')
DO IREP = 1, 3
  CALL CKRT (CUDAGRAPHLAUNCH (EXEC, STREAM), 'cudaGraphLaunch')
  NREP = NREP + 1
ENDDO
CALL CKRT (CUDASTREAMSYNCHRONIZE (STREAM), 'cudaStreamSynchronize')
CALL EXCHANGE (B, R2, NB)
CALL CHECK ('after 5 replays', A, NA, R2, NB)

CALL SAY ('=== 6. release')
CALL CKRT (CUDAGRAPHEXECDESTROY (EXEC), 'cudaGraphExecDestroy')
CALL CKRT (CUDAGRAPHDESTROY (GRAPH), 'cudaGraphDestroy')
CALL STACK_FREE (R2)
CALL STACK_FREE (BIG)
CALL STACK_FREE (R)
CALL STACK_FREE (B)
CALL STACK_FREE (A)
CALL STACK_FINAL

IF (IRANK == 0) PRINT '(A)', 'DEMO DONE'
CALL MPI_FINALIZE (IERR)

CONTAINS

SUBROUTINE FILL (X, N, V)

! X = V on the GPU

INTEGER, INTENT (IN) :: N
REAL :: X (N)
REAL, INTENT (IN) :: V

INTEGER :: JJ

!$ACC PARALLEL LOOP PRESENT (X)
DO JJ = 1, N
  X (JJ) = V
ENDDO

END SUBROUTINE

SUBROUTINE EXCHANGE (S, RR, N)

! Send S to the peer, receive its S in RR; device addresses (CUDA-aware MPI)

INTEGER, INTENT (IN) :: N
REAL :: S (N), RR (N)

!$ACC HOST_DATA USE_DEVICE (S, RR)
CALL MPI_SENDRECV (S, N, MPI_REAL, IPEER, 1, RR, N, MPI_REAL, IPEER, 1, MPI_COMM_WORLD, &
                 & MPI_STATUS_IGNORE, IERR)
!$ACC END HOST_DATA

END SUBROUTINE

SUBROUTINE CHECK (CDWHEN, AA, NNA, RR, NNR)

! A must be NREP everywhere; RR must hold the peer's B: MOD (J, 1000) + 1000 * IPEER + NREP

CHARACTER (*), INTENT (IN) :: CDWHEN
INTEGER, INTENT (IN) :: NNA, NNR
REAL :: AA (NNA), RR (NNR)

INTEGER :: JJ, NBADA, NBADR

!$ACC UPDATE HOST (AA, RR)
NBADA = 0
DO JJ = 1, NNA
  IF (AA (JJ) /= REAL (NREP)) NBADA = NBADA + 1
ENDDO
NBADR = 0
DO JJ = 1, NNR
  IF (RR (JJ) /= REAL (MOD (JJ, 1000) + 1000 * IPEER + NREP)) NBADR = NBADR + 1
ENDDO
NBAD = NBADA + NBADR
CALL MPI_ALLREDUCE (NBAD, NBADALL, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, IERR)
IF (IRANK == 0) PRINT '(A,A,A,I0,A,I0,A,A)', 'CHECK ', CDWHEN, ': rank 0 wrong values in A ', NBADA, &
                    & ', in received buffer ', NBADR, '; all ranks: ', MERGE ('OK   ', 'WRONG', NBADALL == 0)

END SUBROUTINE

SUBROUTINE SAY (CD)

CHARACTER (*), INTENT (IN) :: CD

IF (IRANK == 0) PRINT '(A)', CD

END SUBROUTINE

SUBROUTINE CKRT (IRC, CDWHAT)

! Abort with the CUDA runtime error message if a call failed

INTEGER (C_INT), INTENT (IN) :: IRC
CHARACTER (*), INTENT (IN) :: CDWHAT

CHARACTER (KIND=C_CHAR), POINTER :: CH (:)
CHARACTER (128) :: CLMESS
INTEGER :: I

IF (IRC == 0) RETURN
CLMESS = ''
CALL C_F_POINTER (CUDAGETERRORSTRING (IRC), CH, [LEN (CLMESS)])
DO I = 1, LEN (CLMESS)
  IF (CH (I) == C_NULL_CHAR) EXIT
  CLMESS (I:I) = CH (I)
ENDDO
PRINT '(A,I0,A,A,A,I0,A,A)', 'rank ', IRANK, ': ', CDWHAT, ' failed: error ', IRC, ', ', TRIM (CLMESS)
CALL MPI_ABORT (MPI_COMM_WORLD, 1, IERR)

END SUBROUTINE

END PROGRAM
