PROGRAM STACK_DEMO_HIP

! Demonstrator, AMD version: extensible GPU stack (STACK_MOD_HIP) + HIP graph + GPU-aware MPI,
! 2 ranks. Port of stack_demo.F90 (OpenACC + CUDA); same steps, same sizes, same checks:
!
! 0. A series of arrays is allocated on the stack, filled on the GPU, then freed (LIFO): the
!    stack maps 5 chunks, which it keeps.
! 1. A, B and R are allocated in memory already mapped; B and R cross chunk boundaries.
! 2. Two OpenMP target kernels (A = A + 1, B = B + 1), launched with NOWAIT, are captured into a
!    HIP graph, which is instantiated once. The capture stream is the TARGETSYNC object of an
!    OpenMP interop if the runtime reports it as a HIP stream, else a stream created here.
! 3. The graph is replayed twice; then B is exchanged into R (MPI_Sendrecv on device addresses).
! 4. The stack grows (BIG), then R2 is allocated, crossing a chunk boundary.
! 5. The graph is replayed 3 more times; B is exchanged into R2.
! The values of A, R and R2 are checked on the host after each exchange.
!
! The OpenMP offload runtime of LLVM launches kernels on HSA queues, not on HIP streams. If the
! capture records no kernel, the program says so (GRAPH NOT CAPTURED), and "replays" by launching
! the two OpenMP kernels again, so that the stack and the MPI exchanges are still tested.

USE ISO_C_BINDING
USE OMP_LIB

USE STACK_MOD_HIP

IMPLICIT NONE

INCLUDE 'mpif.h'

INTERFACE

INTEGER (C_INT) FUNCTION HIPSTREAMCREATE (STREAM) BIND (C, NAME='hipStreamCreate')
  IMPORT
  TYPE (C_PTR) :: STREAM
END FUNCTION

INTEGER (C_INT) FUNCTION HIPSTREAMDESTROY (STREAM) BIND (C, NAME='hipStreamDestroy')
  IMPORT
  TYPE (C_PTR), VALUE :: STREAM
END FUNCTION

INTEGER (C_INT) FUNCTION HIPSTREAMBEGINCAPTURE (STREAM, MODE) BIND (C, NAME='hipStreamBeginCapture')
  IMPORT
  TYPE (C_PTR), VALUE :: STREAM
  INTEGER (C_INT), VALUE :: MODE
END FUNCTION

INTEGER (C_INT) FUNCTION HIPSTREAMENDCAPTURE (STREAM, GRAPH) BIND (C, NAME='hipStreamEndCapture')
  IMPORT
  TYPE (C_PTR), VALUE :: STREAM
  TYPE (C_PTR) :: GRAPH
END FUNCTION

INTEGER (C_INT) FUNCTION HIPGRAPHGETNODES (GRAPH, NODES, NUMNODES) BIND (C, NAME='hipGraphGetNodes')
  IMPORT
  TYPE (C_PTR), VALUE :: GRAPH, NODES
  INTEGER (C_SIZE_T) :: NUMNODES
END FUNCTION

INTEGER (C_INT) FUNCTION HIPGRAPHINSTANTIATEWITHFLAGS (EXEC, GRAPH, FLAGS) &
              & BIND (C, NAME='hipGraphInstantiateWithFlags')
  IMPORT
  TYPE (C_PTR) :: EXEC
  TYPE (C_PTR), VALUE :: GRAPH
  INTEGER (C_LONG_LONG), VALUE :: FLAGS
END FUNCTION

INTEGER (C_INT) FUNCTION HIPGRAPHLAUNCH (EXEC, STREAM) BIND (C, NAME='hipGraphLaunch')
  IMPORT
  TYPE (C_PTR), VALUE :: EXEC, STREAM
END FUNCTION

INTEGER (C_INT) FUNCTION HIPSTREAMSYNCHRONIZE (STREAM) BIND (C, NAME='hipStreamSynchronize')
  IMPORT
  TYPE (C_PTR), VALUE :: STREAM
END FUNCTION

INTEGER (C_INT) FUNCTION HIPGRAPHEXECDESTROY (EXEC) BIND (C, NAME='hipGraphExecDestroy')
  IMPORT
  TYPE (C_PTR), VALUE :: EXEC
END FUNCTION

INTEGER (C_INT) FUNCTION HIPGRAPHDESTROY (GRAPH) BIND (C, NAME='hipGraphDestroy')
  IMPORT
  TYPE (C_PTR), VALUE :: GRAPH
END FUNCTION

TYPE (C_PTR) FUNCTION HIPGETERRORSTRING (IERR) BIND (C, NAME='hipGetErrorString')
  IMPORT
  INTEGER (C_INT), VALUE :: IERR
END FUNCTION

END INTERFACE

INTEGER (C_INT), PARAMETER :: HIPSTREAMCAPTUREMODERELAXED = 2   ! hip/hip_runtime_api.h

! Sizes in elements (REAL, 4 bytes), as in stack_demo.F90; the stack maps 64 MiB chunks
INTEGER, PARAMETER :: NA = 15000000              ! [  0.0,  57.2) MiB
INTEGER, PARAMETER :: NB = 16000000              ! [ 57.2, 118.3) MiB: crosses 64 MiB
INTEGER, PARAMETER :: NBIG = 50000000            ! [179.4, 370.1) MiB: stack growth beyond 320 MiB
                                                 ! R  [118.3, 179.4) MiB: crosses 128 MiB
                                                 ! R2 [370.1, 431.1) MiB: crosses 384 MiB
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
INTEGER (OMP_INTEROP_KIND) :: IOBJ
LOGICAL :: LLINTEROP, LLGRAPH
INTEGER :: IRANK, ISIZE, IPEER, ILOCAL, IDEV, IERR, IREP, NREP, J, NBAD, NBADALL, IFR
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
IF (OMP_GET_NUM_DEVICES () < 1) THEN
  PRINT '(A,I0,A)', 'rank ', IRANK, ': no OpenMP offload device'
  CALL MPI_ABORT (MPI_COMM_WORLD, 1, IERR)
ENDIF
IDEV = MOD (ILOCAL, OMP_GET_NUM_DEVICES ())
CALL OMP_SET_DEFAULT_DEVICE (IDEV)
PRINT '(A,I0,A,I0,A,I0,A)', 'rank ', IRANK, ': device ', IDEV, ' of ', OMP_GET_NUM_DEVICES (), ' OpenMP devices'

CALL SAY ('=== 0. allocate a series of arrays, fill them, free them')
DO K = 1, NW
  CALL STACK_ALLOC (W (K)%P, NWSIZE (K))
  CALL SETV (W (K)%P, NWSIZE (K), REAL (K))
ENDDO
DO K = NW, 1, -1
  CALL STACK_FREE (W (K)%P)
ENDDO

CALL SAY ('=== 1. allocate A, B, R on the stack')
CALL STACK_ALLOC (A, NA)
CALL STACK_ALLOC (B, NB)
CALL STACK_ALLOC (R, NB)
CALL SETV (A, NA, 0.)
CALL INITB (B, NB)

CALL SAY ('=== 2. capture a HIP graph of two OpenMP target kernels (NOWAIT)')
! Capture stream: the TARGETSYNC object of an interop, if it is a HIP stream
IOBJ = OMP_INTEROP_NONE
!$OMP INTEROP INIT (TARGETSYNC: IOBJ) DEVICE (IDEV)
IFR = -1                                         ! no interop object
IF (IOBJ /= OMP_INTEROP_NONE) IFR = INT (OMP_GET_INTEROP_INT (IOBJ, OMP_IPR_FR_ID, IERR))
LLINTEROP = IFR == OMP_IFR_HIP
IF (LLINTEROP) THEN
  STREAM = OMP_GET_INTEROP_PTR (IOBJ, OMP_IPR_TARGETSYNC, IERR)
  LLINTEROP = C_ASSOCIATED (STREAM)
ENDIF
IF (.NOT. LLINTEROP) CALL CKRT (HIPSTREAMCREATE (STREAM), 'hipStreamCreate')
IF (IRANK == 0) PRINT '(A,I0,A,A)', 'interop foreign runtime id (-1: no interop object) ', IFR, &
  & '; capture stream: ', &
  & MERGE ('interop TARGETSYNC (HIP stream)', 'hipStreamCreate                ', LLINTEROP)

CALL CKRT (HIPSTREAMBEGINCAPTURE (STREAM, HIPSTREAMCAPTUREMODERELAXED), 'hipStreamBeginCapture')
CALL ADD1 (A, NA)
CALL ADD1 (B, NB)
!$OMP TASKWAIT
CALL CKRT (HIPSTREAMENDCAPTURE (STREAM, GRAPH), 'hipStreamEndCapture')
CALL CKRT (HIPGRAPHGETNODES (GRAPH, C_NULL_PTR, INODES), 'hipGraphGetNodes')
CALL CKRT (HIPGRAPHINSTANTIATEWITHFLAGS (EXEC, GRAPH, 0_C_LONG_LONG), 'hipGraphInstantiate')
IF (IRANK == 0) PRINT '(A,I0,A)', 'graph captured: ', INODES, ' node(s) (A = A + 1, B = B + 1)'
LLGRAPH = INODES > 0
! The kernels ran during the capture if the HIP stream did not see them: undo them
IF (.NOT. LLGRAPH) THEN
  IF (IRANK == 0) PRINT '(A)', 'GRAPH NOT CAPTURED: the OpenMP kernels did not go through the HIP stream;' // &
                             & ' replays below launch the two OpenMP kernels again'
  CALL SETV (A, NA, 0.)
  CALL INITB (B, NB)
ENDIF

CALL SAY ('=== 3. replay the graph twice, exchange B into R')
NREP = 0
DO IREP = 1, 2
  CALL REPLAY
ENDDO
CALL EXCHANGE (B, R, NB)
CALL CHECK ('after 2 replays', A, NA, R, NB)

CALL SAY ('=== 4. grow the stack: BIG, then R2')
CALL STACK_ALLOC (BIG, NBIG)
CALL SETV (BIG, NBIG, -1.)
CALL STACK_ALLOC (R2, NB)

CALL SAY ('=== 5. replay the same graph 3 times, exchange B into R2')
DO IREP = 1, 3
  CALL REPLAY
ENDDO
CALL EXCHANGE (B, R2, NB)
CALL CHECK ('after 5 replays', A, NA, R2, NB)

CALL SAY ('=== 6. release')
CALL CKRT (HIPGRAPHEXECDESTROY (EXEC), 'hipGraphExecDestroy')
CALL CKRT (HIPGRAPHDESTROY (GRAPH), 'hipGraphDestroy')
IF (.NOT. LLINTEROP) CALL CKRT (HIPSTREAMDESTROY (STREAM), 'hipStreamDestroy')
IF (IOBJ /= OMP_INTEROP_NONE) THEN
  !$OMP INTEROP DESTROY (IOBJ)
ENDIF
CALL STACK_FREE (R2)
CALL STACK_FREE (BIG)
CALL STACK_FREE (R)
CALL STACK_FREE (B)
CALL STACK_FREE (A)
CALL STACK_FINAL

IF (IRANK == 0) PRINT '(A)', 'DEMO DONE'
CALL MPI_FINALIZE (IERR)

CONTAINS

SUBROUTINE REPLAY

! One replay of the graph; without graph, the two OpenMP kernels

IF (LLGRAPH) THEN
  CALL CKRT (HIPGRAPHLAUNCH (EXEC, STREAM), 'hipGraphLaunch')
  CALL CKRT (HIPSTREAMSYNCHRONIZE (STREAM), 'hipStreamSynchronize')
ELSE
  CALL ADD1 (A, NA)
  CALL ADD1 (B, NB)
  !$OMP TASKWAIT
ENDIF
NREP = NREP + 1

END SUBROUTINE

SUBROUTINE SETV (X, N, V)

! X = V on the GPU

INTEGER, INTENT (IN) :: N
REAL :: X (N)
REAL, INTENT (IN) :: V

INTEGER :: JJ

!$OMP TARGET TEAMS DISTRIBUTE PARALLEL DO MAP (PRESENT, ALLOC: X)
DO JJ = 1, N
  X (JJ) = V
ENDDO

END SUBROUTINE

SUBROUTINE INITB (X, N)

! B = MOD (J, 1000) + 1000 * IRANK on the GPU

INTEGER, INTENT (IN) :: N
REAL :: X (N)

INTEGER :: JJ, IR

IR = IRANK
!$OMP TARGET TEAMS DISTRIBUTE PARALLEL DO MAP (PRESENT, ALLOC: X)
DO JJ = 1, N
  X (JJ) = REAL (MOD (JJ, 1000) + 1000 * IR)
ENDDO

END SUBROUTINE

SUBROUTINE ADD1 (X, N)

! X = X + 1 on the GPU, asynchronously (NOWAIT): the kernel captured into the graph

INTEGER, INTENT (IN) :: N
REAL :: X (N)

INTEGER :: JJ

!$OMP TARGET TEAMS DISTRIBUTE PARALLEL DO MAP (PRESENT, ALLOC: X) NOWAIT
DO JJ = 1, N
  X (JJ) = X (JJ) + 1.
ENDDO

END SUBROUTINE

SUBROUTINE EXCHANGE (S, RR, N)

! Send S to the peer, receive its S in RR; device addresses (GPU-aware MPI)

INTEGER, INTENT (IN) :: N
REAL :: S (N), RR (N)

!$OMP TARGET DATA USE_DEVICE_ADDR (S, RR)
CALL MPI_SENDRECV (S, N, MPI_REAL, IPEER, 1, RR, N, MPI_REAL, IPEER, 1, MPI_COMM_WORLD, &
                 & MPI_STATUS_IGNORE, IERR)
!$OMP END TARGET DATA

END SUBROUTINE

SUBROUTINE CHECK (CDWHEN, AA, NNA, RR, NNR)

! A must be NREP everywhere; RR must hold the peer's B: MOD (J, 1000) + 1000 * IPEER + NREP

CHARACTER (*), INTENT (IN) :: CDWHEN
INTEGER, INTENT (IN) :: NNA, NNR
REAL :: AA (NNA), RR (NNR)

INTEGER :: JJ, NBADA, NBADR

!$OMP TARGET UPDATE FROM (AA, RR)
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

! Abort with the HIP error message if a call failed

INTEGER (C_INT), INTENT (IN) :: IRC
CHARACTER (*), INTENT (IN) :: CDWHAT

CHARACTER (KIND=C_CHAR), POINTER :: CH (:)
CHARACTER (128) :: CLMESS
INTEGER :: I

IF (IRC == 0) RETURN
CLMESS = ''
CALL C_F_POINTER (HIPGETERRORSTRING (IRC), CH, [LEN (CLMESS)])
DO I = 1, LEN (CLMESS)
  IF (CH (I) == C_NULL_CHAR) EXIT
  CLMESS (I:I) = CH (I)
ENDDO
PRINT '(A,I0,A,A,A,I0,A,A)', 'rank ', IRANK, ': ', CDWHAT, ' failed: error ', IRC, ', ', TRIM (CLMESS)
CALL MPI_ABORT (MPI_COMM_WORLD, 1, IERR)

END SUBROUTINE

END PROGRAM
