PROGRAM STACK_DEMO_HIP

! Demonstrator, AMD version: extensible GPU stack (STACK_MOD_HIP) + HIP graph of grouped SGEMMs
! (hipBLAS) on arrays that straddle chunks + GPU-aware MPI, 2 ranks.
!
! The graph holds what ecTrans puts in its graphs on AMD: hipBLAS GEMMs (the grouped Legendre
! GEMMs of hicblas_gemm.hip.cpp), not kernels generated from directives. LLVM's OpenMP offload
! runtime launches its kernels outside HIP, so they cannot be captured (see
! ~/rocm-bugs/omp-hip-graph-capture). OpenMP target kernels are used only to fill the arrays.
!
! Grouped GEMM, as in ecTrans: NG groups, a fixed number of rows M (the fields), K (G) and
! N (G) varying with the group; for group G, with column-major blocks stored one after the other:
!   C_G (M, N (G)) = A_G (M, K (G)) * B_G (K (G), N (G)) + C_G      (alpha = 1, beta = 1)
! A, B and C are each one array of the stack; A, B, C and the receive buffers R and R2 cross chunk
! boundaries, and so do some of the blocks (the GEMM reads or writes across two physical
! allocations). With beta = 1, each replay adds A_G * B_G to C_G, so C counts the replays.
!
! 0. A series of arrays is allocated, filled and freed: the stack maps 5 chunks and keeps them.
! 1. A, B, C, R are allocated in memory already mapped; A and B are filled, C = 0.
! 2. The NG SGEMMs are captured on a HIP stream into a graph, instantiated once.
! 3. The graph is replayed twice; C is sent to the other rank, which receives it in R.
! 4. The stack grows (BIG), then R2 is allocated, crossing a chunk boundary.
! 5. The same graph is replayed 3 more times; C is exchanged into R2.
! C and the received buffer are checked on the host after each exchange. The values are small
! integers, so single-precision results are exact:
!   A_G (I, K) = F (I) * GK (K, G),  B_G (K, J) = BV (K, J, G, rank)
!   C_G (I, J) = NREP * F (I) * H_G (J, rank),  H_G (J, rank) = SUM_K GK (K, G) * BV (K, J, G, rank)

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

! hipBLAS (hipblas/hipblas.h); scalars alpha and beta on the host (default pointer mode)
INTEGER (C_INT) FUNCTION HIPBLASCREATE (HANDLE) BIND (C, NAME='hipblasCreate')
  IMPORT
  TYPE (C_PTR) :: HANDLE
END FUNCTION

INTEGER (C_INT) FUNCTION HIPBLASDESTROY (HANDLE) BIND (C, NAME='hipblasDestroy')
  IMPORT
  TYPE (C_PTR), VALUE :: HANDLE
END FUNCTION

INTEGER (C_INT) FUNCTION HIPBLASSETSTREAM (HANDLE, STREAM) BIND (C, NAME='hipblasSetStream')
  IMPORT
  TYPE (C_PTR), VALUE :: HANDLE, STREAM
END FUNCTION

INTEGER (C_INT) FUNCTION HIPBLASSGEMM (HANDLE, TRANSA, TRANSB, M, N, K, ALPHA, A, LDA, B, LDB, &
                                     & BETA, C, LDC) BIND (C, NAME='hipblasSgemm')
  IMPORT
  TYPE (C_PTR), VALUE :: HANDLE
  INTEGER (C_INT), VALUE :: TRANSA, TRANSB, M, N, K, LDA, LDB, LDC
  REAL (C_FLOAT) :: ALPHA, BETA
  TYPE (C_PTR), VALUE :: A, B, C
END FUNCTION

END INTERFACE

INTEGER (C_INT), PARAMETER :: HIPSTREAMCAPTUREMODEGLOBAL = 0   ! hip/hip_runtime_api.h
INTEGER (C_INT), PARAMETER :: HIPBLAS_OP_N = 111                ! hipblas-common/hipblas-common.h

! Grouped GEMM sizes (elements, REAL, 4 bytes); the stack maps 64 MiB chunks. With these sizes:
!   A  [  0.0,  65.6) MiB: crosses  64 MiB; block A of group 8 crosses it
!   B  [ 65.6, 170.9) MiB: crosses 128 MiB; block B of group 5 crosses it
!   C  [170.9, 219.4) MiB: crosses 192 MiB; block C of group 4 crosses it
!   R  [219.4, 267.9) MiB: crosses 256 MiB
!   BIG [267.9, 470.1) MiB: stack growth beyond 320 MiB
!   R2 [470.1, 518.6) MiB: crosses 512 MiB
INTEGER, PARAMETER :: M = 1000                   ! rows of A and C (the fields)
INTEGER, PARAMETER :: NG = 8                     ! number of groups (GEMMs)
INTEGER, PARAMETER :: KG (NG) = [2500, 2400, 2300, 2200, 2100, 2000, 1900, 1800]
INTEGER, PARAMETER :: NNG (NG) = [1800, 1740, 1680, 1620, 1560, 1500, 1440, 1380]
INTEGER, PARAMETER :: NBIG = 53000000
! Step 0: 282 MiB in all, so 5 chunks (320 MiB) mapped
INTEGER, PARAMETER :: NW = 5
INTEGER, PARAMETER :: NWSIZE (NW) = [9000000, 23500000, 4100000, 31000000, 6300000]

TYPE TPTR
  REAL, POINTER :: P (:)
END TYPE
TYPE (TPTR) :: W (NW)
REAL, POINTER :: A (:), B (:), C (:), R (:), BIG (:), R2 (:)
INTEGER :: OA (NG), OB (NG), OC (NG), OH (NG)  ! offsets of the blocks (elements, from 0)
INTEGER :: NSA, NSB, NSC, NSN                  ! sizes of A, B, C; SUM (NNG)
INTEGER, ALLOCATABLE :: HOWN (:), HPEER (:)    ! H_G (J, rank) for this rank and for the peer
TYPE (C_PTR) :: STREAM, GRAPH, EXEC, HANDLE
INTEGER (C_SIZE_T) :: INODES
INTEGER :: K, IG, IRANK, ISIZE, IPEER, ILOCAL, IDEV, IERR, IREP, NREP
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

! Block offsets
NSA = 0; NSB = 0; NSC = 0; NSN = 0
DO IG = 1, NG
  OA (IG) = NSA; OB (IG) = NSB; OC (IG) = NSC; OH (IG) = NSN
  NSA = NSA + M * KG (IG)
  NSB = NSB + KG (IG) * NNG (IG)
  NSC = NSC + M * NNG (IG)
  NSN = NSN + NNG (IG)
ENDDO

CALL SAY ('=== 0. allocate a series of arrays, fill them, free them')
DO K = 1, NW
  CALL STACK_ALLOC (W (K)%P, NWSIZE (K))
  CALL SETV (W (K)%P, NWSIZE (K), REAL (K))
ENDDO
DO K = NW, 1, -1
  CALL STACK_FREE (W (K)%P)
ENDDO

CALL SAY ('=== 1. allocate A, B, C, R on the stack; fill A and B, C = 0')
CALL STACK_ALLOC (A, NSA)
CALL STACK_ALLOC (B, NSB)
CALL STACK_ALLOC (C, NSC)
CALL STACK_ALLOC (R, NSC)
IF (IRANK == 0) THEN
  PRINT '(A,I0,A,I0,A)', 'grouped SGEMM: ', NG, ' groups, M = ', M, &
                       & '; group: K, N, chunks spanned by its blocks of A, B, C'
  DO IG = 1, NG
    PRINT '(A,I0,A,I0,A,I0,A,I0,A,I0,A,I0,A)', '  group ', IG, ': K ', KG (IG), ', N ', NNG (IG), &
      & '; A ', STACK_NCHUNKS (A (OA (IG)+1:OA (IG)+M*KG (IG))), &
      & ', B ', STACK_NCHUNKS (B (OB (IG)+1:OB (IG)+KG (IG)*NNG (IG))), &
      & ', C ', STACK_NCHUNKS (C (OC (IG)+1:OC (IG)+M*NNG (IG))), ' chunk(s)'
  ENDDO
ENDIF
DO IG = 1, NG
  CALL INITA (A, NSA, OA (IG), KG (IG), IG)
  CALL INITB (B, NSB, OB (IG), KG (IG), NNG (IG), IG, IRANK)
ENDDO
CALL SETV (C, NSC, 0.)

! Expected values, computed on the host
ALLOCATE (HOWN (NSN), HPEER (NSN))
CALL EXPECTED (HOWN, IRANK)
CALL EXPECTED (HPEER, IPEER)

CALL SAY ('=== 2. capture the grouped SGEMM (hipBLAS) into a HIP graph')
CALL CKRT (HIPSTREAMCREATE (STREAM), 'hipStreamCreate')
CALL CKBL (HIPBLASCREATE (HANDLE), 'hipblasCreate')
CALL CKBL (HIPBLASSETSTREAM (HANDLE, STREAM), 'hipblasSetStream')

CALL CAPTURE (A, NSA, B, NSB, C, NSC)
CALL CKRT (HIPGRAPHGETNODES (GRAPH, C_NULL_PTR, INODES), 'hipGraphGetNodes')
CALL CKRT (HIPGRAPHINSTANTIATEWITHFLAGS (EXEC, GRAPH, 0_C_LONG_LONG), 'hipGraphInstantiate')
IF (IRANK == 0) PRINT '(A,I0,A,I0,A)', 'graph captured: ', INODES, ' node(s) for ', NG, ' SGEMMs'
IF (INODES == 0) THEN
  PRINT '(A,I0,A)', 'rank ', IRANK, ': the graph is empty'
  CALL MPI_ABORT (MPI_COMM_WORLD, 1, IERR)
ENDIF
! Nothing may have run during the capture: C must still be 0
NREP = 0
CALL CHECK ('after the capture (nothing run)')

CALL SAY ('=== 3. replay the graph twice, exchange C into R')
DO IREP = 1, 2
  CALL CKRT (HIPGRAPHLAUNCH (EXEC, STREAM), 'hipGraphLaunch')
  NREP = NREP + 1
ENDDO
CALL CKRT (HIPSTREAMSYNCHRONIZE (STREAM), 'hipStreamSynchronize')
CALL EXCHANGE (C, R, NSC)
CALL CHECK ('after 2 replays', R)

CALL SAY ('=== 4. grow the stack: BIG, then R2')
CALL STACK_ALLOC (BIG, NBIG)
CALL SETV (BIG, NBIG, -1.)
CALL STACK_ALLOC (R2, NSC)

CALL SAY ('=== 5. replay the same graph 3 times, exchange C into R2')
DO IREP = 1, 3
  CALL CKRT (HIPGRAPHLAUNCH (EXEC, STREAM), 'hipGraphLaunch')
  NREP = NREP + 1
ENDDO
CALL CKRT (HIPSTREAMSYNCHRONIZE (STREAM), 'hipStreamSynchronize')
CALL EXCHANGE (C, R2, NSC)
CALL CHECK ('after 5 replays', R2)

CALL SAY ('=== 6. release')
CALL CKRT (HIPGRAPHEXECDESTROY (EXEC), 'hipGraphExecDestroy')
CALL CKRT (HIPGRAPHDESTROY (GRAPH), 'hipGraphDestroy')
CALL CKBL (HIPBLASDESTROY (HANDLE), 'hipblasDestroy')
CALL CKRT (HIPSTREAMDESTROY (STREAM), 'hipStreamDestroy')
CALL STACK_FREE (R2)
CALL STACK_FREE (BIG)
CALL STACK_FREE (R)
CALL STACK_FREE (C)
CALL STACK_FREE (B)
CALL STACK_FREE (A)
CALL STACK_FINAL

IF (IRANK == 0) PRINT '(A)', 'DEMO DONE'
CALL MPI_FINALIZE (IERR)

CONTAINS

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

SUBROUTINE INITA (X, N, IOFF, KK, IGR)

! Block A_IGR (M, KK) at offset IOFF of X: A (I, K) = F (I) * GK (K, IGR), on the GPU

INTEGER, INTENT (IN) :: N, IOFF, KK, IGR
REAL :: X (N)

INTEGER :: I, JK

!$OMP TARGET TEAMS DISTRIBUTE PARALLEL DO COLLAPSE (2) MAP (PRESENT, ALLOC: X)
DO JK = 1, KK
  DO I = 1, M
    X (IOFF + I + (JK - 1) * M) = REAL ((MOD (I, 7) - 3) * (MOD (JK + IGR, 5) - 2))
  ENDDO
ENDDO

END SUBROUTINE

SUBROUTINE INITB (X, N, IOFF, KK, NN, IGR, IR)

! Block B_IGR (KK, NN) at offset IOFF of X: B (K, J) = BV (K, J, IGR, IR), on the GPU

INTEGER, INTENT (IN) :: N, IOFF, KK, NN, IGR, IR
REAL :: X (N)

INTEGER :: JK, J

!$OMP TARGET TEAMS DISTRIBUTE PARALLEL DO COLLAPSE (2) MAP (PRESENT, ALLOC: X)
DO J = 1, NN
  DO JK = 1, KK
    X (IOFF + JK + (J - 1) * KK) = REAL (MOD (JK + 2 * J + IGR + IR, 7) - 3)
  ENDDO
ENDDO

END SUBROUTINE

SUBROUTINE EXPECTED (H, IR)

! H_G (J, IR) = SUM_K GK (K, G) * BV (K, J, G, IR), for all groups, on the host

INTEGER, INTENT (OUT) :: H (NSN)
INTEGER, INTENT (IN) :: IR

INTEGER :: IGR, J, JK

DO IGR = 1, NG
  DO J = 1, NNG (IGR)
    H (OH (IGR) + J) = 0
    DO JK = 1, KG (IGR)
      H (OH (IGR) + J) = H (OH (IGR) + J) + (MOD (JK + IGR, 5) - 2) * (MOD (JK + 2 * J + IGR + IR, 7) - 3)
    ENDDO
  ENDDO
ENDDO

END SUBROUTINE

SUBROUTINE CAPTURE (AA, NNA, BB, NNB, CC, NNC)

! Capture the NG SGEMMs on STREAM into GRAPH. Inside the USE_DEVICE_ADDR region, AA, BB and CC
! are the device arrays, so C_LOC gives the device addresses of the blocks, passed to hipBLAS.

INTEGER, INTENT (IN) :: NNA, NNB, NNC
REAL, TARGET :: AA (NNA), BB (NNB), CC (NNC)

INTEGER :: IGR

!$OMP TARGET DATA USE_DEVICE_ADDR (AA, BB, CC)
IF (IRANK == 0) PRINT '(A,Z0,A,Z0,A,Z0)', 'device addresses of the first blocks: A 0x', &
  & TRANSFER (C_LOC (AA (1)), 0_C_INTPTR_T), ', B 0x', TRANSFER (C_LOC (BB (1)), 0_C_INTPTR_T), &
  & ', C 0x', TRANSFER (C_LOC (CC (1)), 0_C_INTPTR_T)
CALL CKRT (HIPSTREAMBEGINCAPTURE (STREAM, HIPSTREAMCAPTUREMODEGLOBAL), 'hipStreamBeginCapture')
DO IGR = 1, NG
  CALL CKBL (HIPBLASSGEMM (HANDLE, HIPBLAS_OP_N, HIPBLAS_OP_N, M, NNG (IGR), KG (IGR), &
           & 1._C_FLOAT, C_LOC (AA (OA (IGR) + 1)), M, C_LOC (BB (OB (IGR) + 1)), KG (IGR), &
           & 1._C_FLOAT, C_LOC (CC (OC (IGR) + 1)), M), 'hipblasSgemm')
ENDDO
CALL CKRT (HIPSTREAMENDCAPTURE (STREAM, GRAPH), 'hipStreamEndCapture')
!$OMP END TARGET DATA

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

SUBROUTINE CHECK (CDWHEN, RR)

! C must be NREP * F (I) * H_G (J, rank); RR, if given, the peer's C: NREP * F (I) * H_G (J, peer)

CHARACTER (*), INTENT (IN) :: CDWHEN
REAL, OPTIONAL, CONTIGUOUS :: RR (:)

INTEGER :: NBADC, NBADR, NBAD, NBADALL

CALL CHECK1 (C, NSC, HOWN, NBADC)
NBADR = 0
IF (PRESENT (RR)) CALL CHECK1 (RR, NSC, HPEER, NBADR)
NBAD = NBADC + NBADR
CALL MPI_ALLREDUCE (NBAD, NBADALL, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, IERR)
IF (IRANK == 0) THEN
  IF (PRESENT (RR)) THEN
    PRINT '(A,A,A,I0,A,I0,A,A)', 'CHECK ', CDWHEN, ': rank 0 wrong values in C ', NBADC, &
        & ', in received buffer ', NBADR, '; all ranks: ', MERGE ('OK   ', 'WRONG', NBADALL == 0)
  ELSE
    PRINT '(A,A,A,I0,A,A)', 'CHECK ', CDWHEN, ': rank 0 wrong values in C ', NBADC, &
        & '; all ranks: ', MERGE ('OK   ', 'WRONG', NBADALL == 0)
  ENDIF
ENDIF

END SUBROUTINE

SUBROUTINE CHECK1 (X, N, H, NBADX)

! Copy X back to the host and count the values that differ from NREP * F (I) * H_G (J)

INTEGER, INTENT (IN) :: N
REAL :: X (N)
INTEGER, INTENT (IN) :: H (NSN)
INTEGER, INTENT (OUT) :: NBADX

INTEGER :: IGR, I, J

!$OMP TARGET UPDATE FROM (X)
NBADX = 0
DO IGR = 1, NG
  DO J = 1, NNG (IGR)
    DO I = 1, M
      IF (X (OC (IGR) + I + (J - 1) * M) /= REAL (NREP * (MOD (I, 7) - 3) * H (OH (IGR) + J))) &
        & NBADX = NBADX + 1
    ENDDO
  ENDDO
ENDDO

END SUBROUTINE

SUBROUTINE SAY (CD)

CHARACTER (*), INTENT (IN) :: CD

IF (IRANK == 0) PRINT '(A)', CD

END SUBROUTINE

SUBROUTINE CKBL (IRC, CDWHAT)

! Abort if a hipBLAS call failed (hipblasStatus_t)

INTEGER (C_INT), INTENT (IN) :: IRC
CHARACTER (*), INTENT (IN) :: CDWHAT

IF (IRC == 0) RETURN
PRINT '(A,I0,A,A,A,I0)', 'rank ', IRANK, ': ', CDWHAT, ' failed: hipblasStatus_t ', IRC
CALL MPI_ABORT (MPI_COMM_WORLD, 1, IERR)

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
