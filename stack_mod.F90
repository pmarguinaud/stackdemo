MODULE STACK_MOD

! A simple extensible stack for GPU memory (OpenACC, CUDA driver VMM API).
!
! Copy of simplestack/stack_mod.F90 for the MPI + CUDA graph demonstrator, with three changes:
!   - chunks are created with gpuDirectRDMACapable = 1 (needed for GPUDirect RDMA with MPI);
!   - STACK_ALLOC says when an array crosses a chunk boundary (two physical allocations);
!   - LVERBOSE (public) switches the prints off, e.g. on all MPI ranks but one.
!
! On the first STACK_ALLOC, a large range of device addresses (RESERVE bytes) is reserved; this
! costs no memory. Physical memory is mapped into the range on demand, CHUNK bytes at a time, when
! the top of the stack passes the end of the mapped memory. Addresses never change, and STACK_FREE
! keeps the chunks mapped, so the next allocations reuse them. STACK_FINAL releases everything.
!
! For testing, a SPACER of physical memory is allocated before each chunk and never used nor
! released, so that two chunks next to each other in the stack are not next to each other in
! physical memory. The addresses printed are virtual addresses, which are contiguous by design.
!
! The arrays returned are host pointers into a host mirror of the range, and the whole range is
! declared to OpenACC once (acc_map_data), so that PRESENT (X) finds the device memory. The
! mirror is never touched unless the program copies data back (UPDATE HOST), so Linux does
! not back it with memory.

USE ISO_C_BINDING
USE OPENACC, ONLY : ACC_INIT, ACC_DEVICE_NVIDIA

IMPLICIT NONE

PRIVATE
PUBLIC :: STACK_ALLOC, STACK_FREE, STACK_FINAL, LVERBOSE

LOGICAL :: LVERBOSE = .TRUE.                 ! print what the stack does

INTEGER (C_SIZE_T), PARAMETER :: RESERVE = 16_C_SIZE_T * 1024**3  ! device address space reserved
INTEGER (C_SIZE_T), PARAMETER :: CHUNK   = 64_C_SIZE_T * 1024**2  ! physical memory mapped at a time
INTEGER (C_SIZE_T), PARAMETER :: SPACER  = 64_C_SIZE_T * 1024**2  ! lost memory between two chunks
INTEGER (8),        PARAMETER :: ALIGN   = 32                     ! in elements: 128 bytes
INTEGER,            PARAMETER :: MAXDEPTH = 1000                  ! maximum number of live arrays
INTEGER (8),        PARAMETER :: RSIZE   = 4                      ! bytes per element (default REAL)

! CUDA driver API structures and constants (cuda.h)
TYPE, BIND (C) :: CUMEMLOCATION
  INTEGER (C_INT) :: TYPE
  INTEGER (C_INT) :: ID
END TYPE

TYPE, BIND (C) :: CUMEMALLOCATIONPROP
  INTEGER (C_INT)     :: TYPE
  INTEGER (C_INT)     :: REQUESTEDHANDLETYPES
  TYPE (CUMEMLOCATION) :: LOCATION
  TYPE (C_PTR)        :: WIN32HANDLEMETADATA
  INTEGER (C_INT64_T) :: ALLOCFLAGS            ! compressionType, gpuDirectRDMACapable, usage, reserved
END TYPE

TYPE, BIND (C) :: CUMEMACCESSDESC
  TYPE (CUMEMLOCATION) :: LOCATION
  INTEGER (C_INT)     :: FLAGS
END TYPE

INTEGER (C_INT), PARAMETER :: CU_MEM_ALLOCATION_TYPE_PINNED = 1
INTEGER (C_INT), PARAMETER :: CU_MEM_LOCATION_TYPE_DEVICE = 1
INTEGER (C_INT), PARAMETER :: CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
INTEGER (C_INT), PARAMETER :: CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0
! allocFlags: byte 0 compressionType, byte 1 gpuDirectRDMACapable, bytes 2-3 usage
INTEGER (C_INT64_T), PARAMETER :: ALLOCFLAGS_GPUDIRECTRDMACAPABLE = 256

INTERFACE

INTEGER (C_INT) FUNCTION CUCTXGETCURRENT (CTX) BIND (C, NAME='cuCtxGetCurrent')
  IMPORT
  TYPE (C_PTR) :: CTX
END FUNCTION

INTEGER (C_INT) FUNCTION CUCTXGETDEVICE (DEV) BIND (C, NAME='cuCtxGetDevice')
  IMPORT
  INTEGER (C_INT) :: DEV
END FUNCTION

INTEGER (C_INT) FUNCTION CUMEMGETALLOCATIONGRANULARITY (GRAN, PROP, OPTION) &
              & BIND (C, NAME='cuMemGetAllocationGranularity')
  IMPORT
  INTEGER (C_SIZE_T) :: GRAN
  TYPE (CUMEMALLOCATIONPROP) :: PROP
  INTEGER (C_INT), VALUE :: OPTION
END FUNCTION

INTEGER (C_INT) FUNCTION CUMEMADDRESSRESERVE (PTR, SIZE, ALIGNMENT, ADDR, FLAGS) &
              & BIND (C, NAME='cuMemAddressReserve')
  IMPORT
  INTEGER (C_INT64_T) :: PTR
  INTEGER (C_SIZE_T), VALUE :: SIZE, ALIGNMENT
  INTEGER (C_INT64_T), VALUE :: ADDR, FLAGS
END FUNCTION

INTEGER (C_INT) FUNCTION CUMEMCREATE (HANDLE, SIZE, PROP, FLAGS) BIND (C, NAME='cuMemCreate')
  IMPORT
  INTEGER (C_INT64_T) :: HANDLE
  INTEGER (C_SIZE_T), VALUE :: SIZE
  TYPE (CUMEMALLOCATIONPROP) :: PROP
  INTEGER (C_INT64_T), VALUE :: FLAGS
END FUNCTION

INTEGER (C_INT) FUNCTION CUMEMMAP (PTR, SIZE, OFFSET, HANDLE, FLAGS) BIND (C, NAME='cuMemMap')
  IMPORT
  INTEGER (C_INT64_T), VALUE :: PTR
  INTEGER (C_SIZE_T), VALUE :: SIZE, OFFSET
  INTEGER (C_INT64_T), VALUE :: HANDLE, FLAGS
END FUNCTION

INTEGER (C_INT) FUNCTION CUMEMSETACCESS (PTR, SIZE, DESC, COUNT) BIND (C, NAME='cuMemSetAccess')
  IMPORT
  INTEGER (C_INT64_T), VALUE :: PTR
  INTEGER (C_SIZE_T), VALUE :: SIZE
  TYPE (CUMEMACCESSDESC) :: DESC
  INTEGER (C_SIZE_T), VALUE :: COUNT
END FUNCTION

INTEGER (C_INT) FUNCTION CUMEMUNMAP (PTR, SIZE) BIND (C, NAME='cuMemUnmap')
  IMPORT
  INTEGER (C_INT64_T), VALUE :: PTR
  INTEGER (C_SIZE_T), VALUE :: SIZE
END FUNCTION

INTEGER (C_INT) FUNCTION CUMEMADDRESSFREE (PTR, SIZE) BIND (C, NAME='cuMemAddressFree')
  IMPORT
  INTEGER (C_INT64_T), VALUE :: PTR
  INTEGER (C_SIZE_T), VALUE :: SIZE
END FUNCTION

INTEGER (C_INT) FUNCTION CUMEMRELEASE (HANDLE) BIND (C, NAME='cuMemRelease')
  IMPORT
  INTEGER (C_INT64_T), VALUE :: HANDLE
END FUNCTION

INTEGER (C_INT) FUNCTION CUMEMGETINFO (FREE, TOTAL) BIND (C, NAME='cuMemGetInfo_v2')
  IMPORT
  INTEGER (C_SIZE_T) :: FREE, TOTAL
END FUNCTION

INTEGER (C_INT) FUNCTION CUGETERRORSTRING (RC, STR) BIND (C, NAME='cuGetErrorString')
  IMPORT
  INTEGER (C_INT), VALUE :: RC
  TYPE (C_PTR) :: STR
END FUNCTION

! C interface of OpenACC: tells the runtime that host range HOST is present at device address DEV
SUBROUTINE ACC_MAP_DATA_C (HOST, DEV, BYTES) BIND (C, NAME='acc_map_data')
  IMPORT
  TYPE (C_PTR), VALUE :: HOST
  INTEGER (C_INT64_T), VALUE :: DEV
  INTEGER (C_SIZE_T), VALUE :: BYTES
END SUBROUTINE

SUBROUTINE ACC_UNMAP_DATA_C (HOST) BIND (C, NAME='acc_unmap_data')
  IMPORT
  TYPE (C_PTR), VALUE :: HOST
END SUBROUTINE

END INTERFACE

! State of the stack
LOGICAL :: LDINIT = .FALSE.
REAL, ALLOCATABLE, TARGET :: MIRROR (:)      ! host mirror of the reserved range
INTEGER (C_INT64_T) :: BASE                    ! device address of the reserved range
INTEGER (C_INT) :: IDEV                        ! CUDA device
INTEGER (C_SIZE_T) :: MAPPED = 0               ! bytes of physical memory mapped
INTEGER (8) :: TOP = 0                         ! elements in use
INTEGER :: DEPTH = 0                           ! number of live arrays
INTEGER (8) :: OFFS (MAXDEPTH), SIZES (MAXDEPTH)

CONTAINS

SUBROUTINE STACK_ALLOC (X, N)

REAL, POINTER :: X (:)
INTEGER, INTENT (IN) :: N

INTEGER (8) :: IOFF

IF (.NOT. LDINIT) CALL STACK_INIT

IF (DEPTH == MAXDEPTH) CALL ABOR ('STACK_ALLOC: too many live arrays')

IOFF = ((TOP + ALIGN - 1) / ALIGN) * ALIGN
IF ((IOFF + N) * RSIZE > RESERVE) THEN
  PRINT '(A,F0.1,A,F0.1,A)', 'STACK_ALLOC: reservation full: ', MIB ((IOFF + N) * RSIZE), &
      & ' MiB requested, ', MIB (RESERVE), ' MiB reserved'
  CALL ABOR ('STACK_ALLOC: reservation full')
ENDIF

DO WHILE (MAPPED < (IOFF + N) * RSIZE)
  CALL MAP_CHUNK
ENDDO

DEPTH = DEPTH + 1
OFFS (DEPTH) = IOFF
SIZES (DEPTH) = N
TOP = IOFF + N

X => MIRROR (IOFF+1:IOFF+N)

IF (LVERBOSE) THEN
  PRINT '(A,I0,A,F0.1,A,I0,A,Z0,A,F0.1,A,F0.1,A)', 'STACK_ALLOC: ', N, ' elements (', &
      & MIB (N * RSIZE), ' MiB) at offset ', IOFF * RSIZE, ' (device 0x', BASE + IOFF * RSIZE, &
      & '); used ', MIB (TOP * RSIZE), ' MiB, mapped ', MIB (MAPPED), ' MiB'
  IF ((IOFF * RSIZE) / CHUNK /= ((IOFF + N) * RSIZE - 1) / CHUNK) &
    & PRINT '(A,F0.1,A)', 'STACK_ALLOC:   this array crosses the chunk boundary at ', &
    & MIB (((IOFF + N) * RSIZE - 1) / CHUNK * CHUNK), ' MiB (two physical allocations)'
ENDIF

END SUBROUTINE

SUBROUTINE STACK_FREE (X)

REAL, POINTER :: X (:)

IF (DEPTH == 0) CALL ABOR ('STACK_FREE: stack is empty')

IF (.NOT. ASSOCIATED (X, MIRROR (OFFS (DEPTH)+1:OFFS (DEPTH)+SIZES (DEPTH)))) &
  & CALL ABOR ('STACK_FREE: not the last array allocated (stack is LIFO)')

TOP = OFFS (DEPTH)
DEPTH = DEPTH - 1
NULLIFY (X)

IF (LVERBOSE) PRINT '(A,I0,A,F0.1,A,F0.1,A)', 'STACK_FREE: ', SIZES (DEPTH+1), ' elements; used ', &
    & MIB (TOP * RSIZE), ' MiB, mapped ', MIB (MAPPED), ' MiB (kept)'

END SUBROUTINE

SUBROUTINE STACK_FINAL

! Release the physical memory, the reserved addresses and the host mirror

INTEGER (C_SIZE_T) :: IOFF

IF (.NOT. LDINIT) RETURN
IF (DEPTH /= 0) CALL ABOR ('STACK_FINAL: arrays still allocated')

CALL ACC_UNMAP_DATA_C (C_LOC (MIRROR))

! One cuMemUnmap per chunk, as each chunk was mapped by its own cuMemMap
DO IOFF = 0, MAPPED - CHUNK, CHUNK
  CALL CK (CUMEMUNMAP (BASE + IOFF, CHUNK), 'cuMemUnmap')
  IF (LVERBOSE) PRINT '(A,F0.1,A,Z0,A,Z0,A)', 'STACK_FINAL: unmapped ', MIB (CHUNK), ' MiB of device memory (device 0x', &
      & BASE + IOFF, ' to 0x', BASE + IOFF + CHUNK - 1, ')'
ENDDO

CALL CK (CUMEMADDRESSFREE (BASE, RESERVE), 'cuMemAddressFree')
DEALLOCATE (MIRROR)

IF (LVERBOSE) PRINT '(A,F0.1,A,F0.1,A)', 'STACK_FINAL: released ', MIB (MAPPED), ' MiB of device memory and ', &
    & MIB (RESERVE), ' MiB of addresses'

MAPPED = 0
TOP = 0
LDINIT = .FALSE.

END SUBROUTINE

SUBROUTINE STACK_INIT

TYPE (C_PTR) :: CTX
TYPE (CUMEMALLOCATIONPROP) :: PROP
INTEGER (C_SIZE_T) :: GRAN

! Let OpenACC create its CUDA context, then use it for the driver API calls
CALL ACC_INIT (ACC_DEVICE_NVIDIA)
CALL CK (CUCTXGETCURRENT (CTX), 'cuCtxGetCurrent')
IF (.NOT. C_ASSOCIATED (CTX)) CALL ABOR ('STACK_INIT: no current CUDA context after ACC_INIT')
CALL CK (CUCTXGETDEVICE (IDEV), 'cuCtxGetDevice')

CALL SET_PROP (PROP)
CALL CK (CUMEMGETALLOCATIONGRANULARITY (GRAN, PROP, CU_MEM_ALLOC_GRANULARITY_MINIMUM), &
       & 'cuMemGetAllocationGranularity')
IF (MOD (CHUNK, GRAN) /= 0) CALL ABOR ('STACK_INIT: CHUNK is not a multiple of the granularity')

CALL CK (CUMEMADDRESSRESERVE (BASE, RESERVE, 0_C_SIZE_T, 0_C_INT64_T, 0_C_INT64_T), &
       & 'cuMemAddressReserve')

ALLOCATE (MIRROR (RESERVE / RSIZE))
CALL ACC_MAP_DATA_C (C_LOC (MIRROR), BASE, RESERVE)

LDINIT = .TRUE.

IF (LVERBOSE) PRINT '(A,I0,A,F0.1,A,Z0,A,F0.1,A,F0.1,A)', 'STACK_INIT: device ', IDEV, ', reserved ', &
    & MIB (RESERVE), ' MiB of addresses at 0x', BASE, ', chunk ', MIB (CHUNK), &
    & ' MiB, granularity ', MIB (GRAN), ' MiB'

END SUBROUTINE

SUBROUTINE MAP_CHUNK

! Map CHUNK bytes of new physical memory at the end of the mapped part of the range

TYPE (CUMEMALLOCATIONPROP) :: PROP
TYPE (CUMEMACCESSDESC) :: DESC
INTEGER (C_INT64_T) :: HANDLE, ISPACER
INTEGER (C_SIZE_T) :: IFREE0, IFREE1, IFREE2, ITOTAL

CALL SET_PROP (PROP)

! Spacer: physical memory that is never mapped nor released (lost until the process exits)
CALL CK (CUMEMGETINFO (IFREE0, ITOTAL), 'cuMemGetInfo')
CALL CK (CUMEMCREATE (ISPACER, SPACER, PROP, 0_C_INT64_T), 'cuMemCreate of spacer (out of device memory?)')
CALL CK (CUMEMGETINFO (IFREE1, ITOTAL), 'cuMemGetInfo')

CALL CK (CUMEMCREATE (HANDLE, CHUNK, PROP, 0_C_INT64_T), 'cuMemCreate (out of device memory?)')
CALL CK (CUMEMMAP (BASE + MAPPED, CHUNK, 0_C_SIZE_T, HANDLE, 0_C_INT64_T), 'cuMemMap')
! The mapping keeps the memory alive; the handle is no longer needed
CALL CK (CUMEMRELEASE (HANDLE), 'cuMemRelease')

DESC%LOCATION%TYPE = CU_MEM_LOCATION_TYPE_DEVICE
DESC%LOCATION%ID = IDEV
DESC%FLAGS = CU_MEM_ACCESS_FLAGS_PROT_READWRITE
CALL CK (CUMEMSETACCESS (BASE + MAPPED, CHUNK, DESC, 1_C_SIZE_T), 'cuMemSetAccess')
CALL CK (CUMEMGETINFO (IFREE2, ITOTAL), 'cuMemGetInfo')

IF (LVERBOSE) THEN
  PRINT '(A,F0.1,A,F0.1,A,F0.1,A)', 'STACK: spacer of ', MIB (SPACER), &
      & ' MiB allocated (lost); device free memory ', MIB (IFREE0), ' -> ', MIB (IFREE1), ' MiB'
  PRINT '(A,F0.1,A,F0.1,A,F0.1,A)', 'STACK: chunk of ', MIB (CHUNK), &
      & ' MiB allocated; device free memory ', MIB (IFREE1), ' -> ', MIB (IFREE2), ' MiB'
  PRINT '(A,F0.1,A,F0.1,A,Z0,A,Z0,A,F0.1,A)', 'STACK: mapped ', MIB (CHUNK), &
      & ' MiB of device memory at offset ', MIB (MAPPED), ' MiB (device 0x', BASE + MAPPED, &
      & ' to 0x', BASE + MAPPED + CHUNK - 1, '); mapped now ', MIB (MAPPED + CHUNK), ' MiB'
ENDIF

MAPPED = MAPPED + CHUNK

END SUBROUTINE

SUBROUTINE SET_PROP (PROP)

TYPE (CUMEMALLOCATIONPROP), INTENT (OUT) :: PROP

PROP%TYPE = CU_MEM_ALLOCATION_TYPE_PINNED
PROP%REQUESTEDHANDLETYPES = 0
PROP%LOCATION%TYPE = CU_MEM_LOCATION_TYPE_DEVICE
PROP%LOCATION%ID = IDEV
PROP%WIN32HANDLEMETADATA = C_NULL_PTR
PROP%ALLOCFLAGS = ALLOCFLAGS_GPUDIRECTRDMACAPABLE

END SUBROUTINE

SUBROUTINE CK (RC, CDWHAT)

! Abort with the CUDA error message if a driver call failed

INTEGER (C_INT), INTENT (IN) :: RC
CHARACTER (*), INTENT (IN) :: CDWHAT

TYPE (C_PTR) :: STR
CHARACTER (KIND=C_CHAR), POINTER :: CH (:)
CHARACTER (128) :: CLMESS
INTEGER :: I, IRC

IF (RC == 0) RETURN

CLMESS = ''
IRC = CUGETERRORSTRING (RC, STR)
IF (IRC == 0 .AND. C_ASSOCIATED (STR)) THEN
  CALL C_F_POINTER (STR, CH, [LEN (CLMESS)])
  DO I = 1, LEN (CLMESS)
    IF (CH (I) == C_NULL_CHAR) EXIT
    CLMESS (I:I) = CH (I)
  ENDDO
ENDIF

PRINT '(A,A,I0,A,A)', CDWHAT, ' failed: error ', RC, ', ', TRIM (CLMESS)
CALL ABOR (CDWHAT)

END SUBROUTINE

SUBROUTINE ABOR (CDMESS)

CHARACTER (*), INTENT (IN) :: CDMESS

PRINT '(A,A)', 'STACK ERROR: ', CDMESS
ERROR STOP 1

END SUBROUTINE

REAL FUNCTION MIB (IBYTES)

INTEGER (8), INTENT (IN) :: IBYTES

MIB = REAL (IBYTES) / 1024.**2

END FUNCTION

END MODULE
