MODULE STACK_MOD_HIP

! A simple extensible stack for GPU memory: AMD version (OpenMP target offload, HIP VMM API).
!
! Port of stack_mod.F90 (OpenACC, CUDA driver VMM API); same interface and same behaviour:
!   - on the first STACK_ALLOC, RESERVE bytes of device addresses are reserved (hipMemAddressReserve);
!   - physical memory is mapped on demand, CHUNK bytes at a time, each chunk a physical allocation
!     of its own (hipMemCreate, hipMemMap, hipMemSetAccess); addresses never move;
!   - STACK_FREE keeps the chunks; STACK_FINAL releases everything;
!   - the arrays returned are host pointers into a host mirror of the range, and the whole range
!     is declared to OpenMP once (omp_target_associate_ptr), so that MAP (PRESENT, ALLOC: X),
!     TARGET UPDATE FROM (X) and USE_DEVICE_ADDR (X) work as for any mapped array.
!
! Differences with the CUDA version:
!   - no context: the stack uses the OpenMP default device, and makes it the current HIP device
!     (hipSetDevice); OpenMP and HIP number the GPUs of the node in the same order (both list the
!     GPU agents of ROCr);
!   - allocFlags is 4 bytes in HIP (compressionType, gpuDirectRDMACapable, usage), 8 in CUDA;
!   - the device must report hipDeviceAttributeVirtualMemoryManagementSupported.
! The layouts and enum values below are checked by hip/hip_layout_check.{c,F90}.

USE ISO_C_BINDING
USE OMP_LIB, ONLY : OMP_GET_DEFAULT_DEVICE

IMPLICIT NONE

PRIVATE
PUBLIC :: STACK_ALLOC, STACK_FREE, STACK_FINAL, STACK_NCHUNKS, LVERBOSE
! Public for hip/hip_layout_check.F90 only
PUBLIC :: HIPMEMLOCATION, HIPMEMALLOCATIONPROP, HIPMEMACCESSDESC, &
        & HIPMEMALLOCATIONTYPEPINNED, HIPMEMLOCATIONTYPEDEVICE, HIPMEMACCESSFLAGSPROTREADWRITE, &
        & HIPMEMALLOCATIONGRANULARITYMINIMUM, HIPDEVICEATTRIBUTEVIRTUALMEMORYMANAGEMENTSUPPORTED

LOGICAL :: LVERBOSE = .TRUE.                 ! print what the stack does

INTEGER (C_SIZE_T), PARAMETER :: RESERVE = 16_C_SIZE_T * 1024**3  ! device address space reserved
#ifndef STACK_CHUNK_MIB
#define STACK_CHUNK_MIB 64
#endif
INTEGER (C_SIZE_T), PARAMETER :: CHUNK   = STACK_CHUNK_MIB * 1024_C_SIZE_T**2  ! physical memory mapped at a time
INTEGER (8),        PARAMETER :: ALIGN   = 32                     ! in elements: 128 bytes
INTEGER,            PARAMETER :: MAXDEPTH = 1000                  ! maximum number of live arrays
INTEGER (8),        PARAMETER :: RSIZE   = 4                      ! bytes per element (default REAL)

! HIP structures and constants (hip/hip_runtime_api.h, hip/driver_types.h)
TYPE, BIND (C) :: HIPMEMLOCATION
  INTEGER (C_INT) :: TYPE
  INTEGER (C_INT) :: ID
END TYPE

TYPE, BIND (C) :: HIPMEMALLOCATIONPROP
  INTEGER (C_INT)        :: TYPE
  INTEGER (C_INT)        :: REQUESTEDHANDLETYPES
  TYPE (HIPMEMLOCATION)  :: LOCATION
  TYPE (C_PTR)           :: WIN32HANDLEMETADATA
  INTEGER (C_INT8_T)     :: COMPRESSIONTYPE        ! allocFlags (4 bytes in HIP)
  INTEGER (C_INT8_T)     :: GPUDIRECTRDMACAPABLE
  INTEGER (C_SHORT)      :: USAGE
END TYPE

TYPE, BIND (C) :: HIPMEMACCESSDESC
  TYPE (HIPMEMLOCATION) :: LOCATION
  INTEGER (C_INT)       :: FLAGS
END TYPE

INTEGER (C_INT), PARAMETER :: HIPMEMALLOCATIONTYPEPINNED = 1
INTEGER (C_INT), PARAMETER :: HIPMEMLOCATIONTYPEDEVICE = 1
INTEGER (C_INT), PARAMETER :: HIPMEMACCESSFLAGSPROTREADWRITE = 3
INTEGER (C_INT), PARAMETER :: HIPMEMALLOCATIONGRANULARITYMINIMUM = 0
INTEGER (C_INT), PARAMETER :: HIPDEVICEATTRIBUTEVIRTUALMEMORYMANAGEMENTSUPPORTED = 89

INTERFACE

INTEGER (C_INT) FUNCTION HIPSETDEVICE (DEV) BIND (C, NAME='hipSetDevice')
  IMPORT
  INTEGER (C_INT), VALUE :: DEV
END FUNCTION

INTEGER (C_INT) FUNCTION HIPDEVICEGETATTRIBUTE (VAL, ATTR, DEV) BIND (C, NAME='hipDeviceGetAttribute')
  IMPORT
  INTEGER (C_INT) :: VAL
  INTEGER (C_INT), VALUE :: ATTR, DEV
END FUNCTION

INTEGER (C_INT) FUNCTION HIPMEMGETALLOCATIONGRANULARITY (GRAN, PROP, OPTION) &
              & BIND (C, NAME='hipMemGetAllocationGranularity')
  IMPORT
  INTEGER (C_SIZE_T) :: GRAN
  TYPE (HIPMEMALLOCATIONPROP) :: PROP
  INTEGER (C_INT), VALUE :: OPTION
END FUNCTION

INTEGER (C_INT) FUNCTION HIPMEMADDRESSRESERVE (PTR, SIZE, ALIGNMENT, ADDR, FLAGS) &
              & BIND (C, NAME='hipMemAddressReserve')
  IMPORT
  INTEGER (C_INT64_T) :: PTR
  INTEGER (C_SIZE_T), VALUE :: SIZE, ALIGNMENT
  INTEGER (C_INT64_T), VALUE :: ADDR, FLAGS
END FUNCTION

INTEGER (C_INT) FUNCTION HIPMEMCREATE (HANDLE, SIZE, PROP, FLAGS) BIND (C, NAME='hipMemCreate')
  IMPORT
  INTEGER (C_INT64_T) :: HANDLE
  INTEGER (C_SIZE_T), VALUE :: SIZE
  TYPE (HIPMEMALLOCATIONPROP) :: PROP
  INTEGER (C_INT64_T), VALUE :: FLAGS
END FUNCTION

INTEGER (C_INT) FUNCTION HIPMEMMAP (PTR, SIZE, OFFSET, HANDLE, FLAGS) BIND (C, NAME='hipMemMap')
  IMPORT
  INTEGER (C_INT64_T), VALUE :: PTR
  INTEGER (C_SIZE_T), VALUE :: SIZE, OFFSET
  INTEGER (C_INT64_T), VALUE :: HANDLE, FLAGS
END FUNCTION

INTEGER (C_INT) FUNCTION HIPMEMSETACCESS (PTR, SIZE, DESC, COUNT) BIND (C, NAME='hipMemSetAccess')
  IMPORT
  INTEGER (C_INT64_T), VALUE :: PTR
  INTEGER (C_SIZE_T), VALUE :: SIZE
  TYPE (HIPMEMACCESSDESC) :: DESC
  INTEGER (C_SIZE_T), VALUE :: COUNT
END FUNCTION

INTEGER (C_INT) FUNCTION HIPMEMUNMAP (PTR, SIZE) BIND (C, NAME='hipMemUnmap')
  IMPORT
  INTEGER (C_INT64_T), VALUE :: PTR
  INTEGER (C_SIZE_T), VALUE :: SIZE
END FUNCTION

INTEGER (C_INT) FUNCTION HIPMEMADDRESSFREE (PTR, SIZE) BIND (C, NAME='hipMemAddressFree')
  IMPORT
  INTEGER (C_INT64_T), VALUE :: PTR
  INTEGER (C_SIZE_T), VALUE :: SIZE
END FUNCTION

INTEGER (C_INT) FUNCTION HIPMEMRELEASE (HANDLE) BIND (C, NAME='hipMemRelease')
  IMPORT
  INTEGER (C_INT64_T), VALUE :: HANDLE
END FUNCTION

INTEGER (C_INT) FUNCTION HIPMEMGETINFO (FREE, TOTAL) BIND (C, NAME='hipMemGetInfo')
  IMPORT
  INTEGER (C_SIZE_T) :: FREE, TOTAL
END FUNCTION

TYPE (C_PTR) FUNCTION HIPGETERRORSTRING (RC) BIND (C, NAME='hipGetErrorString')
  IMPORT
  INTEGER (C_INT), VALUE :: RC
END FUNCTION

! OpenMP: host range HOST is present on device DEV at device address DPTR
INTEGER (C_INT) FUNCTION OMP_TARGET_ASSOCIATE_PTR_C (HOST, DPTR, BYTES, DOFF, DEV) &
              & BIND (C, NAME='omp_target_associate_ptr')
  IMPORT
  TYPE (C_PTR), VALUE :: HOST, DPTR
  INTEGER (C_SIZE_T), VALUE :: BYTES, DOFF
  INTEGER (C_INT), VALUE :: DEV
END FUNCTION

INTEGER (C_INT) FUNCTION OMP_TARGET_DISASSOCIATE_PTR_C (HOST, DEV) &
              & BIND (C, NAME='omp_target_disassociate_ptr')
  IMPORT
  TYPE (C_PTR), VALUE :: HOST
  INTEGER (C_INT), VALUE :: DEV
END FUNCTION

END INTERFACE

! State of the stack
LOGICAL :: LDINIT = .FALSE.
REAL, ALLOCATABLE, TARGET :: MIRROR (:)      ! host mirror of the reserved range
INTEGER (C_INT64_T) :: BASE                    ! device address of the reserved range
INTEGER (C_INT) :: IDEV                        ! OpenMP and HIP device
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

INTEGER FUNCTION STACK_NCHUNKS (X)

! Number of chunks (physical allocations) spanned by X, a contiguous section of an array of the stack

REAL, INTENT (IN), TARGET :: X (:)

INTEGER (8) :: IOFF

IOFF = (TRANSFER (C_LOC (X (1)), 0_C_INTPTR_T) - TRANSFER (C_LOC (MIRROR (1)), 0_C_INTPTR_T)) / RSIZE
STACK_NCHUNKS = INT (((IOFF + SIZE (X, KIND=8)) * RSIZE - 1) / CHUNK - (IOFF * RSIZE) / CHUNK) + 1

END FUNCTION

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

IF (OMP_TARGET_DISASSOCIATE_PTR_C (C_LOC (MIRROR), IDEV) /= 0) &
  & CALL ABOR ('STACK_FINAL: omp_target_disassociate_ptr failed')

! One hipMemUnmap per chunk, as each chunk was mapped by its own hipMemMap
DO IOFF = 0, MAPPED - CHUNK, CHUNK
  CALL CK (HIPMEMUNMAP (BASE + IOFF, CHUNK), 'hipMemUnmap')
  IF (LVERBOSE) PRINT '(A,F0.1,A,Z0,A,Z0,A)', 'STACK_FINAL: unmapped ', MIB (CHUNK), ' MiB of device memory (device 0x', &
      & BASE + IOFF, ' to 0x', BASE + IOFF + CHUNK - 1, ')'
ENDDO

CALL CK (HIPMEMADDRESSFREE (BASE, RESERVE), 'hipMemAddressFree')
DEALLOCATE (MIRROR)

IF (LVERBOSE) PRINT '(A,F0.1,A,F0.1,A)', 'STACK_FINAL: released ', MIB (MAPPED), ' MiB of device memory and ', &
    & MIB (RESERVE), ' MiB of addresses'

MAPPED = 0
TOP = 0
LDINIT = .FALSE.

END SUBROUTINE

SUBROUTINE STACK_INIT

TYPE (HIPMEMALLOCATIONPROP) :: PROP
INTEGER (C_SIZE_T) :: GRAN
INTEGER (C_INT) :: IVMM

! The OpenMP default device is the HIP device used for the VMM calls
IDEV = OMP_GET_DEFAULT_DEVICE ()
CALL CK (HIPSETDEVICE (IDEV), 'hipSetDevice')

CALL CK (HIPDEVICEGETATTRIBUTE (IVMM, HIPDEVICEATTRIBUTEVIRTUALMEMORYMANAGEMENTSUPPORTED, IDEV), &
       & 'hipDeviceGetAttribute (VirtualMemoryManagementSupported)')
IF (IVMM /= 1) CALL ABOR ('STACK_INIT: the device does not support the HIP virtual memory management API')

CALL SET_PROP (PROP)
CALL CK (HIPMEMGETALLOCATIONGRANULARITY (GRAN, PROP, HIPMEMALLOCATIONGRANULARITYMINIMUM), &
       & 'hipMemGetAllocationGranularity')
IF (MOD (CHUNK, GRAN) /= 0) CALL ABOR ('STACK_INIT: CHUNK is not a multiple of the granularity')

CALL CK (HIPMEMADDRESSRESERVE (BASE, RESERVE, 0_C_SIZE_T, 0_C_INT64_T, 0_C_INT64_T), &
       & 'hipMemAddressReserve')

ALLOCATE (MIRROR (RESERVE / RSIZE))
IF (OMP_TARGET_ASSOCIATE_PTR_C (C_LOC (MIRROR), TRANSFER (BASE, C_NULL_PTR), RESERVE, 0_C_SIZE_T, IDEV) /= 0) &
  & CALL ABOR ('STACK_INIT: omp_target_associate_ptr failed')

LDINIT = .TRUE.

IF (LVERBOSE) PRINT '(A,I0,A,F0.1,A,Z0,A,F0.1,A,F0.1,A)', 'STACK_INIT: device ', IDEV, ', reserved ', &
    & MIB (RESERVE), ' MiB of addresses at 0x', BASE, ', chunk ', MIB (CHUNK), &
    & ' MiB, granularity ', MIB (GRAN) * 1024., ' KiB'

END SUBROUTINE

SUBROUTINE MAP_CHUNK

! Map CHUNK bytes of new physical memory at the end of the mapped part of the range

TYPE (HIPMEMALLOCATIONPROP) :: PROP
TYPE (HIPMEMACCESSDESC) :: DESC
INTEGER (C_INT64_T) :: HANDLE
INTEGER (C_SIZE_T) :: IFREE1, IFREE2, ITOTAL

CALL SET_PROP (PROP)

CALL CK (HIPMEMGETINFO (IFREE1, ITOTAL), 'hipMemGetInfo')
CALL CK (HIPMEMCREATE (HANDLE, CHUNK, PROP, 0_C_INT64_T), 'hipMemCreate (out of device memory?)')
CALL CK (HIPMEMMAP (BASE + MAPPED, CHUNK, 0_C_SIZE_T, HANDLE, 0_C_INT64_T), 'hipMemMap')
! The mapping keeps the memory alive; the handle is no longer needed
CALL CK (HIPMEMRELEASE (HANDLE), 'hipMemRelease')

DESC%LOCATION%TYPE = HIPMEMLOCATIONTYPEDEVICE
DESC%LOCATION%ID = IDEV
DESC%FLAGS = HIPMEMACCESSFLAGSPROTREADWRITE
CALL CK (HIPMEMSETACCESS (BASE + MAPPED, CHUNK, DESC, 1_C_SIZE_T), 'hipMemSetAccess')
CALL CK (HIPMEMGETINFO (IFREE2, ITOTAL), 'hipMemGetInfo')

IF (LVERBOSE) THEN
  PRINT '(A,F0.1,A,F0.1,A,F0.1,A)', 'STACK: chunk of ', MIB (CHUNK), &
      & ' MiB allocated; device free memory ', MIB (IFREE1), ' -> ', MIB (IFREE2), ' MiB'
  PRINT '(A,F0.1,A,F0.1,A,Z0,A,Z0,A,F0.1,A)', 'STACK: mapped ', MIB (CHUNK), &
      & ' MiB of device memory at offset ', MIB (MAPPED), ' MiB (device 0x', BASE + MAPPED, &
      & ' to 0x', BASE + MAPPED + CHUNK - 1, '); mapped now ', MIB (MAPPED + CHUNK), ' MiB'
ENDIF

MAPPED = MAPPED + CHUNK

END SUBROUTINE

SUBROUTINE SET_PROP (PROP)

TYPE (HIPMEMALLOCATIONPROP), INTENT (OUT) :: PROP

PROP%TYPE = HIPMEMALLOCATIONTYPEPINNED
PROP%REQUESTEDHANDLETYPES = 0
PROP%LOCATION%TYPE = HIPMEMLOCATIONTYPEDEVICE
PROP%LOCATION%ID = IDEV
PROP%WIN32HANDLEMETADATA = C_NULL_PTR
PROP%COMPRESSIONTYPE = 0
PROP%GPUDIRECTRDMACAPABLE = 1
PROP%USAGE = 0

END SUBROUTINE

SUBROUTINE CK (RC, CDWHAT)

! Abort with the HIP error message if a call failed

INTEGER (C_INT), INTENT (IN) :: RC
CHARACTER (*), INTENT (IN) :: CDWHAT

CHARACTER (KIND=C_CHAR), POINTER :: CH (:)
CHARACTER (128) :: CLMESS
INTEGER :: I

IF (RC == 0) RETURN

CLMESS = ''
CALL C_F_POINTER (HIPGETERRORSTRING (RC), CH, [LEN (CLMESS)])
DO I = 1, LEN (CLMESS)
  IF (CH (I) == C_NULL_CHAR) EXIT
  CLMESS (I:I) = CH (I)
ENDDO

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
