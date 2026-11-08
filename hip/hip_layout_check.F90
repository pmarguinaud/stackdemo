PROGRAM HIP_LAYOUT_CHECK

! Sizes, offsets and enum values of the BIND (C) copies of the HIP structures in STACK_MOD_HIP.
! The output must be identical to that of hip_layout_check.c (diff).

USE ISO_C_BINDING
USE STACK_MOD_HIP

IMPLICIT NONE

TYPE (HIPMEMLOCATION), TARGET :: L
TYPE (HIPMEMALLOCATIONPROP), TARGET :: P
TYPE (HIPMEMACCESSDESC), TARGET :: D

PRINT '(A,I0)', 'size hipMemLocation ', C_SIZEOF (L)
CALL OFF ('hipMemLocation%type', C_LOC (L), C_LOC (L%TYPE))
CALL OFF ('hipMemLocation%id', C_LOC (L), C_LOC (L%ID))
PRINT '(A,I0)', 'size hipMemAllocationProp ', C_SIZEOF (P)
CALL OFF ('hipMemAllocationProp%type', C_LOC (P), C_LOC (P%TYPE))
CALL OFF ('hipMemAllocationProp%requestedHandleTypes', C_LOC (P), C_LOC (P%REQUESTEDHANDLETYPES))
CALL OFF ('hipMemAllocationProp%location', C_LOC (P), C_LOC (P%LOCATION))
CALL OFF ('hipMemAllocationProp%win32HandleMetaData', C_LOC (P), C_LOC (P%WIN32HANDLEMETADATA))
CALL OFF ('hipMemAllocationProp%allocFlags.compressionType', C_LOC (P), C_LOC (P%COMPRESSIONTYPE))
CALL OFF ('hipMemAllocationProp%allocFlags.gpuDirectRDMACapable', C_LOC (P), C_LOC (P%GPUDIRECTRDMACAPABLE))
CALL OFF ('hipMemAllocationProp%allocFlags.usage', C_LOC (P), C_LOC (P%USAGE))
PRINT '(A,I0)', 'size hipMemAccessDesc ', C_SIZEOF (D)
CALL OFF ('hipMemAccessDesc%location', C_LOC (D), C_LOC (D%LOCATION))
CALL OFF ('hipMemAccessDesc%flags', C_LOC (D), C_LOC (D%FLAGS))
PRINT '(A,I0)', 'enum hipMemAllocationTypePinned ', HIPMEMALLOCATIONTYPEPINNED
PRINT '(A,I0)', 'enum hipMemLocationTypeDevice ', HIPMEMLOCATIONTYPEDEVICE
PRINT '(A,I0)', 'enum hipMemAccessFlagsProtReadWrite ', HIPMEMACCESSFLAGSPROTREADWRITE
PRINT '(A,I0)', 'enum hipMemAllocationGranularityMinimum ', HIPMEMALLOCATIONGRANULARITYMINIMUM
PRINT '(A,I0)', 'enum hipDeviceAttributeVirtualMemoryManagementSupported ', &
              & HIPDEVICEATTRIBUTEVIRTUALMEMORYMANAGEMENTSUPPORTED

CONTAINS

SUBROUTINE OFF (CDNAME, PBASE, PFIELD)

CHARACTER (*), INTENT (IN) :: CDNAME
TYPE (C_PTR), INTENT (IN) :: PBASE, PFIELD

PRINT '(A,A,A,I0)', 'offset ', CDNAME, ' ', TRANSFER (PFIELD, 0_C_INTPTR_T) - TRANSFER (PBASE, 0_C_INTPTR_T)

END SUBROUTINE

END PROGRAM
