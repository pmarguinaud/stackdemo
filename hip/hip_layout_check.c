/* Sizes, offsets and enum values of the HIP structures used by stack_mod_hip.F90.
   Compare with the output of hip_layout_check.F90: the two must be identical (diff). */
#include <stdio.h>
#include <stddef.h>
#include <hip/hip_runtime_api.h>

#define OFF(T, F) printf ("offset %s %zu\n", #T "%" #F, offsetof (T, F))

int main (void)
{
  printf ("size %s %zu\n", "hipMemLocation", sizeof (hipMemLocation));
  OFF (hipMemLocation, type);
  OFF (hipMemLocation, id);
  printf ("size %s %zu\n", "hipMemAllocationProp", sizeof (hipMemAllocationProp));
  OFF (hipMemAllocationProp, type);
  OFF (hipMemAllocationProp, requestedHandleTypes);
  OFF (hipMemAllocationProp, location);
  OFF (hipMemAllocationProp, win32HandleMetaData);
  OFF (hipMemAllocationProp, allocFlags.compressionType);
  OFF (hipMemAllocationProp, allocFlags.gpuDirectRDMACapable);
  OFF (hipMemAllocationProp, allocFlags.usage);
  printf ("size %s %zu\n", "hipMemAccessDesc", sizeof (hipMemAccessDesc));
  OFF (hipMemAccessDesc, location);
  OFF (hipMemAccessDesc, flags);
  printf ("enum %s %d\n", "hipMemAllocationTypePinned", (int) hipMemAllocationTypePinned);
  printf ("enum %s %d\n", "hipMemLocationTypeDevice", (int) hipMemLocationTypeDevice);
  printf ("enum %s %d\n", "hipMemAccessFlagsProtReadWrite", (int) hipMemAccessFlagsProtReadWrite);
  printf ("enum %s %d\n", "hipMemAllocationGranularityMinimum", (int) hipMemAllocationGranularityMinimum);
  printf ("enum %s %d\n", "hipDeviceAttributeVirtualMemoryManagementSupported",
          (int) hipDeviceAttributeVirtualMemoryManagementSupported);
  return 0;
}
