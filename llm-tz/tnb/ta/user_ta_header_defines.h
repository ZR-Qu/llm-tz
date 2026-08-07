#ifndef USER_TA_HEADER_DEFINES_H
#define USER_TA_HEADER_DEFINES_H

#include "tnb_ta.h"

#define TA_UUID TNB_TA_UUID

#define TA_FLAGS TA_FLAG_EXEC_DDR

#define TA_STACK_SIZE (32 * 1024)
#define TA_DATA_SIZE  (1024 * 1024)

#define TA_CURRENT_TA_EXT_PROPERTIES \
	{ "gp.ta.description", USER_TA_PROP_TYPE_STRING, \
	  "LLM-TZ Trusted NPU Backend TA" }, \
	{ "gp.ta.version", USER_TA_PROP_TYPE_U32, \
	  &(const uint32_t){ TNB_TA_ABI_VERSION } }

#endif
