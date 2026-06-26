// SPDX-License-Identifier: GPL-2.0
#ifndef ATTACKVALIDATION_RKNPU_LLMTZ_UAPI_H
#define ATTACKVALIDATION_RKNPU_LLMTZ_UAPI_H

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#if defined(__GNUC__)
#define UNUSED_FN __attribute__((unused))
#else
#define UNUSED_FN
#endif

#define DRM_COMMAND_BASE 0x40
#define RKNPU_LLM_TZ_UAPI_VERSION 1
#define RKNPU_LLM_TZ_SESSION_ID_SIZE 32
#define RKNPU_LLM_TZ_SHA256_SIZE 32
#define RKNPU_SUBMIT 0x01
#define RKNPU_LLM_TZ_PREPARE_SESSION 0x06
#define RKNPU_LLM_TZ_GET_MEASUREMENT 0x07
#define RKNPU_LLM_TZ_ACTIVATE_SESSION 0x08
#define RKNPU_LLM_TZ_CLOSE_SESSION 0x09

struct rknpu_llm_tz_prepare_session {
	uint32_t version;
	uint32_t flags;
	uint8_t driver_session_id[RKNPU_LLM_TZ_SESSION_ID_SIZE];
	uint32_t reserved[8];
};

struct rknpu_llm_tz_measurement {
	uint32_t version;
	uint32_t flags;
	uint8_t driver_session_id[RKNPU_LLM_TZ_SESSION_ID_SIZE];
	uint32_t driver_version_code;
	uint32_t reserved0;
	uint64_t text_start;
	uint64_t text_size;
	uint8_t text_sha256[RKNPU_LLM_TZ_SHA256_SIZE];
	uint32_t reserved[8];
};

struct rknpu_llm_tz_session_control {
	uint32_t version;
	uint32_t flags;
	uint8_t driver_session_id[RKNPU_LLM_TZ_SESSION_ID_SIZE];
	uint32_t reserved[8];
};

struct rknpu_subcore_task {
	uint32_t task_start;
	uint32_t task_number;
};

struct rknpu_submit {
	uint32_t flags;
	uint32_t timeout;
	uint32_t task_start;
	uint32_t task_number;
	uint32_t task_counter;
	int32_t priority;
	uint64_t task_obj_addr;
	uint32_t iommu_domain_id;
	uint32_t reserved;
	uint64_t task_base_addr;
	int64_t hw_elapse_time;
	uint32_t core_mask;
	int32_t fence_fd;
	struct rknpu_subcore_task subcore_task[5];
};

#define DRM_IOCTL_RKNPU_SUBMIT \
	_IOWR('d', DRM_COMMAND_BASE + RKNPU_SUBMIT, struct rknpu_submit)
#define DRM_IOCTL_RKNPU_LLM_TZ_PREPARE_SESSION \
	_IOWR('d', DRM_COMMAND_BASE + RKNPU_LLM_TZ_PREPARE_SESSION, \
	      struct rknpu_llm_tz_prepare_session)
#define DRM_IOCTL_RKNPU_LLM_TZ_GET_MEASUREMENT \
	_IOWR('d', DRM_COMMAND_BASE + RKNPU_LLM_TZ_GET_MEASUREMENT, \
	      struct rknpu_llm_tz_measurement)
#define DRM_IOCTL_RKNPU_LLM_TZ_ACTIVATE_SESSION \
	_IOWR('d', DRM_COMMAND_BASE + RKNPU_LLM_TZ_ACTIVATE_SESSION, \
	      struct rknpu_llm_tz_session_control)
#define DRM_IOCTL_RKNPU_LLM_TZ_CLOSE_SESSION \
	_IOWR('d', DRM_COMMAND_BASE + RKNPU_LLM_TZ_CLOSE_SESSION, \
	      struct rknpu_llm_tz_session_control)

static int open_render_node(void)
{
	DIR *dir;
	struct dirent *ent;
	char path[128];
	int fd = -1;

	dir = opendir("/dev/dri");
	if (!dir) {
		perror("opendir /dev/dri");
		return -1;
	}

	while ((ent = readdir(dir)) != NULL) {
		if (strncmp(ent->d_name, "renderD", 7) != 0)
			continue;
		if (strlen(ent->d_name) + strlen("/dev/dri/") >= sizeof(path))
			continue;

		snprintf(path, sizeof(path), "/dev/dri/%s", ent->d_name);
		fd = open(path, O_RDWR | O_CLOEXEC);
		if (fd >= 0) {
			printf("opened %s\n", path);
			break;
		}
	}

	closedir(dir);
	if (fd < 0)
		fprintf(stderr, "no usable /dev/dri/renderD* node found\n");

	return fd;
}

static int prepare_session(int fd, struct rknpu_llm_tz_prepare_session *args)
{
	memset(args, 0, sizeof(*args));
	args->version = RKNPU_LLM_TZ_UAPI_VERSION;
	return ioctl(fd, DRM_IOCTL_RKNPU_LLM_TZ_PREPARE_SESSION, args);
}

static int get_measurement(int fd, struct rknpu_llm_tz_measurement *args)
{
	memset(args, 0, sizeof(*args));
	args->version = RKNPU_LLM_TZ_UAPI_VERSION;
	return ioctl(fd, DRM_IOCTL_RKNPU_LLM_TZ_GET_MEASUREMENT, args);
}

static int UNUSED_FN control_session(int fd, unsigned long request,
				     const uint8_t session_id[RKNPU_LLM_TZ_SESSION_ID_SIZE])
{
	struct rknpu_llm_tz_session_control args;

	memset(&args, 0, sizeof(args));
	args.version = RKNPU_LLM_TZ_UAPI_VERSION;
	memcpy(args.driver_session_id, session_id, sizeof(args.driver_session_id));
	return ioctl(fd, request, &args);
}

static int UNUSED_FN submit_invalid_job(int fd)
{
	struct rknpu_submit args;

	memset(&args, 0, sizeof(args));
	return ioctl(fd, DRM_IOCTL_RKNPU_SUBMIT, &args);
}

static int UNUSED_FN session_id_nonzero(const uint8_t id[RKNPU_LLM_TZ_SESSION_ID_SIZE])
{
	size_t i;

	for (i = 0; i < RKNPU_LLM_TZ_SESSION_ID_SIZE; i++) {
		if (id[i])
			return 1;
	}

	return 0;
}

#endif
