#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#define DRM_IOCTL_BASE 'd'
#define DRM_COMMAND_BASE 0x40
#define RKNPU_GET_HW_VERSION 0
#define RKNPU_ACT_RESET 6

struct rknpu_action {
	uint32_t flags;
	uint32_t value;
};

#define DRM_IOCTL_RKNPU_ACTION \
	_IOWR(DRM_IOCTL_BASE, DRM_COMMAND_BASE, struct rknpu_action)

static int reset_device(const char *path)
{
	struct rknpu_action action = { .flags = RKNPU_GET_HW_VERSION };
	uint32_t version;
	int saved_errno;
	int fd;

	fd = open(path, O_RDWR | O_CLOEXEC);
	if (fd < 0)
		return errno == EACCES ? -2 : -1;

	if (ioctl(fd, DRM_IOCTL_RKNPU_ACTION, &action) != 0) {
		saved_errno = errno;
		close(fd);
		return saved_errno == ENOTTY ? 1 : -1;
	}
	version = action.value;

	memset(&action, 0, sizeof(action));
	action.flags = RKNPU_ACT_RESET;
	if (ioctl(fd, DRM_IOCTL_RKNPU_ACTION, &action) != 0) {
		saved_errno = errno;
		fprintf(stderr, "%s: RKNPU_ACT_RESET failed: %s\n", path,
			strerror(saved_errno));
		close(fd);
		return -1;
	}

	close(fd);
	printf("RKNPU reset complete: device=%s hw_version=0x%08x\n", path,
	       version);
	return 0;
}

int main(void)
{
	const char *directory = "/dev/dri";
	struct dirent *entry;
	DIR *dir;
	int permission_denied = 0;

	dir = opendir(directory);
	if (!dir) {
		perror(directory);
		return 1;
	}

	while ((entry = readdir(dir)) != NULL) {
		char path[256];
		int ret;

		if (strncmp(entry->d_name, "renderD", 7) != 0)
			continue;
		if (snprintf(path, sizeof(path), "%s/%s", directory,
			     entry->d_name) >= (int)sizeof(path))
			continue;

		ret = reset_device(path);
		if (ret == 0) {
			closedir(dir);
			return 0;
		}
		if (ret == -2)
			permission_denied = 1;
	}

	closedir(dir);
	if (permission_denied)
		fprintf(stderr, "no accessible RKNPU render node; run with sudo\n");
	else
		fprintf(stderr, "no RKNPU render node accepted the action ioctl\n");
	return 1;
}
