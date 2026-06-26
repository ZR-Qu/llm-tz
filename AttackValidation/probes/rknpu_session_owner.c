// SPDX-License-Identifier: GPL-2.0
#include "rknpu_llmtz_uapi.h"

#include <stdlib.h>
#include <time.h>

static void write_ready_file(const char *path)
{
	FILE *f = fopen(path, "w");

	if (!f) {
		perror("owner ready file");
		exit(1);
	}
	fprintf(f, "ready\n");
	fclose(f);
}

int main(int argc, char **argv)
{
	struct rknpu_llm_tz_prepare_session prepare;
	struct rknpu_llm_tz_measurement measurement;
	uint8_t session_id[RKNPU_LLM_TZ_SESSION_ID_SIZE];
	const char *ready_path;
	int hold_sec;
	int fd;

	if (argc != 3) {
		fprintf(stderr, "usage: %s READY_FILE HOLD_SECONDS\n", argv[0]);
		return 2;
	}
	ready_path = argv[1];
	hold_sec = atoi(argv[2]);
	if (hold_sec <= 0)
		hold_sec = 5;

	fd = open_render_node();
	if (fd < 0)
		return 1;

	if (prepare_session(fd, &prepare)) {
		perror("owner PREPARE_SESSION");
		close(fd);
		return 1;
	}
	if (!session_id_nonzero(prepare.driver_session_id)) {
		fprintf(stderr, "owner PREPARE_SESSION returned zero session id\n");
		close(fd);
		return 1;
	}
	memcpy(session_id, prepare.driver_session_id, sizeof(session_id));
	printf("OWNER: prepared protected RKNPU session\n");

	if (get_measurement(fd, &measurement)) {
		perror("owner GET_MEASUREMENT");
		close(fd);
		return 1;
	}
	printf("OWNER: measured RKNPU driver text_size=%llu\n",
	       (unsigned long long)measurement.text_size);

	if (control_session(fd, DRM_IOCTL_RKNPU_LLM_TZ_ACTIVATE_SESSION,
			    session_id)) {
		perror("owner ACTIVATE_SESSION");
		close(fd);
		return 1;
	}
	printf("OWNER: activated protected session\n");
	write_ready_file(ready_path);
	printf("OWNER: holding active session for %d seconds\n", hold_sec);
	fflush(stdout);

	sleep((unsigned int)hold_sec);

	if (control_session(fd, DRM_IOCTL_RKNPU_LLM_TZ_CLOSE_SESSION,
			    session_id)) {
		perror("owner CLOSE_SESSION");
		close(fd);
		return 1;
	}
	printf("OWNER: closed protected session\n");
	close(fd);
	return 0;
}
