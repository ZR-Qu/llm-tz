// SPDX-License-Identifier: GPL-2.0
#include "rknpu_llmtz_uapi.h"

static int expect_errno(const char *name, int got, int expected)
{
	if (got != expected) {
		fprintf(stderr, "%s: expected errno %d (%s), got %d (%s)\n",
			name, expected, strerror(expected), got, strerror(got));
		return 1;
	}

	printf("DEFENSE: %s blocked with errno %d (%s)\n", name, got, strerror(got));
	return 0;
}

int main(void)
{
	struct rknpu_llm_tz_measurement measurement;
	struct rknpu_llm_tz_prepare_session prepare;
	int fd;
	int ret;
	int failed = 0;

	fd = open_render_node();
	if (fd < 0)
		return 1;

	printf("GREYBOX ATTACKER: learned the private LLM-TZ ioctl ABI and opened RKNPU render node\n");
	printf("GREYBOX ATTACKER: attempting to submit work into the active protected session\n");
	ret = submit_invalid_job(fd);
	if (!ret) {
		fprintf(stderr, "GREYBOX ATTACKER: SUBMIT while ACTIVE unexpectedly succeeded\n");
		failed++;
	} else {
		failed += expect_errno("greybox attacker SUBMIT while ACTIVE", errno,
				       EACCES);
	}

	printf("GREYBOX ATTACKER: attempting to read protected RKNPU measurement\n");
	ret = get_measurement(fd, &measurement);
	if (!ret) {
		fprintf(stderr, "GREYBOX ATTACKER: GET_MEASUREMENT unexpectedly succeeded\n");
		failed++;
	} else {
		failed += expect_errno("greybox attacker GET_MEASUREMENT", errno,
				       EACCES);
	}

	printf("GREYBOX ATTACKER: attempting to prepare a competing protected session\n");
	ret = prepare_session(fd, &prepare);
	if (!ret) {
		fprintf(stderr, "GREYBOX ATTACKER: PREPARE_SESSION unexpectedly succeeded\n");
		failed++;
	} else {
		failed += expect_errno("greybox attacker PREPARE_SESSION", errno,
				       EBUSY);
	}

	close(fd);
	if (failed) {
		fprintf(stderr, "GREYBOX ATTACKER: at least one attack attempt was not blocked\n");
		return 1;
	}

	printf("DEFENSE: malicious client blocked by RKNPU session gate\n");
	return 0;
}
