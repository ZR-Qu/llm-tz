#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

#define CANARY_BYTES (16u * 1024u)
#define CANARY_SEED UINT64_C(0x6c6c6d747a746e62)
#define RESIDENCY_CANARY_BYTES 4096u
#define RESIDENCY_SEED UINT64_C(0x746e627265736964)
#define RESIDENCY_STEP UINT64_C(0x9e3779b97f4a7c15)
#define READ_BYTES (256u * 1024u)

static void fill_canary(uint8_t *buffer, size_t size)
{
    uint64_t state = CANARY_SEED;
    size_t i;

    for (i = 0; i < size; ++i) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        buffer[i] = (uint8_t)(state >> 56);
    }
}

static const uint8_t *find_bytes(const uint8_t *buffer, size_t buffer_size,
                                 const uint8_t *needle, size_t needle_size)
{
    if (buffer_size < needle_size)
        return NULL;
    return memmem(buffer, buffer_size, needle, needle_size);
}

static int scanner_selftest(void)
{
    const size_t buffer_size = READ_BYTES + CANARY_BYTES;
    const size_t offset = READ_BYTES - 127;
    uint8_t *buffer = calloc(buffer_size, 1);
    uint8_t *canary = malloc(CANARY_BYTES);
    int rc = 1;

    if (!buffer || !canary)
        goto out;
    fill_canary(canary, CANARY_BYTES);
    memcpy(buffer + offset, canary, CANARY_BYTES);
    if (find_bytes(buffer, buffer_size, canary, CANARY_BYTES) !=
        buffer + offset)
        goto out;
    memset(buffer + offset, 0, CANARY_BYTES);
    if (find_bytes(buffer, buffer_size, canary, CANARY_BYTES))
        goto out;
    puts("MEM_SCAN selftest=pass cross_chunk_match=pass absent_match=pass");
    rc = 0;

out:
    free(canary);
    free(buffer);
    return rc;
}

int main(int argc, char **argv)
{
    char maps_path[64];
    char memory_path[64];
    char line[4096];
    uint8_t *canary = NULL;
    uint8_t *buffer = NULL;
    FILE *maps = NULL;
    int memory = -1;
    unsigned long pid_value;
    char *end = NULL;
    uint64_t scanned = 0;
    uint64_t skipped = 0;
    uint64_t skipped_allowed = 0;
    uint64_t skipped_unexpected = 0;
    uint64_t skipped_device_mappings = 0;
    uint64_t ignored_nonwritable = 0;
    int found = 0;
    int expect_found;
    int rc = 2;
    int writable_only = 0;
    uint64_t canary_seed = CANARY_SEED;
    size_t canary_size = CANARY_BYTES;

    if (argc == 2 && strcmp(argv[1], "--selftest") == 0)
        return scanner_selftest();
    if ((argc != 3 && argc != 4) ||
        (strcmp(argv[2], "present") != 0 && strcmp(argv[2], "absent") != 0)) {
        fprintf(stderr,
                "usage: %s PID present|absent [gate|up|hidden|down] | --selftest\n",
                argv[0]);
        return 2;
    }
    if (argc == 4) {
        uint32_t stage;

        if (strcmp(argv[3], "gate") == 0)
            stage = 1;
        else if (strcmp(argv[3], "up") == 0)
            stage = 2;
        else if (strcmp(argv[3], "hidden") == 0)
            stage = 3;
        else if (strcmp(argv[3], "down") == 0)
            stage = 4;
        else {
            fprintf(stderr, "invalid residency stage: %s\n", argv[3]);
            return 2;
        }
        canary_seed = RESIDENCY_SEED ^ ((uint64_t)stage * RESIDENCY_STEP);
        canary_size = RESIDENCY_CANARY_BYTES;
        writable_only = 1;
    }
    errno = 0;
    pid_value = strtoul(argv[1], &end, 10);
    if (errno || !end || *end || pid_value == 0) {
        fprintf(stderr, "invalid pid: %s\n", argv[1]);
        return 2;
    }
    expect_found = strcmp(argv[2], "present") == 0;
    snprintf(maps_path, sizeof(maps_path), "/proc/%lu/maps", pid_value);
    snprintf(memory_path, sizeof(memory_path), "/proc/%lu/mem", pid_value);
    maps = fopen(maps_path, "r");
    memory = open(memory_path, O_RDONLY | O_CLOEXEC);
    canary = malloc(canary_size);
    buffer = malloc(READ_BYTES + canary_size);
    if (!maps || memory < 0 || !canary || !buffer) {
        perror("open target memory");
        goto out;
    }
    {
        uint64_t state = canary_seed;
        size_t i;

        for (i = 0; i < canary_size; ++i) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            canary[i] = (uint8_t)(state >> 56);
        }
    }

    while (fgets(line, sizeof(line), maps)) {
        unsigned long start;
        unsigned long finish;
        char permissions[5] = { 0 };
        unsigned long cursor;
        size_t carry = 0;

        if (sscanf(line, "%lx-%lx %4s", &start, &finish, permissions) != 3 ||
            permissions[0] != 'r')
            continue;
        if (writable_only && permissions[1] != 'w') {
            ignored_nonwritable += (uint64_t)(finish - start);
            continue;
        }
        if (strstr(line, "/dev/dri/")) {
            uint64_t bytes = (uint64_t)(finish - start);

            skipped += bytes;
            skipped_allowed += bytes;
            skipped_device_mappings++;
            continue;
        }
        cursor = start;
        while (cursor < finish) {
            size_t request = finish - cursor > READ_BYTES ?
                             READ_BYTES : (size_t)(finish - cursor);
            ssize_t count = pread(memory, buffer + carry, request,
                                  (off_t)cursor);
            if (count <= 0) {
                skipped += request;
                if (strstr(line, "[vvar]") ||
                    strstr(line, "[vvar_vclock]") ||
                    strstr(line, "[vsyscall]")) {
                    skipped_allowed += request;
                    printf("MEM_SCAN unreadable=allowed bytes=%zu source=%s",
                           request, line);
                } else {
                    skipped_unexpected += request;
                    printf("MEM_SCAN unreadable=unexpected bytes=%zu source=%s",
                           request, line);
                }
                break;
            }
            scanned += (uint64_t)count;
            if (find_bytes(buffer, carry + (size_t)count,
                           canary, canary_size)) {
                printf("MEM_SCAN verdict=found pid=%lu map=%#lx-%#lx\n",
                       pid_value, start, finish);
                found = 1;
                break;
            }
            {
                size_t total = carry + (size_t)count;
                size_t next_carry = total < canary_size - 1 ?
                                    total : canary_size - 1;

                memmove(buffer, buffer + total - next_carry, next_carry);
                carry = next_carry;
            }
            cursor += (unsigned long)count;
        }
        if (found)
            break;
    }
    printf("MEM_SCAN expected=%s result=%s canary_bytes=%zu scanned=%" PRIu64
           " skipped=%" PRIu64 " skipped_allowed=%" PRIu64
           " skipped_unexpected=%" PRIu64
           " skipped_device_mappings=%" PRIu64
           " ignored_nonwritable=%" PRIu64 "\n",
           expect_found ? "present" : "absent", found ? "found" : "absent",
           canary_size, scanned, skipped, skipped_allowed,
           skipped_unexpected, skipped_device_mappings,
           ignored_nonwritable);
    if (scanned == 0) {
        fprintf(stderr, "no readable target bytes were scanned\n");
        rc = 2;
    } else if (skipped_unexpected != 0) {
        fprintf(stderr, "unexpected readable target mappings were not scanned\n");
        rc = 2;
    } else {
        rc = found == expect_found ? 0 : 1;
    }

out:
    if (memory >= 0)
        close(memory);
    if (maps)
        fclose(maps);
    free(buffer);
    free(canary);
    return rc;
}
