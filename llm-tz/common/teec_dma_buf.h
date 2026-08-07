#ifndef LLM_TZ_TEEC_DMA_BUF_H
#define LLM_TZ_TEEC_DMA_BUF_H

#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <tee_client_api.h>

TEEC_Result TEEC_RegisterSharedMemoryFileDescriptor(
    TEEC_Context *context, TEEC_SharedMemory *shared_memory, int fd);

struct llm_tz_teec_dma_buffer {
    TEEC_SharedMemory shared_memory;
    void *mapping;
    size_t size;
    int fd;
    int allocated_mapping;
    int registered;
};

static int llm_tz_teec_dma_buffer_allocate(
    TEEC_Context *context, size_t size, uint32_t flags,
    struct llm_tz_teec_dma_buffer *buffer, TEEC_Result *teec_result)
{
    static const char *const heap_paths[] = {
        "/dev/dma_heap/cma",
        "/dev/dma_heap/system",
    };
    struct dma_heap_allocation_data allocation = { 0 };
    size_t allocation_size;
    size_t page_size;
    size_t i;
    long page_size_long;
    int heap_fd = -1;

    if (!context || !size || !buffer || !teec_result) {
        errno = EINVAL;
        return -1;
    }
    memset(buffer, 0, sizeof(*buffer));
    buffer->fd = -1;
    *teec_result = TEEC_ERROR_GENERIC;
    allocation.len = size;
    allocation.fd_flags = O_RDWR | O_CLOEXEC;
    for (i = 0; i < sizeof(heap_paths) / sizeof(heap_paths[0]); ++i) {
        heap_fd = open(heap_paths[i], O_RDWR | O_CLOEXEC);
        if (heap_fd < 0)
            continue;
        if (ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &allocation) == 0)
            break;
        close(heap_fd);
        heap_fd = -1;
    }
    if (heap_fd < 0)
        return -1;
    close(heap_fd);
    buffer->fd = (int)allocation.fd;
    buffer->mapping = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED,
                           buffer->fd, 0);
    if (buffer->mapping == MAP_FAILED) {
        buffer->mapping = NULL;
        close(buffer->fd);
        buffer->fd = -1;
        return -1;
    }
    buffer->shared_memory.flags = flags;
    *teec_result = TEEC_RegisterSharedMemoryFileDescriptor(
        context, &buffer->shared_memory, buffer->fd);
    if (*teec_result != TEEC_SUCCESS) {
        munmap(buffer->mapping, size);
        close(buffer->fd);
        memset(&buffer->shared_memory, 0, sizeof(buffer->shared_memory));
        buffer->mapping = NULL;
        buffer->fd = -1;

        page_size_long = sysconf(_SC_PAGESIZE);
        if (page_size_long <= 0) {
            errno = EINVAL;
            return -1;
        }
        page_size = (size_t)page_size_long;
        if (size > SIZE_MAX - (page_size - 1)) {
            errno = ENOMEM;
            return -1;
        }
        allocation_size = (size + page_size - 1) & ~(page_size - 1);
        buffer->mapping = aligned_alloc(page_size, allocation_size);
        if (!buffer->mapping) {
            errno = ENOMEM;
            return -1;
        }
        buffer->allocated_mapping = 1;
        memset(buffer->mapping, 0, allocation_size);
        buffer->shared_memory.buffer = buffer->mapping;
        buffer->shared_memory.size = size;
        buffer->shared_memory.flags = flags;
        *teec_result = TEEC_RegisterSharedMemory(
            context, &buffer->shared_memory);
        if (*teec_result != TEEC_SUCCESS) {
            free(buffer->mapping);
            memset(buffer, 0, sizeof(*buffer));
            buffer->fd = -1;
            return -1;
        }
    }
    buffer->size = size;
    buffer->registered = 1;
    return 0;
}

static int llm_tz_teec_dma_buffer_write(
    struct llm_tz_teec_dma_buffer *buffer, const void *source, size_t size)
{
    struct dma_buf_sync sync = {
        .flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE,
    };

    if (!buffer || !source || !buffer->mapping || size != buffer->size) {
        errno = EINVAL;
        return -1;
    }
    if (buffer->fd >= 0 && ioctl(buffer->fd, DMA_BUF_IOCTL_SYNC, &sync) != 0)
        return -1;
    memcpy(buffer->mapping, source, size);
    if (buffer->fd < 0)
        return 0;
    sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
    return ioctl(buffer->fd, DMA_BUF_IOCTL_SYNC, &sync);
}

static void llm_tz_teec_dma_buffer_release(
    struct llm_tz_teec_dma_buffer *buffer)
{
    if (!buffer)
        return;
    if (buffer->registered)
        TEEC_ReleaseSharedMemory(&buffer->shared_memory);
    if (buffer->allocated_mapping)
        free(buffer->mapping);
    else if (buffer->mapping)
        munmap(buffer->mapping, buffer->size);
    if (buffer->fd >= 0)
        close(buffer->fd);
    memset(buffer, 0, sizeof(*buffer));
    buffer->fd = -1;
}

#endif
