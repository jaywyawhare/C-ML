#ifndef CML_DISTRIBUTED_SOCK_UTIL_H
#define CML_DISTRIBUTED_SOCK_UTIL_H

#include <errno.h>
#include <sys/socket.h>
#include <unistd.h>

/**
 * Connect a TCP socket, retrying until the peer listens; returns the socket, or -1 on failure.
 * @param addr (const struct sockaddr*)
 * @param len (socklen_t)
 * @param retries (int)
 * @param delay_us (unsigned)
 * @return (int)
 */
static inline int cml_sock_connect_retry(const struct sockaddr* addr, socklen_t len, int retries,
                                         unsigned delay_us) {
    for (int i = 0; i < retries; i++) {
        int fd = socket(addr->sa_family, SOCK_STREAM, 0);
        if (fd < 0)
            return -1;
        if (connect(fd, addr, len) == 0)
            return fd;
        int saved = errno;
        close(fd);
        errno = saved;
        usleep(delay_us);
    }
    return -1;
}

/**
 * Send exactly len bytes, retrying short writes and EINTR; 0 on success, -1 on error.
 * @param fd (int)
 * @param buf (const void*)
 * @param len (size_t)
 * @param flags (int) - send(2) flags
 * @return (int)
 */
static inline int cml_sock_send_all(int fd, const void* buf, size_t len, int flags) {
    const char* p = (const char*)buf;
    while (len > 0) {
        ssize_t n = send(fd, p, len, flags);
        if (n <= 0) {
            if (n < 0 && errno == EINTR)
                continue;
            return -1;
        }
        p += n;
        len -= (size_t)n;
    }
    return 0;
}

/**
 * Receive exactly len bytes, retrying short reads and EINTR; -1 on error or if the peer closed.
 * @param fd (int)
 * @param buf (void*)
 * @param len (size_t)
 * @return (int)
 */
static inline int cml_sock_recv_all(int fd, void* buf, size_t len) {
    char* p = (char*)buf;
    while (len > 0) {
        ssize_t n = recv(fd, p, len, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR)
                continue;
            return -1;
        }
        p += n;
        len -= (size_t)n;
    }
    return 0;
}

#endif
