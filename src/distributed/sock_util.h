#ifndef CML_DISTRIBUTED_SOCK_UTIL_H
#define CML_DISTRIBUTED_SOCK_UTIL_H

#include <errno.h>
#include <sys/socket.h>
#include <unistd.h>

/**
 * @brief Connect a TCP socket to @p addr with a fresh socket per attempt, retrying until the peer
 * listens.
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

#endif
