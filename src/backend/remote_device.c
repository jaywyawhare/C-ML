#include "backend/remote_device.h"
#include "backend/device.h"
#include "core/logging.h"
#include "core/config.h"

#include <stdio.h>
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef __linux__
#include <dlfcn.h>
#include "alloc/cml_allocator.h"
#define CML_HAS_DLFCN 1
#endif

typedef struct {
    uint32_t opcode;
    uint32_t payload_size;
} MsgHeader;

typedef struct {
    uint32_t status;
    uint32_t payload_size;
} RespHeader;

/**
 * Send exactly len bytes, retrying on partial sends and EINTR.
 * @param fd (int)
 * @param buf (const void*)
 * @param len (size_t)
 * @return (int)
 */
static int send_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t sent      = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR)
                continue;
            return -1;
        }
        sent += (size_t)n;
    }
    return 0;
}

/**
 * Receive exactly len bytes, retrying on partial reads and EINTR.
 * @param fd (int)
 * @param buf (void*)
 * @param len (size_t)
 * @return (int)
 */
static int recv_all(int fd, void* buf, size_t len) {
    uint8_t* p = (uint8_t*)buf;
    size_t got = 0;
    while (got < len) {
        ssize_t n = recv(fd, p + got, len - got, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR)
                continue;
            return -1;
        }
        got += (size_t)n;
    }
    return 0;
}

/**
 * Send a request: opcode/size header (network byte order) then the payload.
 * @param fd (int)
 * @param opcode (uint32_t)
 * @param payload (const void*)
 * @param payload_size (uint32_t)
 * @return (int)
 */
static int send_msg(int fd, uint32_t opcode, const void* payload, uint32_t payload_size) {
    MsgHeader hdr = {.opcode = htonl(opcode), .payload_size = htonl(payload_size)};
    if (send_all(fd, &hdr, sizeof(hdr)) != 0)
        return -1;
    if (payload_size > 0 && payload) {
        if (send_all(fd, payload, payload_size) != 0)
            return -1;
    }
    return 0;
}

/**
 * Receive a response header and up to cap payload bytes, discarding the rest
 * so a peer-supplied size can never overrun the caller's buffer.
 * @param fd (int)
 * @param status (uint32_t*)
 * @param payload (void*)
 * @param cap (uint32_t)
 * @param payload_size (uint32_t*)
 * @return (int)
 */
static int recv_resp(int fd, uint32_t* status, void* payload, uint32_t cap,
                     uint32_t* payload_size) {
    RespHeader rhdr;
    if (recv_all(fd, &rhdr, sizeof(rhdr)) != 0)
        return -1;
    *status        = ntohl(rhdr.status);
    uint32_t psize = ntohl(rhdr.payload_size);
    if (payload_size)
        *payload_size = psize;
    uint32_t keep = payload ? (psize < cap ? psize : cap) : 0;
    if (keep > 0 && recv_all(fd, payload, keep) != 0)
        return -1;
    if (psize > keep) {
        uint8_t discard[4096];
        uint32_t remaining = psize - keep;
        while (remaining > 0) {
            uint32_t chunk = remaining < sizeof(discard) ? remaining : sizeof(discard);
            if (recv_all(fd, discard, chunk) != 0)
                return -1;
            remaining -= chunk;
        }
    }
    return 0;
}

/**
 * Send a response: status/size header (network byte order) then the payload.
 * @param fd (int)
 * @param status (uint32_t)
 * @param payload (const void*)
 * @param payload_size (uint32_t)
 * @return (int)
 */
static int send_resp(int fd, uint32_t status, const void* payload, uint32_t payload_size) {
    RespHeader rhdr = {.status = htonl(status), .payload_size = htonl(payload_size)};
    if (send_all(fd, &rhdr, sizeof(rhdr)) != 0)
        return -1;
    if (payload_size > 0 && payload) {
        if (send_all(fd, payload, payload_size) != 0)
            return -1;
    }
    return 0;
}

/**
 * Connect to a remote device server, handshake with a PING, and return the
 * session, or NULL on any resolution/connection/handshake failure.
 * @param host (const char*)
 * @param port (int)
 * @return (CMLRemoteDevice*)
 */
CMLRemoteDevice* cml_remote_connect(const char* host, int port) {
    if (!host || port <= 0)
        return NULL;

    CMLRemoteDevice* dev = (CMLRemoteDevice*)cml_calloc(1, sizeof(CMLRemoteDevice));
    if (!dev)
        return NULL;

    strncpy(dev->host, host, sizeof(dev->host) - 1);
    dev->port = port;

    struct addrinfo hints = {0}, *res = NULL;
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;

    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%d", port);

    if (getaddrinfo(host, port_str, &hints, &res) != 0 || !res) {
        LOG_ERROR("remote_connect: cannot resolve %s:%d", host, port);
        cml_free(dev);
        return NULL;
    }

    dev->sock_fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (dev->sock_fd < 0) {
        LOG_ERROR("remote_connect: socket() failed: %s", strerror(errno));
        freeaddrinfo(res);
        cml_free(dev);
        return NULL;
    }

    int flag = 1;
    setsockopt(dev->sock_fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));

    if (connect(dev->sock_fd, res->ai_addr, res->ai_addrlen) != 0) {
        LOG_ERROR("remote_connect: connect to %s:%d failed: %s", host, port, strerror(errno));
        close(dev->sock_fd);
        freeaddrinfo(res);
        cml_free(dev);
        return NULL;
    }
    freeaddrinfo(res);

    if (send_msg(dev->sock_fd, CML_REMOTE_OP_PING, NULL, 0) != 0) {
        LOG_ERROR("remote_connect: ping send failed");
        close(dev->sock_fd);
        cml_free(dev);
        return NULL;
    }

    uint32_t status;
    uint64_t sid   = 0;
    uint32_t psize = 0;
    if (recv_resp(dev->sock_fd, &status, &sid, sizeof(sid), &psize) != 0 ||
        status != CML_REMOTE_STATUS_OK) {
        LOG_ERROR("remote_connect: ping response failed");
        close(dev->sock_fd);
        cml_free(dev);
        return NULL;
    }

    dev->session_id = sid;
    dev->connected  = true;
    LOG_INFO("Connected to remote device %s:%d (session 0x%llx)", host, port,
             (unsigned long long)dev->session_id);
    return dev;
}

/**
 * Close the connection socket and free the remote device.
 * @param dev (CMLRemoteDevice*)
 * @return (void)
 */
void cml_remote_disconnect(CMLRemoteDevice* dev) {
    if (!dev)
        return;
    if (dev->sock_fd >= 0) {
        close(dev->sock_fd);
        dev->sock_fd = -1;
    }
    dev->connected = false;
    cml_free(dev);
}

/**
 * True if the device has a live, connected socket.
 * @param dev (CMLRemoteDevice*)
 * @return (bool)
 */
bool cml_remote_is_connected(CMLRemoteDevice* dev) {
    return dev && dev->connected && dev->sock_fd >= 0;
}

/**
 * Request a remote allocation and return its handle, or 0 on failure.
 * @param dev (CMLRemoteDevice*)
 * @param size (size_t)
 * @return (uint64_t)
 */
uint64_t cml_remote_alloc(CMLRemoteDevice* dev, size_t size) {
    if (!cml_remote_is_connected(dev))
        return 0;

    uint64_t net_size = (uint64_t)size;
    if (send_msg(dev->sock_fd, CML_REMOTE_OP_ALLOC, &net_size, sizeof(net_size)) != 0)
        return 0;

    uint32_t status;
    uint64_t handle = 0;
    uint32_t psize  = 0;
    if (recv_resp(dev->sock_fd, &status, &handle, sizeof(handle), &psize) != 0)
        return 0;

    if (status != CML_REMOTE_STATUS_OK)
        return 0;
    return handle;
}

/**
 * Free a remote allocation identified by handle.
 * @param dev (CMLRemoteDevice*)
 * @param handle (uint64_t)
 * @return (void)
 */
void cml_remote_free(CMLRemoteDevice* dev, uint64_t handle) {
    if (!cml_remote_is_connected(dev))
        return;

    if (send_msg(dev->sock_fd, CML_REMOTE_OP_FREE, &handle, sizeof(handle)) != 0)
        return;

    uint32_t status, psize = 0;
    recv_resp(dev->sock_fd, &status, NULL, 0, &psize);
}

/**
 * Upload n bytes into a remote allocation (handle + length + data payload).
 * @param dev (CMLRemoteDevice*)
 * @param handle (uint64_t)
 * @param data (const void*)
 * @param n (size_t)
 * @return (int)
 */
int cml_remote_upload(CMLRemoteDevice* dev, uint64_t handle, const void* data, size_t n) {
    if (!cml_remote_is_connected(dev) || !data)
        return -1;

    size_t hdr_size = sizeof(handle) + sizeof(uint64_t);
    if (n > UINT32_MAX - hdr_size)
        return -1;
    size_t total     = hdr_size + n;
    uint8_t* payload = (uint8_t*)cml_malloc(total);
    if (!payload)
        return -1;

    memcpy(payload, &handle, sizeof(handle));
    uint64_t data_len = (uint64_t)n;
    memcpy(payload + sizeof(handle), &data_len, sizeof(data_len));
    memcpy(payload + hdr_size, data, n);

    int ret = send_msg(dev->sock_fd, CML_REMOTE_OP_UPLOAD, payload, (uint32_t)total);
    cml_free(payload);
    if (ret != 0)
        return -1;

    uint32_t status, psize = 0;
    if (recv_resp(dev->sock_fd, &status, NULL, 0, &psize) != 0)
        return -1;
    return (status == CML_REMOTE_STATUS_OK) ? 0 : -1;
}

/**
 * Download up to n bytes from a remote allocation, discarding any excess.
 * @param dev (CMLRemoteDevice*)
 * @param handle (uint64_t)
 * @param data (void*)
 * @param n (size_t)
 * @return (int)
 */
int cml_remote_download(CMLRemoteDevice* dev, uint64_t handle, void* data, size_t n) {
    if (!cml_remote_is_connected(dev) || !data)
        return -1;

    uint8_t payload[16];
    memcpy(payload, &handle, sizeof(handle));
    uint64_t data_len = (uint64_t)n;
    memcpy(payload + sizeof(handle), &data_len, sizeof(data_len));

    if (send_msg(dev->sock_fd, CML_REMOTE_OP_DOWNLOAD, payload, sizeof(payload)) != 0)
        return -1;

    uint32_t status;
    RespHeader rhdr;
    if (recv_all(dev->sock_fd, &rhdr, sizeof(rhdr)) != 0)
        return -1;
    status             = ntohl(rhdr.status);
    uint32_t resp_size = ntohl(rhdr.payload_size);

    if (status != CML_REMOTE_STATUS_OK)
        return -1;

    size_t to_read = (resp_size < n) ? resp_size : n;
    if (recv_all(dev->sock_fd, data, to_read) != 0)
        return -1;
    int short_read = to_read < n;

    if (resp_size > to_read) {
        uint8_t discard[4096];
        size_t remaining = resp_size - to_read;
        while (remaining > 0) {
            size_t chunk = remaining < sizeof(discard) ? remaining : sizeof(discard);
            if (recv_all(dev->sock_fd, discard, chunk) != 0)
                return -1;
            remaining -= chunk;
        }
    }

    return short_read ? -1 : 0;
}

/**
 * Send a kernel source plus buffer handles and launch dims to the server for
 * remote compilation and execution.
 * @param dev (CMLRemoteDevice*)
 * @param kernel_source (const char*)
 * @param buffer_handles (uint64_t*)
 * @param num_buffers (int)
 * @param grid (uint32_t[3])
 * @param block (uint32_t[3])
 * @return (int)
 */
int cml_remote_execute(CMLRemoteDevice* dev, const char* kernel_source, uint64_t* buffer_handles,
                       int num_buffers, uint32_t grid[3], uint32_t block[3]) {
    if (!cml_remote_is_connected(dev) || !kernel_source || num_buffers < 0 ||
        (num_buffers > 0 && !buffer_handles) || !grid || !block)
        return -1;

    size_t src_bytes = strlen(kernel_source) + 1;
    if (src_bytes > UINT32_MAX / 2 || (size_t)num_buffers > (UINT32_MAX / 2) / sizeof(uint64_t))
        return -1;
    uint32_t src_len    = (uint32_t)src_bytes;
    uint32_t num_buf    = (uint32_t)num_buffers;
    size_t handles_size = (size_t)num_buffers * sizeof(uint64_t);

    size_t total     = sizeof(uint32_t) + src_len + sizeof(uint32_t) + handles_size + 24;
    uint8_t* payload = (uint8_t*)cml_malloc(total);
    if (!payload)
        return -1;

    size_t off = 0;
    memcpy(payload + off, &src_len, 4);
    off += 4;
    memcpy(payload + off, kernel_source, src_len);
    off += src_len;
    memcpy(payload + off, &num_buf, 4);
    off += 4;
    if (num_buffers > 0 && buffer_handles)
        memcpy(payload + off, buffer_handles, handles_size);
    off += handles_size;
    memcpy(payload + off, grid, 12);
    off += 12;
    memcpy(payload + off, block, 12);

    int ret = send_msg(dev->sock_fd, CML_REMOTE_OP_EXECUTE, payload, (uint32_t)total);
    cml_free(payload);
    if (ret != 0)
        return -1;

    uint32_t status, psize = 0;
    if (recv_resp(dev->sock_fd, &status, NULL, 0, &psize) != 0)
        return -1;
    return (status == CML_REMOTE_STATUS_OK) ? 0 : -1;
}

#define MAX_ALLOCS 4096

typedef struct {
    uint64_t handle;
    void* ptr;
    size_t size;
} AllocEntry;

static AllocEntry g_allocs[MAX_ALLOCS];
static int g_num_allocs       = 0;
static uint64_t g_next_handle = 1;

/**
 * Allocate on the best available device (host fallback) and register a handle.
 * @param size (size_t)
 * @return (uint64_t)
 */
static uint64_t server_alloc(size_t size) {
    if (g_num_allocs >= MAX_ALLOCS)
        return 0;

    void* ptr = cml_calloc(1, size ? size : 1);
    if (!ptr)
        return 0;

    uint64_t h                    = g_next_handle++;
    g_allocs[g_num_allocs].handle = h;
    g_allocs[g_num_allocs].ptr    = ptr;
    g_allocs[g_num_allocs].size   = size;
    g_num_allocs++;
    return h;
}

/**
 * Look up a server allocation entry by handle, or NULL if absent.
 * @param handle (uint64_t)
 * @return (AllocEntry*)
 */
static AllocEntry* server_find(uint64_t handle) {
    for (int i = 0; i < g_num_allocs; i++) {
        if (g_allocs[i].handle == handle)
            return &g_allocs[i];
    }
    return NULL;
}

/**
 * Free the allocation for a handle and compact the table (swap with last).
 * @param handle (uint64_t)
 * @return (void)
 */
static void server_free_handle(uint64_t handle) {
    for (int i = 0; i < g_num_allocs; i++) {
        if (g_allocs[i].handle == handle) {
            cml_free(g_allocs[i].ptr);
            g_allocs[i] = g_allocs[g_num_allocs - 1];
            g_num_allocs--;
            return;
        }
    }
}

/**
 * Free every server allocation and clear the table.
 * @return (void)
 */
static void server_free_all(void) {
    for (int i = 0; i < g_num_allocs; i++) {
        cml_free(g_allocs[i].ptr);
    }
    g_num_allocs = 0;
}

/**
 * Serve one client connection: read requests and dispatch ping/alloc/free/
 * upload/download/execute until the client disconnects.
 * @param client_fd (int)
 * @return (void)
 */
static void handle_client(int client_fd) {
    while (1) {
        MsgHeader hdr;
        if (recv_all(client_fd, &hdr, sizeof(hdr)) != 0)
            break;

        uint32_t opcode = ntohl(hdr.opcode);
        uint32_t psize  = ntohl(hdr.payload_size);

        uint8_t* payload = NULL;
        if (psize > 0) {
            payload = (uint8_t*)cml_malloc(psize);
            if (!payload)
                break;
            if (recv_all(client_fd, payload, psize) != 0) {
                cml_free(payload);
                break;
            }
        }

        switch (opcode) {
        case CML_REMOTE_OP_PING: {
            uint64_t sid = (uint64_t)time(NULL) ^ (uint64_t)client_fd;
            send_resp(client_fd, CML_REMOTE_STATUS_OK, &sid, sizeof(sid));
            break;
        }
        case CML_REMOTE_OP_ALLOC: {
            uint64_t req_size = 0;
            if (psize >= sizeof(uint64_t))
                memcpy(&req_size, payload, sizeof(uint64_t));
            uint64_t h  = server_alloc((size_t)req_size);
            uint32_t st = (h != 0) ? CML_REMOTE_STATUS_OK : CML_REMOTE_STATUS_ERROR;
            send_resp(client_fd, st, &h, sizeof(h));
            break;
        }
        case CML_REMOTE_OP_FREE: {
            uint64_t h = 0;
            if (psize >= sizeof(uint64_t))
                memcpy(&h, payload, sizeof(uint64_t));
            server_free_handle(h);
            send_resp(client_fd, CML_REMOTE_STATUS_OK, NULL, 0);
            break;
        }
        case CML_REMOTE_OP_UPLOAD: {
            if (psize < 16) {
                send_resp(client_fd, CML_REMOTE_STATUS_ERROR, NULL, 0);
                break;
            }
            uint64_t h, data_len;
            memcpy(&h, payload, sizeof(h));
            memcpy(&data_len, payload + sizeof(h), sizeof(data_len));
            AllocEntry* entry = server_find(h);
            if (!entry || data_len > entry->size || data_len > (uint64_t)(psize - 16)) {
                send_resp(client_fd, CML_REMOTE_STATUS_ERROR, NULL, 0);
                break;
            }
            size_t copy_len = (data_len < entry->size) ? (size_t)data_len : entry->size;
            memcpy(entry->ptr, payload + 16, copy_len);
            send_resp(client_fd, CML_REMOTE_STATUS_OK, NULL, 0);
            break;
        }
        case CML_REMOTE_OP_DOWNLOAD: {
            if (psize < 16) {
                send_resp(client_fd, CML_REMOTE_STATUS_ERROR, NULL, 0);
                break;
            }
            uint64_t h, data_len;
            memcpy(&h, payload, sizeof(h));
            memcpy(&data_len, payload + sizeof(h), sizeof(data_len));
            AllocEntry* entry = server_find(h);
            if (!entry) {
                send_resp(client_fd, CML_REMOTE_STATUS_ERROR, NULL, 0);
                break;
            }
            size_t send_len = (data_len < entry->size) ? (size_t)data_len : entry->size;
            send_resp(client_fd, CML_REMOTE_STATUS_OK, entry->ptr, (uint32_t)send_len);
            break;
        }
        case CML_REMOTE_OP_EXECUTE: {
#ifdef CML_HAS_DLFCN
            if (psize < 8) {
                LOG_ERROR("remote_server: execute payload too small (%u bytes)", psize);
                send_resp(client_fd, CML_REMOTE_STATUS_ERROR, NULL, 0);
                break;
            }
            size_t off2       = 0;
            uint32_t src_len2 = 0;
            memcpy(&src_len2, payload + off2, 4);
            off2 += 4;
            if (src_len2 == 0 || off2 + src_len2 > psize) {
                LOG_ERROR("remote_server: execute bad src_len %u", src_len2);
                send_resp(client_fd, CML_REMOTE_STATUS_ERROR, NULL, 0);
                break;
            }
            char* kernel_src = (char*)(payload + off2);
            off2 += src_len2;
            kernel_src[src_len2 - 1] = '\0';

            if (off2 + 4 > psize) {
                LOG_ERROR("remote_server: execute payload truncated at num_buf");
                send_resp(client_fd, CML_REMOTE_STATUS_ERROR, NULL, 0);
                break;
            }
            uint32_t num_buf2 = 0;
            memcpy(&num_buf2, payload + off2, 4);
            off2 += 4;

            size_t handles_bytes = (size_t)num_buf2 * sizeof(uint64_t);
            if (off2 + handles_bytes + 24 > psize) {
                LOG_ERROR("remote_server: execute payload truncated at handles/grid/block");
                send_resp(client_fd, CML_REMOTE_STATUS_ERROR, NULL, 0);
                break;
            }
            const uint8_t* handles2 = payload + off2;
            off2 += handles_bytes;
            uint32_t grid2[3], block2[3];
            memcpy(grid2, payload + off2, 12);
            off2 += 12;
            memcpy(block2, payload + off2, 12);

            float** bufs = NULL;
            if (num_buf2 > 0) {
                bufs = (float**)cml_malloc((size_t)num_buf2 * sizeof(float*));
                if (!bufs) {
                    LOG_ERROR("remote_server: OOM resolving buffer handles");
                    send_resp(client_fd, CML_REMOTE_STATUS_ERROR, NULL, 0);
                    break;
                }
                int lookup_ok = 1;
                for (uint32_t bi = 0; bi < num_buf2; bi++) {
                    uint64_t hb;
                    memcpy(&hb, handles2 + (size_t)bi * sizeof(uint64_t), sizeof(hb));
                    AllocEntry* ae = server_find(hb);
                    if (!ae) {
                        LOG_ERROR("remote_server: unknown handle 0x%llx", (unsigned long long)hb);
                        lookup_ok = 0;
                        break;
                    }
                    bufs[bi] = (float*)ae->ptr;
                }
                if (!lookup_ok) {
                    cml_free(bufs);
                    send_resp(client_fd, CML_REMOTE_STATUS_ERROR, NULL, 0);
                    break;
                }
            }

            char work_dir[512], src_path[576], so_path2[576];
            snprintf(work_dir, sizeof(work_dir), "%s/cml_kernel_XXXXXX", cml_temp_dir());
            if (strchr(work_dir, '\'') || !mkdtemp(work_dir)) {
                LOG_ERROR("remote_server: cannot create temp dir under %s", cml_temp_dir());
                cml_free(bufs);
                send_resp(client_fd, CML_REMOTE_STATUS_ERROR, NULL, 0);
                break;
            }
            snprintf(src_path, sizeof(src_path), "%s/k.c", work_dir);
            snprintf(so_path2, sizeof(so_path2), "%s/k.so", work_dir);

            int src_fd2        = open(src_path, O_WRONLY | O_CREAT | O_EXCL, 0600);
            int src_ok         = src_fd2 >= 0;
            size_t src_written = 0;
            size_t src_total   = (size_t)(src_len2 - 1);
            while (src_ok && src_written < src_total) {
                ssize_t nw = write(src_fd2, kernel_src + src_written, src_total - src_written);
                if (nw <= 0)
                    src_ok = 0;
                else
                    src_written += (size_t)nw;
            }
            if (src_fd2 >= 0 && close(src_fd2) != 0)
                src_ok = 0;
            int src_errno = errno;

            int compile_ret = -1;
            if (src_ok) {
                char compile_cmd[2560];
                snprintf(compile_cmd, sizeof(compile_cmd),
                         "gcc -O2 -shared -fPIC -o '%s' '%s' 2>/dev/null || "
                         "cc  -O2 -shared -fPIC -o '%s' '%s' 2>/dev/null",
                         so_path2, src_path, so_path2, src_path);
                compile_ret = system(compile_cmd);
            }
            void* dl           = compile_ret == 0 ? dlopen(so_path2, RTLD_NOW | RTLD_LOCAL) : NULL;
            const char* dl_err = compile_ret == 0 && !dl ? dlerror() : NULL;
            unlink(src_path);
            unlink(so_path2);
            rmdir(work_dir);

            if (!src_ok) {
                LOG_ERROR("remote_server: failed to write kernel source: %s", strerror(src_errno));
                cml_free(bufs);
                send_resp(client_fd, CML_REMOTE_STATUS_ERROR, NULL, 0);
                break;
            }
            if (compile_ret != 0) {
                LOG_ERROR("remote_server: kernel compilation failed (exit %d)", compile_ret);
                cml_free(bufs);
                send_resp(client_fd, CML_REMOTE_STATUS_ERROR, NULL, 0);
                break;
            }
            if (!dl) {
                LOG_ERROR("remote_server: dlopen failed: %s", dl_err ? dl_err : "unknown");
                cml_free(bufs);
                send_resp(client_fd, CML_REMOTE_STATUS_ERROR, NULL, 0);
                break;
            }

            typedef void (*kernel_fn_t)(float** bufs, int num_bufs, uint32_t* grid,
                                        uint32_t* block);
            kernel_fn_t kfn = (kernel_fn_t)dlsym(dl, "cml_kernel");
            if (!kfn) {
                LOG_ERROR("remote_server: dlsym(cml_kernel) failed: %s", dlerror());
                dlclose(dl);
                cml_free(bufs);
                send_resp(client_fd, CML_REMOTE_STATUS_ERROR, NULL, 0);
                break;
            }

            kfn(bufs, (int)num_buf2, grid2, block2);

            dlclose(dl);
            cml_free(bufs);

            LOG_INFO("remote_server: kernel executed successfully (%u bufs)", num_buf2);
            send_resp(client_fd, CML_REMOTE_STATUS_OK, NULL, 0);
#else
            LOG_INFO("remote_server: execute request (no-op: dlfcn unavailable)");
            send_resp(client_fd, CML_REMOTE_STATUS_OK, NULL, 0);
#endif
            break;
        }
        default:
            send_resp(client_fd, CML_REMOTE_STATUS_ERROR, NULL, 0);
            break;
        }

        cml_free(payload);
    }
}

/**
 * Create a listening server socket bound to the given port.
 * @param port (int)
 * @return (CMLRemoteServer*)
 */
CMLRemoteServer* cml_remote_server_create(int port) {
    if (port <= 0)
        return NULL;

    CMLRemoteServer* srv = (CMLRemoteServer*)cml_calloc(1, sizeof(CMLRemoteServer));
    if (!srv)
        return NULL;

    srv->port      = port;
    srv->listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (srv->listen_fd < 0) {
        LOG_ERROR("remote_server: socket() failed: %s", strerror(errno));
        cml_free(srv);
        return NULL;
    }

    int opt = 1;
    setsockopt(srv->listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr = {0};
    addr.sin_family         = AF_INET;
    addr.sin_addr.s_addr    = htonl(INADDR_LOOPBACK);
    addr.sin_port           = htons((uint16_t)port);
    const char* bind_addr   = getenv("CML_REMOTE_BIND");
    if (bind_addr && *bind_addr && inet_pton(AF_INET, bind_addr, &addr.sin_addr) != 1) {
        LOG_ERROR("remote_server: invalid CML_REMOTE_BIND address '%s'", bind_addr);
        close(srv->listen_fd);
        cml_free(srv);
        return NULL;
    }
    if (addr.sin_addr.s_addr != htonl(INADDR_LOOPBACK))
        LOG_WARNING("remote_server: listening on %s; clients can run code on this host", bind_addr);

    if (bind(srv->listen_fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        LOG_ERROR("remote_server: bind() port %d failed: %s", port, strerror(errno));
        close(srv->listen_fd);
        cml_free(srv);
        return NULL;
    }

    if (listen(srv->listen_fd, 8) != 0) {
        LOG_ERROR("remote_server: listen() failed: %s", strerror(errno));
        close(srv->listen_fd);
        cml_free(srv);
        return NULL;
    }

    LOG_INFO("Remote server created on port %d", port);
    return srv;
}

/**
 * Accept loop: serve each incoming client in turn until the server is stopped.
 * @param srv (CMLRemoteServer*)
 * @return (int)
 */
int cml_remote_server_run(CMLRemoteServer* srv) {
    if (!srv)
        return -1;
    srv->running = true;

    LOG_INFO("Remote server listening on port %d", srv->port);

    while (srv->running) {
        struct sockaddr_in client_addr;
        socklen_t addr_len = sizeof(client_addr);
        int client_fd      = accept(srv->listen_fd, (struct sockaddr*)&client_addr, &addr_len);
        if (client_fd < 0) {
            if (!srv->running)
                break;
            if (errno == EINTR)
                continue;
            LOG_ERROR("remote_server: accept() failed: %s", strerror(errno));
            continue;
        }

        int flag = 1;
        setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));

        char addr_str[INET_ADDRSTRLEN];
        inet_ntop(AF_INET, &client_addr.sin_addr, addr_str, sizeof(addr_str));
        LOG_INFO("Remote server: client connected from %s:%d", addr_str,
                 ntohs(client_addr.sin_port));

        handle_client(client_fd);

        close(client_fd);
        LOG_INFO("Remote server: client disconnected");
    }

    return 0;
}

/**
 * Stop the accept loop and shut down the listening socket.
 * @param srv (CMLRemoteServer*)
 * @return (void)
 */
void cml_remote_server_stop(CMLRemoteServer* srv) {
    if (!srv)
        return;
    srv->running = false;
    if (srv->listen_fd >= 0) {
        shutdown(srv->listen_fd, SHUT_RDWR);
    }
}

/**
 * Stop the server, close its socket, free all allocations, and free the server.
 * @param srv (CMLRemoteServer*)
 * @return (void)
 */
void cml_remote_server_free(CMLRemoteServer* srv) {
    if (!srv)
        return;
    cml_remote_server_stop(srv);
    if (srv->listen_fd >= 0) {
        close(srv->listen_fd);
    }
    server_free_all();
    cml_free(srv);
}
