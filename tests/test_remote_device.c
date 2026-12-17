#include "backend/remote_device.h"
#include "backend/device.h"
#include "test_require.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "alloc/cml_allocator.h"
#include "core/config.h"
#include <dirent.h>

#define TEST_PORT 19876

static void* server_thread(void* arg) {
    CMLRemoteServer* srv = (CMLRemoteServer*)arg;
    cml_remote_server_run(srv);
    return NULL;
}

static void test_connect_disconnect(void) {
    printf("  test_connect_disconnect...");

    CMLRemoteServer* srv = cml_remote_server_create(TEST_PORT);
    REQUIRE(srv != NULL);

    pthread_t tid;
    pthread_create(&tid, NULL, server_thread, srv);
    usleep(100000);

    CMLRemoteDevice* dev = cml_remote_connect("127.0.0.1", TEST_PORT);
    REQUIRE(dev != NULL);
    REQUIRE(cml_remote_is_connected(dev));
    REQUIRE(dev->session_id != 0);

    cml_remote_disconnect(dev);

    cml_remote_server_stop(srv);
    pthread_join(tid, NULL);
    cml_remote_server_free(srv);

    printf(" PASSED\n");
}

static void test_alloc_free(void) {
    printf("  test_alloc_free...");

    CMLRemoteServer* srv = cml_remote_server_create(TEST_PORT + 1);
    REQUIRE(srv != NULL);

    pthread_t tid;
    pthread_create(&tid, NULL, server_thread, srv);
    usleep(100000);

    CMLRemoteDevice* dev = cml_remote_connect("127.0.0.1", TEST_PORT + 1);
    REQUIRE(dev != NULL);

    uint64_t h = cml_remote_alloc(dev, 4096);
    REQUIRE(h != 0);

    cml_remote_free(dev, h);

    uint64_t handles[8];
    for (int i = 0; i < 8; i++) {
        handles[i] = cml_remote_alloc(dev, 1024);
        REQUIRE(handles[i] != 0);
    }
    for (int i = 0; i < 8; i++) {
        cml_remote_free(dev, handles[i]);
    }

    cml_remote_disconnect(dev);
    cml_remote_server_stop(srv);
    pthread_join(tid, NULL);
    cml_remote_server_free(srv);

    printf(" PASSED\n");
}

static void test_upload_download(void) {
    printf("  test_upload_download...");

    CMLRemoteServer* srv = cml_remote_server_create(TEST_PORT + 2);
    REQUIRE(srv != NULL);

    pthread_t tid;
    pthread_create(&tid, NULL, server_thread, srv);
    usleep(100000);

    CMLRemoteDevice* dev = cml_remote_connect("127.0.0.1", TEST_PORT + 2);
    REQUIRE(dev != NULL);

    size_t n   = 256 * sizeof(float);
    uint64_t h = cml_remote_alloc(dev, n);
    REQUIRE(h != 0);

    float* send_buf = (float*)cml_malloc(n);
    float* recv_buf = (float*)cml_malloc(n);
    for (int i = 0; i < 256; i++)
        send_buf[i] = (float)i * 1.5f;

    REQUIRE(cml_remote_upload(dev, h, send_buf, n) == 0);
    REQUIRE(cml_remote_download(dev, h, recv_buf, n) == 0);

    for (int i = 0; i < 256; i++) {
        REQUIRE(recv_buf[i] == send_buf[i]);
    }

    cml_free(send_buf);
    cml_free(recv_buf);
    cml_remote_free(dev, h);
    cml_remote_disconnect(dev);
    cml_remote_server_stop(srv);
    pthread_join(tid, NULL);
    cml_remote_server_free(srv);

    printf(" PASSED\n");
}

/** Count entries in cml_temp_dir() whose name starts with the remote server's kernel prefix. */
static int count_kernel_temp_dirs(void) {
    DIR* d = opendir(cml_temp_dir());
    REQUIRE(d != NULL);
    int n = 0;
    for (struct dirent* e; (e = readdir(d)) != NULL;)
        n += strncmp(e->d_name, "cml_kernel_", 11) == 0;
    closedir(d);
    return n;
}

/** The server compiles a kernel under cml_temp_dir(), runs it, and leaves no temp files behind. */
static void test_execute_kernel(void) {
    printf("  test_execute_kernel...");

    CMLRemoteServer* srv = cml_remote_server_create(TEST_PORT + 3);
    REQUIRE(srv != NULL);

    pthread_t tid;
    pthread_create(&tid, NULL, server_thread, srv);
    usleep(100000);

    CMLRemoteDevice* dev = cml_remote_connect("127.0.0.1", TEST_PORT + 3);
    REQUIRE(dev != NULL);

    float data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    uint64_t h    = cml_remote_alloc(dev, sizeof(data));
    REQUIRE(h != 0);
    REQUIRE(cml_remote_upload(dev, h, data, sizeof(data)) == 0);

    const char* src   = "#include <stdint.h>\n"
                        "void cml_kernel(float** b, int n, uint32_t* g, uint32_t* k) {\n"
                        "    (void)n; (void)g; (void)k;\n"
                        "    for (int i = 0; i < 4; i++) b[0][i] *= 2.0f;\n"
                        "}\n";
    uint32_t grid[3]  = {1, 1, 1};
    uint32_t block[3] = {1, 1, 1};
    int before        = count_kernel_temp_dirs();
    REQUIRE(cml_remote_execute(dev, src, &h, 1, grid, block) == 0);
    REQUIRE(count_kernel_temp_dirs() == before);

    float out[4] = {0};
    REQUIRE(cml_remote_download(dev, h, out, sizeof(out)) == 0);
    for (int i = 0; i < 4; i++)
        REQUIRE(out[i] == data[i] * 2.0f);

    cml_remote_free(dev, h);
    cml_remote_disconnect(dev);
    cml_remote_server_stop(srv);
    pthread_join(tid, NULL);
    cml_remote_server_free(srv);

    printf(" PASSED\n");
}

static void test_null_args(void) {
    printf("  test_null_args...");

    REQUIRE(cml_remote_connect(NULL, 1234) == NULL);
    REQUIRE(cml_remote_connect("localhost", 0) == NULL);
    REQUIRE(!cml_remote_is_connected(NULL));

    cml_remote_disconnect(NULL);
    REQUIRE(cml_remote_alloc(NULL, 100) == 0);
    REQUIRE(cml_remote_upload(NULL, 1, NULL, 0) == -1);
    REQUIRE(cml_remote_download(NULL, 1, NULL, 0) == -1);

    REQUIRE(cml_remote_server_create(0) == NULL);
    REQUIRE(cml_remote_server_run(NULL) == -1);

    printf(" PASSED\n");
}

int main(void) {
    device_init();
    printf("Running remote device tests:\n");

    test_null_args();
    test_connect_disconnect();
    test_alloc_free();
    test_upload_download();
    test_execute_kernel();

    printf("All remote device tests passed.\n");
    device_cleanup();
    return 0;
}
