#include "nn/openai_api.h"
#include "test_require.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>

#define TEST_PORT 19900

static void* server_thread(void* arg) {
    CMLOpenAIServer* srv = (CMLOpenAIServer*)arg;
    cml_openai_server_run(srv);
    return NULL;
}

static int http_get(int port, const char* path, char* resp_buf, size_t buf_size) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0)
        return -1;

    struct sockaddr_in addr = {0};
    addr.sin_family         = AF_INET;
    addr.sin_port           = htons((uint16_t)port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

    if (connect(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }

    char req[512];
    int req_len = snprintf(req, sizeof(req),
                           "GET %s HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", path);
    send(fd, req, (size_t)req_len, 0);

    size_t total = 0;
    while (total < buf_size - 1) {
        ssize_t n = recv(fd, resp_buf + total, buf_size - 1 - total, 0);
        if (n <= 0)
            break;
        total += (size_t)n;
    }
    resp_buf[total] = '\0';
    close(fd);
    return (int)total;
}

static void test_create_free(void) {
    printf("  test_create_free...");

    CMLOpenAIServer* srv = cml_openai_server_create(8080);
    REQUIRE(srv != NULL);
    REQUIRE(srv->port == 8080);
    REQUIRE(srv->max_tokens == 256);

    cml_openai_server_free(srv);

    REQUIRE(cml_openai_server_create(0) == NULL);

    printf(" PASSED\n");
}

static void test_health_endpoint(void) {
    printf("  test_health_endpoint...");

    CMLOpenAIServer* srv = cml_openai_server_create(TEST_PORT);
    REQUIRE(srv != NULL);

    pthread_t tid;
    pthread_create(&tid, NULL, server_thread, srv);
    usleep(100000);

    char resp[4096];
    int n = http_get(TEST_PORT, "/health", resp, sizeof(resp));
    REQUIRE(n > 0);
    REQUIRE(strstr(resp, "200 OK") != NULL);
    REQUIRE(strstr(resp, "\"status\":\"ok\"") != NULL);

    cml_openai_server_stop(srv);
    pthread_join(tid, NULL);
    cml_openai_server_free(srv);

    printf(" PASSED\n");
}

static void test_models_endpoint(void) {
    printf("  test_models_endpoint...");

    CMLOpenAIServer* srv = cml_openai_server_create(TEST_PORT + 1);
    REQUIRE(srv != NULL);

    pthread_t tid;
    pthread_create(&tid, NULL, server_thread, srv);
    usleep(100000);

    char resp[4096];
    int n = http_get(TEST_PORT + 1, "/v1/models", resp, sizeof(resp));
    REQUIRE(n > 0);
    REQUIRE(strstr(resp, "200 OK") != NULL);
    REQUIRE(strstr(resp, "\"object\":\"list\"") != NULL);
    REQUIRE(strstr(resp, "\"object\":\"model\"") != NULL);

    cml_openai_server_stop(srv);
    pthread_join(tid, NULL);
    cml_openai_server_free(srv);

    printf(" PASSED\n");
}

static void test_404(void) {
    printf("  test_404...");

    CMLOpenAIServer* srv = cml_openai_server_create(TEST_PORT + 2);
    REQUIRE(srv != NULL);

    pthread_t tid;
    pthread_create(&tid, NULL, server_thread, srv);
    usleep(100000);

    char resp[4096];
    int n = http_get(TEST_PORT + 2, "/nonexistent", resp, sizeof(resp));
    REQUIRE(n > 0);
    REQUIRE(strstr(resp, "404") != NULL);

    cml_openai_server_stop(srv);
    pthread_join(tid, NULL);
    cml_openai_server_free(srv);

    printf(" PASSED\n");
}

static void test_idle_client_does_not_block(void) {
    printf("  test_idle_client_does_not_block...");

    CMLOpenAIServer* srv = cml_openai_server_create(TEST_PORT + 3);
    REQUIRE(srv != NULL);
    srv->client_timeout_s = 1;

    pthread_t tid;
    pthread_create(&tid, NULL, server_thread, srv);
    usleep(100000);

    int idle                = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr = {0};
    addr.sin_family         = AF_INET;
    addr.sin_port           = htons((uint16_t)(TEST_PORT + 3));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    REQUIRE(connect(idle, (struct sockaddr*)&addr, sizeof(addr)) == 0);

    char resp[4096];
    int n = http_get(TEST_PORT + 3, "/health", resp, sizeof(resp));
    REQUIRE(n > 0);
    REQUIRE(strstr(resp, "200 OK") != NULL);

    close(idle);
    cml_openai_server_stop(srv);
    pthread_join(tid, NULL);
    cml_openai_server_free(srv);

    printf(" PASSED\n");
}

int main(void) {
    printf("Running OpenAI API tests:\n");

    test_create_free();
    test_health_endpoint();
    test_idle_client_does_not_block();
    test_models_endpoint();
    test_404();

    printf("All OpenAI API tests passed.\n");
    return 0;
}
