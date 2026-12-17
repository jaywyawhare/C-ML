#include "nn/openai_api.h"
#include "nn/serving.h"
#include "nn/paged_attention.h"
#include "nn/llama.h"
#include "nn/llm_ops.h"
#include "core/logging.h"
#include "core/json.h"
#include "core/threefry.h"

#include <arpa/inet.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#include "alloc/cml_allocator.h"

#define HTTP_BUF_SIZE (256 * 1024)
#define MAX_MESSAGES 64

/**
 * JSON-escape `s` into a new cml_malloc'd string (quotes, backslashes, all control bytes).
 * @param s (const char*)
 * @return (char*)
 */
static char* json_escape(const char* s) {
    size_t n  = strlen(s);
    char* out = (char*)cml_malloc(n * 6 + 1);
    if (!out)
        return NULL;
    size_t o = 0;
    for (const unsigned char* c = (const unsigned char*)s; *c; c++) {
        switch (*c) {
        case '"':
            out[o++] = '\\';
            out[o++] = '"';
            break;
        case '\\':
            out[o++] = '\\';
            out[o++] = '\\';
            break;
        case '\n':
            out[o++] = '\\';
            out[o++] = 'n';
            break;
        case '\r':
            out[o++] = '\\';
            out[o++] = 'r';
            break;
        case '\t':
            out[o++] = '\\';
            out[o++] = 't';
            break;
        default:
            if (*c < 0x20 || *c == 0x7F)
                o += (size_t)snprintf(out + o, 7, "\\u%04x", *c);
            else
                out[o++] = (char)*c;
        }
    }
    out[o] = '\0';
    return out;
}

/**
 * Format into a new cml_malloc'd string sized to fit; NULL on failure.
 * @param fmt (const char*)
 * @param ... (variadic)
 * @return (char*)
 */
static char* json_format(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static char* json_format(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0)
        return NULL;
    char* out = (char*)cml_malloc((size_t)n + 1);
    if (!out)
        return NULL;
    va_start(ap, fmt);
    vsnprintf(out, (size_t)n + 1, fmt, ap);
    va_end(ap);
    return out;
}

/**
 * Integer field `key` of `body`, saturated to int range; `def` if absent or not a number.
 * @param body (const CMLJsonValue*)
 * @param key (const char*)
 * @param def (int)
 * @return (int)
 */
static int req_int(const CMLJsonValue* body, const char* key, int def) {
    double d;
    if (!cml_json_number(cml_json_get(body, key), &d))
        return def;
    if (d >= (double)INT_MAX)
        return INT_MAX;
    if (d <= (double)INT_MIN)
        return INT_MIN;
    return (int)d;
}

/**
 * Float field `key` of `body`; `def` if absent, not a number, or not finite as a float.
 * @param body (const CMLJsonValue*)
 * @param key (const char*)
 * @param def (float)
 * @return (float)
 */
static float req_float(const CMLJsonValue* body, const char* key, float def) {
    double d;
    if (!cml_json_number(cml_json_get(body, key), &d))
        return def;
    float f = (float)d;
    return isfinite(f) ? f : def;
}

/**
 * Boolean field `key` of `body`; `def` if absent or not a boolean.
 * @param body (const CMLJsonValue*)
 * @param key (const char*)
 * @param def (bool)
 * @return (bool)
 */
static bool req_bool(const CMLJsonValue* body, const char* key, bool def) {
    bool b;
    return cml_json_bool(cml_json_get(body, key), &b) ? b : def;
}

/**
 * Number of entries of the "messages" array, or -1 unless it holds 1..MAX_MESSAGES objects
 * with string "role" and "content".
 * @param messages (const CMLJsonValue*)
 * @return (int)
 */
static int count_messages(const CMLJsonValue* messages) {
    if (!messages || messages->type != CML_JSON_ARRAY || messages->count > MAX_MESSAGES)
        return -1;
    for (size_t i = 0; i < messages->count; i++) {
        const CMLJsonValue* m = cml_json_at(messages, i);
        if (!cml_json_string(cml_json_get(m, "role")) ||
            !cml_json_string(cml_json_get(m, "content")))
            return -1;
    }
    return (int)messages->count;
}

/**
 * Read an HTTP request into `buf`, continuing until the body satisfies Content-Length.
 * @param fd (int)
 * @param buf (char*)
 * @param buf_size (size_t)
 * @return (int)
 */
static int recv_http_request(int fd, char* buf, size_t buf_size) {
    size_t total = 0;
    while (total < buf_size - 1) {
        ssize_t n = recv(fd, buf + total, buf_size - 1 - total, 0);
        if (n <= 0)
            return (total > 0) ? (int)total : -1;
        total += (size_t)n;
        buf[total] = '\0';
        if (strstr(buf, "\r\n\r\n")) {
            char* cl = strstr(buf, "Content-Length:");
            if (!cl)
                cl = strstr(buf, "content-length:");
            if (cl) {
                int content_len      = atoi(cl + 15);
                char* body           = strstr(buf, "\r\n\r\n") + 4;
                size_t body_received = total - (size_t)(body - buf);
                while ((int)body_received < content_len && total < buf_size - 1) {
                    n = recv(fd, buf + total, buf_size - 1 - total, 0);
                    if (n <= 0)
                        break;
                    total += (size_t)n;
                    body_received += (size_t)n;
                }
                buf[total] = '\0';
            }
            return (int)total;
        }
    }
    return (int)total;
}

/**
 * Send a complete HTTP response (status line, CORS headers and body) on `fd`.
 * @param fd (int)
 * @param status_code (int)
 * @param status_text (const char*)
 * @param content_type (const char*)
 * @param body (const char*)
 * @return (void)
 */
static void send_http_response(int fd, int status_code, const char* status_text,
                               const char* content_type, const char* body) {
    char header[1024];
    size_t body_len = body ? strlen(body) : 0;
    int hdr_len     = snprintf(header, sizeof(header),
                               "HTTP/1.1 %d %s\r\n"
                                   "Content-Type: %s\r\n"
                                   "Content-Length: %zu\r\n"
                                   "Access-Control-Allow-Origin: *\r\n"
                                   "Connection: close\r\n"
                                   "\r\n",
                               status_code, status_text, content_type, body_len);
    send(fd, header, (size_t)hdr_len, MSG_NOSIGNAL);
    if (body && body_len > 0) {
        send(fd, body, body_len, MSG_NOSIGNAL);
    }
}

/**
 * Write one server-sent-events "data:" frame for streaming responses.
 * @param fd (int)
 * @param data (const char*)
 * @return (void)
 */
static void send_sse_chunk(int fd, const char* data) {
    send(fd, "data: ", 6, MSG_NOSIGNAL);
    send(fd, data, strlen(data), MSG_NOSIGNAL);
    send(fd, "\n\n", 2, MSG_NOSIGNAL);
}

/**
 * Send an OpenAI-style error object with the given HTTP status and a constant message.
 * @param fd (int)
 * @param status (int)
 * @param status_text (const char*)
 * @param message (const char*)
 * @param type (const char*)
 * @return (void)
 */
static void send_error(int fd, int status, const char* status_text, const char* message,
                       const char* type) {
    char body[512];
    snprintf(body, sizeof(body), "{\"error\":{\"message\":\"%s\",\"type\":\"%s\"}}", message, type);
    send_http_response(fd, status, status_text, "application/json", body);
}

/**
 * Format a unique "chatcmpl-<time>-<counter>" completion id into `buf`.
 * @param buf (char*)
 * @param size (size_t)
 * @return (void)
 */
static void generate_id(char* buf, size_t size) {
    static int counter = 0;
    snprintf(buf, size, "chatcmpl-%ld-%d", (long)time(NULL), counter++);
}

/**
 * GET /health: respond with a small JSON ok status.
 * @param fd (int)
 * @return (void)
 */
static void handle_health(int fd) {
    send_http_response(fd, 200, "OK", "application/json", "{\"status\":\"ok\"}");
}

/**
 * GET /v1/models: respond with the single loaded model in OpenAI list format.
 * @param fd (int)
 * @param srv (CMLOpenAIServer*)
 * @return (void)
 */
static void handle_models(int fd, CMLOpenAIServer* srv) {
    char* name = json_escape(srv->model_name[0] ? srv->model_name : "cml-default");
    char* body = name ? json_format("{\"object\":\"list\",\"data\":[{\"id\":\"%s\","
                                    "\"object\":\"model\",\"owned_by\":\"cml\"}]}",
                                    name)
                      : NULL;
    if (body)
        send_http_response(fd, 200, "OK", "application/json", body);
    else
        send_http_response(fd, 500, "Internal Server Error", "application/json",
                           "{\"error\":{\"message\":\"out of memory\"}}");
    cml_free(body);
    cml_free(name);
}

/**
 * Stream up to `max_new` tokens for `prompt` as SSE chunks.
 * @param fd (int)
 * @param model (CMLLLaMAModel*)
 * @param tokenizer (CMLTokenizer*)
 * @param prompt (const char*)
 * @param gen_config (const CMLGenerationConfig*)
 * @param max_new (int)
 * @param comp_id (const char*)
 * @param created (long)
 * @param model_name (const char*)
 * @return (void)
 */
static void stream_completion(int fd, CMLLLaMAModel* model, CMLTokenizer* tokenizer,
                              const char* prompt, const CMLGenerationConfig* gen_config,
                              int max_new, const char* comp_id, long created,
                              const char* model_name) {
    static const char hdr[] = "HTTP/1.1 200 OK\r\n"
                              "Content-Type: text/event-stream\r\n"
                              "Cache-Control: no-cache\r\n"
                              "Access-Control-Allow-Origin: *\r\n"
                              "Connection: close\r\n"
                              "\r\n";
    send(fd, hdr, sizeof(hdr) - 1, MSG_NOSIGNAL);

    int num_prompt_tokens = 0;
    int* prompt_tokens    = cml_tokenizer_encode(tokenizer, prompt, &num_prompt_tokens);
    int room              = model->config.max_seq_len - num_prompt_tokens + 1;
    if (max_new > room)
        max_new = room;
    int* history =
        prompt_tokens && num_prompt_tokens > 0 && max_new > 0
            ? (int*)cml_malloc(((size_t)num_prompt_tokens + (size_t)max_new) * sizeof(int))
            : NULL;
    if (!history) {
        send_sse_chunk(fd, "[DONE]");
        cml_free(prompt_tokens);
        return;
    }
    memcpy(history, prompt_tokens, (size_t)num_prompt_tokens * sizeof(int));
    int hist_len = num_prompt_tokens;

    if (gen_config->seed != 0)
        cml_rng_set_global_seed(gen_config->seed);
    cml_llama_reset(model);

    for (int i = 0; i < max_new; i++) {
        int seq_len             = (i == 0) ? num_prompt_tokens : 1;
        const int* input_tokens = (i == 0) ? history : &history[hist_len - 1];

        Tensor* logits = cml_llama_forward_last(model, input_tokens, seq_len);
        if (!logits)
            break;
        int token_id = cml_llama_sample_token(logits, gen_config, history, hist_len, NULL);
        tensor_free(logits);
        if (token_id < 0 || token_id == gen_config->eos_token_id)
            break;
        history[hist_len++] = token_id;

        char* token_text = cml_tokenizer_decode(tokenizer, &token_id, 1);
        char* escaped    = token_text ? json_escape(token_text) : NULL;
        char* chunk = escaped ? json_format("{\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                                            "\"created\":%ld,\"model\":\"%s\","
                                            "\"choices\":[{\"index\":0,\"delta\":{\"content\":"
                                            "\"%s\"},\"finish_reason\":null}]}",
                                            comp_id, created, model_name, escaped)
                              : NULL;
        if (chunk)
            send_sse_chunk(fd, chunk);
        cml_free(chunk);
        cml_free(escaped);
        cml_free(token_text);
        if (!chunk)
            break;
        if (model->current_seq_len >= model->config.max_seq_len)
            break;
    }

    char* done = json_format("{\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                             "\"created\":%ld,\"model\":\"%s\","
                             "\"choices\":[{\"index\":0,\"delta\":{},"
                             "\"finish_reason\":\"stop\"}]}",
                             comp_id, created, model_name);
    if (done)
        send_sse_chunk(fd, done);
    send_sse_chunk(fd, "[DONE]");
    cml_free(done);
    cml_free(history);
    cml_free(prompt_tokens);
}

/**
 * Generate a full completion for `prompt` and send it as one chat.completion JSON object.
 * @param fd (int)
 * @param model (CMLLLaMAModel*)
 * @param tokenizer (CMLTokenizer*)
 * @param prompt (const char*)
 * @param gen_config (const CMLGenerationConfig*)
 * @param comp_id (const char*)
 * @param created (long)
 * @param model_name (const char*)
 * @return (void)
 */
static void full_completion(int fd, CMLLLaMAModel* model, CMLTokenizer* tokenizer,
                            const char* prompt, const CMLGenerationConfig* gen_config,
                            const char* comp_id, long created, const char* model_name) {
    CMLGenerationResult* result = cml_llama_generate(model, prompt, gen_config);
    if (!result) {
        send_error(fd, 500, "Internal Server Error", "Generation failed", "server_error");
        return;
    }
    int prompt_tokens_count = 0;
    int* pt                 = cml_tokenizer_encode(tokenizer, prompt, &prompt_tokens_count);
    cml_free(pt);
    if (prompt_tokens_count < 0 || prompt_tokens_count > result->num_tokens)
        prompt_tokens_count = result->num_tokens;
    int completion_tokens = result->num_tokens - prompt_tokens_count;
    char* completion =
        completion_tokens > 0
            ? cml_tokenizer_decode(tokenizer, result->token_ids + prompt_tokens_count,
                                   completion_tokens)
            : cml_strdup("");
    char* escaped = completion ? json_escape(completion) : NULL;
    char* resp    = escaped ? json_format("{\"id\":\"%s\",\"object\":\"chat.completion\","
                                             "\"created\":%ld,\"model\":\"%s\","
                                             "\"choices\":[{\"index\":0,\"message\":{\"role\":"
                                             "\"assistant\",\"content\":\"%s\"},\"finish_reason\":"
                                             "\"stop\"}],\"usage\":{\"prompt_tokens\":%d,"
                                             "\"completion_tokens\":%d,\"total_tokens\":%d}}",
                                          comp_id, created, model_name, escaped, prompt_tokens_count,
                                          completion_tokens, result->num_tokens)
                            : NULL;
    if (resp)
        send_http_response(fd, 200, "OK", "application/json", resp);
    else
        send_error(fd, 500, "Internal Server Error", "Generation failed", "server_error");
    cml_free(resp);
    cml_free(escaped);
    cml_free(completion);
    cml_generation_result_free(result);
}

/**
 * Chat-completions handler: validate the request, build a prompt from the messages, and reply
 * either as SSE token chunks (stream) or one JSON completion.
 * @param fd (int)
 * @param srv (CMLOpenAIServer*)
 * @param body (const CMLJsonValue*)
 * @return (void)
 */
static void chat_completions(int fd, CMLOpenAIServer* srv, const CMLJsonValue* body) {
    CMLLLaMAModel* model    = (CMLLLaMAModel*)srv->model;
    CMLTokenizer* tokenizer = (CMLTokenizer*)srv->tokenizer;

    if (!model || !tokenizer) {
        send_error(fd, 503, "Service Unavailable", "Model not loaded", "server_error");
        return;
    }
    const CMLJsonValue* msgs = cml_json_get(body, "messages");
    int num_msgs             = count_messages(msgs);
    if (num_msgs <= 0) {
        send_error(fd, 400, "Bad Request", "messages must be a non-empty array of objects",
                   "invalid_request_error");
        return;
    }

    int max_tokens = req_int(body, "max_tokens", srv->max_tokens);
    if (max_tokens < 1) {
        send_error(fd, 400, "Bad Request", "max_tokens must be a positive integer",
                   "invalid_request_error");
        return;
    }
    if (max_tokens > model->config.max_seq_len)
        max_tokens = model->config.max_seq_len;

    CMLGenerationConfig gen_config = cml_generation_default_config();
    gen_config.temperature         = req_float(body, "temperature", srv->temperature);
    gen_config.top_p               = req_float(body, "top_p", srv->top_p);
    gen_config.top_k               = req_int(body, "top_k", 0);
    gen_config.min_p               = req_float(body, "min_p", 0.0f);
    gen_config.typical_p           = req_float(body, "typical_p", 0.0f);
    gen_config.repetition_penalty  = req_float(body, "repetition_penalty", 1.0f);
    gen_config.frequency_penalty   = req_float(body, "frequency_penalty", 0.0f);
    gen_config.presence_penalty    = req_float(body, "presence_penalty", 0.0f);
    int seed                       = req_int(body, "seed", 0);
    gen_config.seed                = (uint64_t)(seed > 0 ? seed : 0);
    gen_config.max_new_tokens      = max_tokens;
    gen_config.do_sample           = (gen_config.temperature > 0.0f);
    bool stream                    = req_bool(body, "stream", false);

    char prompt[32768] = {0};
    size_t prompt_off  = 0;
    for (int i = 0; i < num_msgs && prompt_off < sizeof(prompt) - 1; i++) {
        const CMLJsonValue* m = cml_json_at(msgs, (size_t)i);
        int written = snprintf(prompt + prompt_off, sizeof(prompt) - prompt_off, "[%s]: %s\n",
                               cml_json_string(cml_json_get(m, "role")),
                               cml_json_string(cml_json_get(m, "content")));
        if (written < 0)
            break;
        prompt_off += (size_t)written;
    }

    char comp_id[64];
    generate_id(comp_id, sizeof(comp_id));
    long created     = (long)time(NULL);
    char* model_name = json_escape(srv->model_name[0] ? srv->model_name : "cml-default");
    if (!model_name) {
        send_error(fd, 500, "Internal Server Error", "out of memory", "server_error");
        return;
    }

    if (stream)
        stream_completion(fd, model, tokenizer, prompt, &gen_config, max_tokens, comp_id, created,
                          model_name);
    else
        full_completion(fd, model, tokenizer, prompt, &gen_config, comp_id, created, model_name);
    cml_free(model_name);
}

/**
 * Parse a chat completions request body as JSON and answer it, or reply 400 if it is not an object.
 * @param fd (int)
 * @param srv (CMLOpenAIServer*)
 * @param body_json (const char*)
 * @return (void)
 */
static void handle_chat_completions(int fd, CMLOpenAIServer* srv, const char* body_json) {
    CMLJsonValue* body = cml_json_parse(body_json, strlen(body_json), NULL, 0);
    if (!body || body->type != CML_JSON_OBJECT)
        send_error(fd, 400, "Bad Request", "request body must be a JSON object",
                   "invalid_request_error");
    else
        chat_completions(fd, srv, body);
    cml_json_free(body);
}

/**
 * Route a raw HTTP request to the health, models, chat-completions or CORS/404 handler.
 * @param fd (int)
 * @param srv (CMLOpenAIServer*)
 * @param request (const char*)
 * @return (void)
 */
static void handle_request(int fd, CMLOpenAIServer* srv, const char* request) {
    const char* body = strstr(request, "\r\n\r\n");
    if (body)
        body += 4;

    if (strncmp(request, "GET /health", 11) == 0) {
        handle_health(fd);
    } else if (strncmp(request, "GET /v1/models", 14) == 0) {
        handle_models(fd, srv);
    } else if (strncmp(request, "POST /v1/chat/completions", 25) == 0) {
        if (!body) {
            send_http_response(fd, 400, "Bad Request", "application/json",
                               "{\"error\":{\"message\":\"Missing body\"}}");
            return;
        }
        handle_chat_completions(fd, srv, body);
    } else if (strncmp(request, "OPTIONS ", 8) == 0) {
        char cors[] = "";
        char hdr[256];
        int hdr_len = snprintf(hdr, sizeof(hdr),
                               "HTTP/1.1 204 No Content\r\n"
                               "Access-Control-Allow-Origin: *\r\n"
                               "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                               "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                               "Connection: close\r\n\r\n");
        send(fd, hdr, (size_t)hdr_len, MSG_NOSIGNAL);
        (void)cors;
    } else {
        send_http_response(fd, 404, "Not Found", "application/json",
                           "{\"error\":{\"message\":\"Not found\"}}");
    }
}

/**
 * Allocate an OpenAI-compatible server bound to `port` with default sampling settings.
 * @param port (int)
 * @return (CMLOpenAIServer*)
 */
CMLOpenAIServer* cml_openai_server_create(int port) {
    if (port <= 0)
        return NULL;

    CMLOpenAIServer* srv = (CMLOpenAIServer*)cml_calloc(1, sizeof(CMLOpenAIServer));
    if (!srv)
        return NULL;

    srv->port             = port;
    srv->listen_fd        = -1;
    srv->max_tokens       = 256;
    srv->client_timeout_s = 30;
    srv->temperature      = 0.8f;
    srv->top_p            = 0.9f;

    return srv;
}

/**
 * Load a GGUF LLaMA model from `model_path` and wire up the serving scheduler and KV cache.
 * @param srv (CMLOpenAIServer*)
 * @param model_path (const char*)
 * @return (int)
 */
int cml_openai_server_load_model(CMLOpenAIServer* srv, const char* model_path) {
    if (!srv || !model_path)
        return -1;

    strncpy(srv->model_path, model_path, sizeof(srv->model_path) - 1);

    const char* basename = strrchr(model_path, '/');
    basename             = basename ? basename + 1 : model_path;
    strncpy(srv->model_name, basename, sizeof(srv->model_name) - 1);

    CMLLLaMAConfig config;
    if (cml_llama_config_from_gguf(model_path, &config) != 0) {
        LOG_ERROR("openai_api: cannot read a LLaMA config from %s", model_path);
        return -1;
    }
    CMLLLaMAModel* model = cml_llama_create(&config);
    if (!model) {
        LOG_ERROR("openai_api: failed to create model");
        return -1;
    }

    if (cml_llama_load_gguf(model, model_path) != 0) {
        LOG_ERROR("openai_api: failed to load weights from %s", model_path);
        cml_llama_free(model);
        return -1;
    }

    srv->model     = model;
    srv->tokenizer = model->tokenizer;

    CMLServingConfig scfg = cml_serving_default_config();
    scfg.max_batch_size   = 4;
    srv->serving          = cml_serving_create(&scfg);
    if (srv->serving) {
        int head_dim  = model->config.hidden_size / model->config.num_heads;
        srv->kv_cache = cml_paged_kv_cache_create(512, 64, model->config.num_kv_heads, head_dim);
        if (srv->kv_cache) {
            cml_serving_set_kv_cache(srv->serving, srv->kv_cache);
            LOG_INFO("OpenAI API: paged KV cache and serving scheduler initialized");
        }
    }

    LOG_INFO("OpenAI API: loaded model from %s", model_path);
    return 0;
}

/**
 * Bind, listen and serve requests until stopped. Uses poll() with a timeout so
 * cml_openai_server_stop reliably wakes the accept loop on all platforms.
 * @param srv (CMLOpenAIServer*)
 * @return (int)
 */
int cml_openai_server_run(CMLOpenAIServer* srv) {
    if (!srv)
        return -1;

    srv->listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (srv->listen_fd < 0) {
        LOG_ERROR("openai_api: socket() failed: %s", strerror(errno));
        return -1;
    }

    int opt = 1;
    setsockopt(srv->listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr = {0};
    addr.sin_family         = AF_INET;
    addr.sin_addr.s_addr    = INADDR_ANY;
    addr.sin_port           = htons((uint16_t)srv->port);

    if (bind(srv->listen_fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        LOG_ERROR("openai_api: bind() port %d failed: %s", srv->port, strerror(errno));
        close(srv->listen_fd);
        srv->listen_fd = -1;
        return -1;
    }

    if (listen(srv->listen_fd, 16) != 0) {
        LOG_ERROR("openai_api: listen() failed: %s", strerror(errno));
        close(srv->listen_fd);
        srv->listen_fd = -1;
        return -1;
    }

    srv->running = true;
    LOG_INFO("OpenAI-compatible API server listening on port %d", srv->port);
    LOG_INFO("  POST /v1/chat/completions");
    LOG_INFO("  GET  /v1/models");
    LOG_INFO("  GET  /health");

    char* buf = (char*)cml_malloc(HTTP_BUF_SIZE);
    if (!buf) {
        LOG_ERROR("openai_api: buffer allocation failed");
        return -1;
    }

    while (srv->running) {
        struct pollfd pfd = {.fd = srv->listen_fd, .events = POLLIN};
        int ready         = poll(&pfd, 1, 100);
        if (ready < 0 && errno != EINTR) {
            LOG_ERROR("openai_api: poll() failed: %s", strerror(errno));
            break;
        }
        if (ready <= 0)
            continue;

        struct sockaddr_in client_addr;
        socklen_t addr_len = sizeof(client_addr);
        int client_fd      = accept(srv->listen_fd, (struct sockaddr*)&client_addr, &addr_len);
        if (client_fd < 0) {
            if (!srv->running)
                break;
            if (errno == EINTR)
                continue;
            LOG_ERROR("openai_api: accept() failed: %s", strerror(errno));
            continue;
        }

        int flag                = 1;
        struct timeval io_limit = {.tv_sec = srv->client_timeout_s, .tv_usec = 0};
        setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
        setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &io_limit, sizeof(io_limit));
        setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &io_limit, sizeof(io_limit));

        int n = recv_http_request(client_fd, buf, HTTP_BUF_SIZE);
        if (n > 0) {
            handle_request(client_fd, srv, buf);
        }

        close(client_fd);
    }

    cml_free(buf);
    return 0;
}

/**
 * Signal the run loop to exit and shut down the listening socket.
 * @param srv (CMLOpenAIServer*)
 * @return (void)
 */
void cml_openai_server_stop(CMLOpenAIServer* srv) {
    if (!srv)
        return;
    srv->running = false;
    if (srv->listen_fd >= 0) {
        shutdown(srv->listen_fd, SHUT_RDWR);
    }
}

/**
 * Stop the server and free the model, serving context, KV cache and socket.
 * @param srv (CMLOpenAIServer*)
 * @return (void)
 */
void cml_openai_server_free(CMLOpenAIServer* srv) {
    if (!srv)
        return;
    cml_openai_server_stop(srv);
    if (srv->listen_fd >= 0) {
        close(srv->listen_fd);
    }
    if (srv->model) {
        cml_llama_free((CMLLLaMAModel*)srv->model);
        srv->model = NULL;
    }
    if (srv->serving) {
        cml_serving_free(srv->serving);
        srv->serving = NULL;
    }
    if (srv->kv_cache) {
        cml_paged_kv_cache_free(srv->kv_cache);
        srv->kv_cache = NULL;
    }
    cml_free(srv);
}
