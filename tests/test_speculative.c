#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#include "cml.h"
#include "nn/speculative.h"
#include "test_harness.h"

#define MOCK_VOCAB_SIZE 32

typedef struct MockModelCtx {
    int predict_token;
} MockModelCtx;

static Tensor* mock_forward(void* model_ctx, const int* token_ids, int seq_len) {
    (void)token_ids;

    MockModelCtx* ctx = (MockModelCtx*)model_ctx;
    int predict       = ctx->predict_token;

    int shape[]      = {seq_len, MOCK_VOCAB_SIZE};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* logits = tensor_zeros(shape, 2, &cfg);
    if (!logits)
        return NULL;
    tensor_ensure_executed(logits);

    float* data = (float*)tensor_data_ptr(logits);
    if (!data) {
        tensor_free(logits);
        return NULL;
    }

    for (int r = 0; r < seq_len; r++) {
        data[r * MOCK_VOCAB_SIZE + predict] = 10.0f;
    }

    return logits;
}

static int mock_sample(void* model_ctx, Tensor* logits, float temperature) {
    (void)model_ctx;
    (void)temperature;

    if (!logits)
        return 0;
    tensor_ensure_executed(logits);
    float* data = (float*)tensor_data_ptr(logits);
    if (!data)
        return 0;

    int seq_len = logits->shape[0];
    int vocab   = logits->shape[1];
    int offset  = (seq_len - 1) * vocab;

    int best       = 0;
    float best_val = data[offset];
    for (int i = 1; i < vocab; i++) {
        if (data[offset + i] > best_val) {
            best_val = data[offset + i];
            best     = i;
        }
    }
    return best;
}

typedef struct PartialAgreeCtx {
    int agree_count;
    int agree_token;
    int disagree_token;
} PartialAgreeCtx;

static Tensor* partial_agree_forward(void* model_ctx, const int* token_ids, int seq_len) {
    (void)token_ids;

    PartialAgreeCtx* ctx = (PartialAgreeCtx*)model_ctx;

    int shape[]      = {seq_len, MOCK_VOCAB_SIZE};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* logits = tensor_zeros(shape, 2, &cfg);
    if (!logits)
        return NULL;
    tensor_ensure_executed(logits);

    float* data = (float*)tensor_data_ptr(logits);
    if (!data) {
        tensor_free(logits);
        return NULL;
    }

    for (int r = 0; r < seq_len; r++) {
        int tok = (r < ctx->agree_count) ? ctx->agree_token : ctx->disagree_token;
        data[r * MOCK_VOCAB_SIZE + tok] = 10.0f;
    }

    return logits;
}

static int partial_agree_sample(void* model_ctx, Tensor* logits, float temperature) {
    return mock_sample(model_ctx, logits, temperature);
}

static int test_create_free(void) {
    CMLSpeculativeConfig cfg   = cml_speculative_default_config();
    CMLSpeculativeDecoder* dec = cml_speculative_create(&cfg, MOCK_VOCAB_SIZE);
    if (!dec)
        return 0;
    if (dec->vocab_size != MOCK_VOCAB_SIZE) {
        cml_speculative_free(dec);
        return 0;
    }
    if (dec->config.num_draft_tokens != 5) {
        cml_speculative_free(dec);
        return 0;
    }
    cml_speculative_free(dec);
    return 1;
}

static int test_create_null_config(void) {
    CMLSpeculativeDecoder* dec = cml_speculative_create(NULL, MOCK_VOCAB_SIZE);
    if (dec != NULL) {
        cml_speculative_free(dec);
        return 0;
    }
    return 1;
}

static int test_create_bad_vocab(void) {
    CMLSpeculativeConfig cfg   = cml_speculative_default_config();
    CMLSpeculativeDecoder* dec = cml_speculative_create(&cfg, 0);
    if (dec != NULL) {
        cml_speculative_free(dec);
        return 0;
    }
    dec = cml_speculative_create(&cfg, -1);
    if (dec != NULL) {
        cml_speculative_free(dec);
        return 0;
    }
    return 1;
}

static int test_create_bad_k(void) {
    CMLSpeculativeConfig cfg   = cml_speculative_default_config();
    cfg.num_draft_tokens       = 0;
    CMLSpeculativeDecoder* dec = cml_speculative_create(&cfg, MOCK_VOCAB_SIZE);
    if (dec != NULL) {
        cml_speculative_free(dec);
        return 0;
    }

    cfg.num_draft_tokens = CML_SPEC_MAX_DRAFT_TOKENS + 1;
    dec                  = cml_speculative_create(&cfg, MOCK_VOCAB_SIZE);
    if (dec != NULL) {
        cml_speculative_free(dec);
        return 0;
    }
    return 1;
}

static int test_free_null(void) {
    cml_speculative_free(NULL);
    return 1;
}

static int test_result_free_null(void) {
    cml_speculative_result_free(NULL);
    return 1;
}

static int test_default_config(void) {
    CMLSpeculativeConfig cfg = cml_speculative_default_config();
    if (cfg.num_draft_tokens != 5)
        return 0;
    if (fabsf(cfg.temperature - 0.8f) > 1e-5f)
        return 0;
    if (fabsf(cfg.top_p - 0.9f) > 1e-5f)
        return 0;
    if (cfg.top_k != 40)
        return 0;
    if (!cfg.do_sample)
        return 0;
    return 1;
}

static int test_full_agreement(void) {
    CMLSpeculativeConfig cfg   = cml_speculative_default_config();
    cfg.num_draft_tokens       = 5;
    CMLSpeculativeDecoder* dec = cml_speculative_create(&cfg, MOCK_VOCAB_SIZE);
    if (!dec)
        return 0;

    MockModelCtx draft_ctx  = {.predict_token = 7};
    MockModelCtx target_ctx = {.predict_token = 7};

    cml_speculative_set_draft_model(dec, &draft_ctx, mock_forward, mock_sample);
    cml_speculative_set_target_model(dec, &target_ctx, mock_forward, mock_sample);

    int prefix[]              = {1, 2, 3};
    CMLSpeculativeResult* res = cml_speculative_decode_step(dec, prefix, 3);
    if (!res) {
        cml_speculative_free(dec);
        return 0;
    }

    if (res->num_accepted != 6) {
        printf("(expected 6 accepted, got %d) ", res->num_accepted);
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }

    if (fabsf(res->acceptance_rate - 1.0f) > 1e-5f) {
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }

    for (int i = 0; i < res->num_accepted; i++) {
        if (res->accepted_tokens[i] != 7) {
            cml_speculative_result_free(res);
            cml_speculative_free(dec);
            return 0;
        }
    }

    if (res->num_drafted != 5) {
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }

    cml_speculative_result_free(res);
    cml_speculative_free(dec);
    return 1;
}

static int test_full_disagreement(void) {
    CMLSpeculativeConfig cfg   = cml_speculative_default_config();
    cfg.num_draft_tokens       = 5;
    CMLSpeculativeDecoder* dec = cml_speculative_create(&cfg, MOCK_VOCAB_SIZE);
    if (!dec)
        return 0;

    MockModelCtx draft_ctx  = {.predict_token = 7};
    MockModelCtx target_ctx = {.predict_token = 13};

    cml_speculative_set_draft_model(dec, &draft_ctx, mock_forward, mock_sample);
    cml_speculative_set_target_model(dec, &target_ctx, mock_forward, mock_sample);

    int prefix[]              = {1, 2, 3};
    CMLSpeculativeResult* res = cml_speculative_decode_step(dec, prefix, 3);
    if (!res) {
        cml_speculative_free(dec);
        return 0;
    }

    if (res->num_accepted != 1) {
        printf("(expected 1 accepted, got %d) ", res->num_accepted);
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }

    if (res->accepted_tokens[0] != 13) {
        printf("(expected correction 13, got %d) ", res->accepted_tokens[0]);
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }

    if (fabsf(res->acceptance_rate) > 1e-5f) {
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }

    cml_speculative_result_free(res);
    cml_speculative_free(dec);
    return 1;
}

static int test_partial_agreement(void) {
    CMLSpeculativeConfig cfg   = cml_speculative_default_config();
    cfg.num_draft_tokens       = 5;
    CMLSpeculativeDecoder* dec = cml_speculative_create(&cfg, MOCK_VOCAB_SIZE);
    if (!dec)
        return 0;

    MockModelCtx draft_ctx = {.predict_token = 7};
    cml_speculative_set_draft_model(dec, &draft_ctx, mock_forward, mock_sample);

    PartialAgreeCtx target_ctx = {.agree_count = 5, .agree_token = 7, .disagree_token = 13};
    cml_speculative_set_target_model(dec, &target_ctx, partial_agree_forward, partial_agree_sample);

    int prefix[]              = {1, 2, 3};
    CMLSpeculativeResult* res = cml_speculative_decode_step(dec, prefix, 3);
    if (!res) {
        cml_speculative_free(dec);
        return 0;
    }

    if (res->num_accepted != 4) {
        printf("(expected 4 accepted, got %d) ", res->num_accepted);
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }

    for (int i = 0; i < 3; i++) {
        if (res->accepted_tokens[i] != 7) {
            printf("(token %d expected 7, got %d) ", i, res->accepted_tokens[i]);
            cml_speculative_result_free(res);
            cml_speculative_free(dec);
            return 0;
        }
    }
    if (res->accepted_tokens[3] != 13) {
        printf("(correction expected 13, got %d) ", res->accepted_tokens[3]);
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }

    if (fabsf(res->acceptance_rate - 0.6f) > 1e-5f) {
        printf("(expected rate 0.6, got %.4f) ", res->acceptance_rate);
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }

    cml_speculative_result_free(res);
    cml_speculative_free(dec);
    return 1;
}

static int test_acceptance_rate_stats(void) {
    CMLSpeculativeConfig cfg   = cml_speculative_default_config();
    cfg.num_draft_tokens       = 5;
    CMLSpeculativeDecoder* dec = cml_speculative_create(&cfg, MOCK_VOCAB_SIZE);
    if (!dec)
        return 0;

    if (fabsf(cml_speculative_acceptance_rate(dec)) > 1e-5f) {
        cml_speculative_free(dec);
        return 0;
    }

    MockModelCtx agree_ctx = {.predict_token = 7};
    cml_speculative_set_draft_model(dec, &agree_ctx, mock_forward, mock_sample);
    cml_speculative_set_target_model(dec, &agree_ctx, mock_forward, mock_sample);

    int prefix[]               = {1, 2, 3};
    CMLSpeculativeResult* res1 = cml_speculative_decode_step(dec, prefix, 3);
    if (!res1) {
        cml_speculative_free(dec);
        return 0;
    }
    cml_speculative_result_free(res1);

    float rate = cml_speculative_acceptance_rate(dec);
    if (fabsf(rate - 1.0f) > 1e-5f) {
        printf("(after agree step: expected 1.0, got %.4f) ", rate);
        cml_speculative_free(dec);
        return 0;
    }

    MockModelCtx disagree_target = {.predict_token = 13};
    cml_speculative_set_target_model(dec, &disagree_target, mock_forward, mock_sample);

    CMLSpeculativeResult* res2 = cml_speculative_decode_step(dec, prefix, 3);
    if (!res2) {
        cml_speculative_free(dec);
        return 0;
    }
    cml_speculative_result_free(res2);

    rate = cml_speculative_acceptance_rate(dec);
    if (fabsf(rate - 0.5f) > 1e-5f) {
        printf("(after disagree step: expected 0.5, got %.4f) ", rate);
        cml_speculative_free(dec);
        return 0;
    }

    if (dec->total_steps != 2) {
        cml_speculative_free(dec);
        return 0;
    }

    cml_speculative_free(dec);
    return 1;
}

static int test_k_equals_1_agree(void) {
    CMLSpeculativeConfig cfg   = cml_speculative_default_config();
    cfg.num_draft_tokens       = 1;
    CMLSpeculativeDecoder* dec = cml_speculative_create(&cfg, MOCK_VOCAB_SIZE);
    if (!dec)
        return 0;

    MockModelCtx ctx = {.predict_token = 5};
    cml_speculative_set_draft_model(dec, &ctx, mock_forward, mock_sample);
    cml_speculative_set_target_model(dec, &ctx, mock_forward, mock_sample);

    int prefix[]              = {1, 2};
    CMLSpeculativeResult* res = cml_speculative_decode_step(dec, prefix, 2);
    if (!res) {
        cml_speculative_free(dec);
        return 0;
    }

    if (res->num_accepted != 2) {
        printf("(expected 2 accepted, got %d) ", res->num_accepted);
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }
    if (res->accepted_tokens[0] != 5 || res->accepted_tokens[1] != 5) {
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }
    if (fabsf(res->acceptance_rate - 1.0f) > 1e-5f) {
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }

    cml_speculative_result_free(res);
    cml_speculative_free(dec);
    return 1;
}

static int test_k_equals_1_disagree(void) {
    CMLSpeculativeConfig cfg   = cml_speculative_default_config();
    cfg.num_draft_tokens       = 1;
    CMLSpeculativeDecoder* dec = cml_speculative_create(&cfg, MOCK_VOCAB_SIZE);
    if (!dec)
        return 0;

    MockModelCtx draft_ctx  = {.predict_token = 5};
    MockModelCtx target_ctx = {.predict_token = 20};
    cml_speculative_set_draft_model(dec, &draft_ctx, mock_forward, mock_sample);
    cml_speculative_set_target_model(dec, &target_ctx, mock_forward, mock_sample);

    int prefix[]              = {1, 2};
    CMLSpeculativeResult* res = cml_speculative_decode_step(dec, prefix, 2);
    if (!res) {
        cml_speculative_free(dec);
        return 0;
    }

    if (res->num_accepted != 1) {
        printf("(expected 1 accepted, got %d) ", res->num_accepted);
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }
    if (res->accepted_tokens[0] != 20) {
        printf("(expected correction 20, got %d) ", res->accepted_tokens[0]);
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }
    if (fabsf(res->acceptance_rate) > 1e-5f) {
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }

    cml_speculative_result_free(res);
    cml_speculative_free(dec);
    return 1;
}

static int test_decode_no_callbacks(void) {
    CMLSpeculativeConfig cfg   = cml_speculative_default_config();
    CMLSpeculativeDecoder* dec = cml_speculative_create(&cfg, MOCK_VOCAB_SIZE);
    if (!dec)
        return 0;

    int prefix[]              = {1, 2, 3};
    CMLSpeculativeResult* res = cml_speculative_decode_step(dec, prefix, 3);
    if (res != NULL) {
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }

    cml_speculative_free(dec);
    return 1;
}

static int test_decode_invalid_prefix(void) {
    CMLSpeculativeConfig cfg   = cml_speculative_default_config();
    CMLSpeculativeDecoder* dec = cml_speculative_create(&cfg, MOCK_VOCAB_SIZE);
    if (!dec)
        return 0;

    MockModelCtx ctx = {.predict_token = 7};
    cml_speculative_set_draft_model(dec, &ctx, mock_forward, mock_sample);
    cml_speculative_set_target_model(dec, &ctx, mock_forward, mock_sample);

    CMLSpeculativeResult* res = cml_speculative_decode_step(dec, NULL, 3);
    if (res != NULL) {
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }

    int prefix[] = {1};
    res          = cml_speculative_decode_step(dec, prefix, 0);
    if (res != NULL) {
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }

    res = cml_speculative_decode_step(NULL, prefix, 1);
    if (res != NULL) {
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }

    cml_speculative_free(dec);
    return 1;
}

static int test_timing_fields(void) {
    CMLSpeculativeConfig cfg   = cml_speculative_default_config();
    cfg.num_draft_tokens       = 3;
    CMLSpeculativeDecoder* dec = cml_speculative_create(&cfg, MOCK_VOCAB_SIZE);
    if (!dec)
        return 0;

    MockModelCtx ctx = {.predict_token = 7};
    cml_speculative_set_draft_model(dec, &ctx, mock_forward, mock_sample);
    cml_speculative_set_target_model(dec, &ctx, mock_forward, mock_sample);

    int prefix[]              = {1, 2, 3};
    CMLSpeculativeResult* res = cml_speculative_decode_step(dec, prefix, 3);
    if (!res) {
        cml_speculative_free(dec);
        return 0;
    }

    if (res->draft_time_ms < 0.0 || res->verify_time_ms < 0.0 || res->total_time_ms < 0.0) {
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }

    if (res->total_time_ms + 0.01 < res->draft_time_ms) {
        cml_speculative_result_free(res);
        cml_speculative_free(dec);
        return 0;
    }

    cml_speculative_result_free(res);
    cml_speculative_free(dec);
    return 1;
}

static int test_set_model_null_decoder(void) {
    cml_speculative_set_draft_model(NULL, NULL, mock_forward, mock_sample);
    cml_speculative_set_target_model(NULL, NULL, mock_forward, mock_sample);
    return 1;
}

static int test_acceptance_rate_null(void) {
    if (fabsf(cml_speculative_acceptance_rate(NULL)) > 1e-5f)
        return 0;

    CMLSpeculativeConfig cfg   = cml_speculative_default_config();
    CMLSpeculativeDecoder* dec = cml_speculative_create(&cfg, MOCK_VOCAB_SIZE);
    if (!dec)
        return 0;

    if (fabsf(cml_speculative_acceptance_rate(dec)) > 1e-5f) {
        cml_speculative_free(dec);
        return 0;
    }

    cml_speculative_free(dec);
    return 1;
}

static int test_stochastic_warp_top_k1(void) {
    CMLSpeculativeConfig cfg   = cml_speculative_default_config();
    cfg.stochastic_accept      = true;
    cfg.top_k                  = 1;
    cfg.num_draft_tokens       = 3;
    CMLSpeculativeDecoder* dec = cml_speculative_create(&cfg, MOCK_VOCAB_SIZE);
    if (!dec)
        return 0;

    MockModelCtx ctx = {.predict_token = 9};
    cml_speculative_set_draft_model(dec, &ctx, mock_forward, mock_sample);
    cml_speculative_set_target_model(dec, &ctx, mock_forward, mock_sample);

    int prefix[]              = {1, 2};
    CMLSpeculativeResult* res = cml_speculative_decode_step(dec, prefix, 2);
    if (!res) {
        cml_speculative_free(dec);
        return 0;
    }

    int ok = (res->num_accepted == cfg.num_draft_tokens + 1);
    for (int i = 0; ok && i < res->num_accepted; i++)
        if (res->accepted_tokens[i] != 9)
            ok = 0;

    cml_speculative_result_free(res);
    cml_speculative_free(dec);
    return ok;
}

static int test_ngram_draft(void) {
    CMLSpeculativeConfig cfg   = cml_speculative_default_config();
    cfg.num_draft_tokens       = 4;
    CMLSpeculativeDecoder* dec = cml_speculative_create(&cfg, MOCK_VOCAB_SIZE);
    if (!dec)
        return 0;

    cml_speculative_set_ngram_draft(dec, 2);
    MockModelCtx ctx = {.predict_token = 7};
    cml_speculative_set_target_model(dec, &ctx, mock_forward, mock_sample);

    int prefix[]              = {5, 6, 7, 5, 6};
    CMLSpeculativeResult* res = cml_speculative_decode_step(dec, prefix, 5);
    if (!res) {
        cml_speculative_free(dec);
        return 0;
    }

    int ok = (res->num_drafted == 3);
    cml_speculative_result_free(res);
    cml_speculative_free(dec);
    return ok;
}

int main(void) {
    printf("test_speculative\n\n");

    TEST(create_free);
    TEST(create_null_config);
    TEST(create_bad_vocab);
    TEST(create_bad_k);
    TEST(free_null);
    TEST(result_free_null);

    TEST(default_config);

    TEST(full_agreement);
    TEST(full_disagreement);
    TEST(partial_agreement);

    TEST(acceptance_rate_stats);

    TEST(k_equals_1_agree);
    TEST(k_equals_1_disagree);
    TEST(stochastic_warp_top_k1);
    TEST(ngram_draft);
    TEST(decode_no_callbacks);
    TEST(decode_invalid_prefix);
    TEST(timing_fields);
    TEST(set_model_null_decoder);
    TEST(acceptance_rate_null);

    return TEST_SUMMARY();
}
