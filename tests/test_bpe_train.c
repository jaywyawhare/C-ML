#include <stdio.h>
#include <string.h>
#include "cml.h"
#include "nn/llm_ops.h"
#include "test_harness.h"

static int test_trains_and_roundtrips(void) {
    const char* corpus[] = {"ababababab", "abcabcabc", "aaaa bbbb"};
    CMLTokenizer* tok    = cml_tokenizer_train(corpus, 3, 40);
    if (!tok)
        return 0;

    int ok = cml_tokenizer_vocab_size(tok) > 4;

    const char* text = "ababab";
    int n            = 0;
    int* ids         = cml_tokenizer_encode(tok, text, &n);
    ok &= ids != NULL && n > 0;
    ok &= n < (int)strlen(text);
    char* back = cml_tokenizer_decode(tok, ids, n);
    ok &= back != NULL && strcmp(back, text) == 0;

    cml_free(ids);
    cml_free(back);
    cml_tokenizer_free(tok);
    return ok;
}

static int test_roundtrip_unseen_chars(void) {
    const char* corpus[] = {"hello world hello"};
    CMLTokenizer* tok    = cml_tokenizer_train(corpus, 1, 30);
    if (!tok)
        return 0;
    const char* text = "world hello";
    int n            = 0;
    int* ids         = cml_tokenizer_encode(tok, text, &n);
    char* back       = cml_tokenizer_decode(tok, ids, n);
    int ok           = back != NULL && strcmp(back, text) == 0;
    cml_free(ids);
    cml_free(back);
    cml_tokenizer_free(tok);
    return ok;
}

static int test_rejects_bad_args(void) {
    return cml_tokenizer_train(NULL, 1, 10) == NULL &&
           cml_tokenizer_train((const char*[]){"x"}, 0, 10) == NULL;
}

int main(void) {
    cml_init();
    printf("=== BPE tokenizer training ===\n");
    TEST(trains_and_roundtrips);
    TEST(roundtrip_unseen_chars);
    TEST(rejects_bad_args);
    cml_cleanup();
    return TEST_SUMMARY();
}
