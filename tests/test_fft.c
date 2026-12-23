#include <stdio.h>
#include <math.h>
#include <string.h>
#include "cml.h"
#include "test_harness.h"

/**
 * Whether an inverse FFT of the forward FFT restores the signal.
 * @param re0 (const float*)
 * @param im0 (const float*)
 * @param n (int) - at most 16
 * @return (int)
 */
static int fft_roundtrips(const float* re0, const float* im0, int n) {
    float re[16], im[16];
    memcpy(re, re0, sizeof(float) * n);
    memcpy(im, im0, sizeof(float) * n);
    cml_fft_1d(re, im, n, 0);
    cml_fft_1d(re, im, n, 1);
    return arrays_close(re, re0, n, 1e-3f) && arrays_close(im, im0, n, 1e-3f);
}

int main(void) {
    cml_init();
    printf("=== FFT ===\n");

    {
        int n       = 8;
        float re[8] = {1, 0, 0, 0, 0, 0, 0, 0}, im[8] = {0};
        cml_fft_1d(re, im, n, 0);
        int ok = 1;
        for (int k = 0; k < n; k++)
            if (fabsf(re[k] - 1.0f) > 1e-4f || fabsf(im[k]) > 1e-4f)
                ok = 0;
        CHECK("FFT(impulse) = all ones (pow2 radix-2)", ok);
    }

    {
        float re[16], im[16];
        for (int i = 0; i < 16; i++) {
            re[i] = sinf(0.5f * i) + 0.3f * i;
            im[i] = cosf(0.2f * i);
        }
        CHECK("IFFT(FFT(x)) == x (pow2)", fft_roundtrips(re, im, 16));
    }

    {
        float re[6], im[6];
        for (int i = 0; i < 6; i++) {
            re[i] = (float)(i - 2);
            im[i] = (float)(i % 3);
        }
        CHECK("IFFT(FFT(x)) == x (non-pow2 DFT fallback)", fft_roundtrips(re, im, 6));
    }

    {
        int n       = 4;
        float re[4] = {2, 2, 2, 2}, im[4] = {0};
        cml_fft_1d(re, im, n, 0);
        CHECK("FFT(constant) DC bin = n*c", fabsf(re[0] - 8.0f) < 1e-4f && fabsf(re[1]) < 1e-4f);
    }

    {
        float xd[8] = {1, 0, 2, 0, 3, 0, 4, 0};
        Tensor* x   = cml_tensor_2d(xd, 4, 2);
        Tensor* X   = cml_fft(x, 0);
        Tensor* xi  = cml_fft(X, 1);
        float* d    = (float*)tensor_data_ptr(xi);
        int ok      = X && xi && fabsf(d[0] - 1.0f) < 1e-3f && fabsf(d[2] - 2.0f) < 1e-3f &&
                 fabsf(d[6] - 4.0f) < 1e-3f;
        CHECK("cml_fft tensor round-trip [n,2]", ok);
        tensor_free(x);
        tensor_free(X);
        tensor_free(xi);
    }

    {
        float img[32];
        for (int i = 0; i < 16; i++) {
            img[2 * i]     = (float)((i * 7) % 5) - 2.0f;
            img[2 * i + 1] = 0.0f;
        }
        float orig[32];
        for (int i = 0; i < 32; i++)
            orig[i] = img[i];
        int shp[3] = {4, 4, 2};
        Tensor* x  = cml_tensor(img, shp, 3, NULL);
        Tensor* X  = cml_fft2(x, 0);
        Tensor* xi = cml_fft2(X, 1);
        float* d   = (float*)tensor_data_ptr(xi);
        int ok     = X && xi;
        for (int i = 0; i < 32 && ok; i++)
            if (fabsf(d[i] - orig[i]) > 1e-3f)
                ok = 0;
        CHECK("cml_fft2 2-D round-trip [4,4,2]", ok);
        tensor_free(x);
        tensor_free(X);
        tensor_free(xi);
    }

    return TEST_SUMMARY();
}
