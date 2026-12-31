#pragma once
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#ifdef ASTRAF0_BUILD
#define ASTRAF0_API __declspec(dllexport)
#else
#define ASTRAF0_API __declspec(dllimport)
#endif
#else
#define ASTRAF0_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

ASTRAF0_API const char *astraf0_backend(void);

ASTRAF0_API int astraf0_predict(const float *audio, size_t n, float threshold, float *hz,
                                float *confidence);

ASTRAF0_API int astraf0_predict_f64(const double *audio, size_t n, float threshold, float *hz,
                                    float *confidence);
ASTRAF0_API int astraf0_predict_i16(const int16_t *audio, size_t n, float threshold, float *hz,
                                    float *confidence);
ASTRAF0_API int astraf0_predict_i32(const int32_t *audio, size_t n, float threshold, float *hz,
                                    float *confidence);
ASTRAF0_API int astraf0_predict_u8(const uint8_t *audio, size_t n, float threshold, float *hz,
                                   float *confidence);

enum astraf0_format {
    ASTRAF0_F32 = 0,
    ASTRAF0_F64 = 1,
    ASTRAF0_S16 = 2,
    ASTRAF0_S32 = 3,
    ASTRAF0_U8 = 4,
    ASTRAF0_F16 = 5,
    ASTRAF0_S8 = 6,
    ASTRAF0_U16 = 7,
    ASTRAF0_U32 = 8,
    ASTRAF0_S64 = 9,
    ASTRAF0_U64 = 10,
    ASTRAF0_BYTESWAP = 16
};
ASTRAF0_API int astraf0_predict_strided(const void *audio, size_t n, ptrdiff_t step, int format,
                                        float threshold, float *hz, float *confidence);

typedef struct astraf0_clip {
    const void *audio;
    size_t n;
    ptrdiff_t step;
    int format;
    float *hz;
    float *confidence;
} astraf0_clip;

ASTRAF0_API int astraf0_predict_batch(const astraf0_clip *clips, size_t count, float threshold,
                                      size_t *failed_index);

#ifdef __cplusplus
}
#endif
