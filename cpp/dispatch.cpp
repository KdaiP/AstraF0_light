#include "astraf0_light.h"
#include "batch.h"

#include <cstdlib>
#include <cstring>
#include <new>

#ifdef AF_X86
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#ifdef AF_HAVE_AMX
#include <sys/syscall.h>
#include <unistd.h>
#endif
#elif defined(AF_HAVE_DOTPROD)
#if defined(__linux__)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#endif
#endif

namespace astra {

namespace {
#ifdef AF_X86
struct Registers {
    unsigned a, b, c, d;
};

Registers cpuid(int leaf, int subleaf = 0) {
#ifdef _MSC_VER
    int v[4];
    __cpuidex(v, leaf, subleaf);
    return {unsigned(v[0]), unsigned(v[1]), unsigned(v[2]), unsigned(v[3])};
#else
    Registers r;
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
    return r;
#endif
}

unsigned xcr0() {
#ifdef _MSC_VER
    return unsigned(_xgetbv(0));
#else
    unsigned bits, high;
    __asm__("xgetbv" : "=a"(bits), "=d"(high) : "c"(0));
    return bits;
#endif
}
#elif defined(AF_HAVE_DOTPROD)
#ifdef AF_HAVE_I8MM
bool has_i8mm() {
#if defined(__linux__)
    constexpr unsigned long i8mm = 1UL << 13;
    return getauxval(AT_HWCAP2) & i8mm;
#elif defined(__APPLE__)
    int flag = 0;
    size_t size = sizeof(flag);
    return sysctlbyname("hw.optional.arm.FEAT_I8MM", &flag, &size, nullptr, 0) == 0 && flag;
#endif
}
#endif
bool has_dotprod() {
#if defined(__linux__)
    return getauxval(AT_HWCAP) & HWCAP_ASIMDDP;
#elif defined(__APPLE__)
    int flag = 0;
    size_t size = sizeof(flag);
    return sysctlbyname("hw.optional.arm.FEAT_DotProd", &flag, &size, nullptr, 0) == 0 && flag;
#elif defined(_WIN32)
    return IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE);
#endif
}
#endif

Backend select() {
    const char *forced = std::getenv("ASTRAF0_BACKEND");
    auto want = [&](const char *name) { return !forced || std::strcmp(forced, name) == 0; };
#ifdef AF_X86
    constexpr unsigned avx = (1u << 27) | (1u << 28) | (1u << 12);
    if (cpuid(0).a >= 7 && (cpuid(1).c & avx) == avx) {
        auto state = xcr0();
        auto cpu = cpuid(7);
        if ((state & 6) == 6 && (cpu.b & (1u << 5))) {
#if defined(AF_HAVE_AVX512) || defined(AF_HAVE_AVX512BW)
            constexpr unsigned wide = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
            const bool zmm = (state & 0xe0) == 0xe0 && (cpu.b & wide) == wide;
#endif
#ifdef AF_HAVE_AVX512
            if (zmm && (cpu.c & (1u << 11))) {
#ifdef AF_HAVE_AMX
                constexpr unsigned tiles = (1u << 22) | (1u << 23) | (1u << 24) | (1u << 25);
                constexpr int requestPermission = 0x1023, tileData = 18;
                if (want("amx") && (state & 0x60000) == 0x60000 && (cpu.d & tiles) == tiles &&
                    cpu.a >= 1 && (cpuid(7, 1).a & (1u << 5)) &&
                    syscall(SYS_arch_prctl, requestPermission, tileData) == 0)
                    return {"amx", amx::predict, Backend::max_pack_frames};
#endif
                if (want("avx512"))
                    return {"avx512", avx512::predict, Backend::max_pack_frames};
            }
#endif
#ifdef AF_HAVE_AVXVNNI
            if (want("avxvnni") && cpu.a >= 1 && (cpuid(7, 1).a & (1u << 4)))
                return {"avxvnni", avxvnni::predict};
#endif
#ifdef AF_HAVE_AVX512BW
            if (zmm && want("avx512bw"))
                return {"avx512bw", avx512bw::predict, Backend::medium_pack_frames};
#endif
            if (want("avx2"))
                return {"avx2", avx2::predict};
        }
    }
    if (want("ssse3") && (cpuid(1).c & (1u << 9)))
        return {"ssse3", ssse3::predict, Backend::medium_pack_frames};
    constexpr Backend base{"sse2", baseline::predict, Backend::medium_pack_frames};
#elif defined(AF_ARM64)
#ifdef AF_HAVE_I8MM
    if (want("i8mm") && has_i8mm())
        return {"i8mm", i8mm::predict};
#endif
#ifdef AF_HAVE_DOTPROD
    if (want("dotprod") && has_dotprod())
        return {"dotprod", dotprod::predict};
#endif
    constexpr Backend base{"neon", baseline::predict};
#else
    constexpr Backend base{"portable", baseline::predict};
#endif
    return want(base.name) ? base : Backend{};
}

const Backend &backend() {
    static const auto selected = select();
    return selected;
}

bool valid_threshold(float threshold) {
    return threshold == -1 || (threshold >= 0 && threshold <= 1);
}

bool valid(Audio audio, float *hz, float *confidence) {
    if (audio.encoding() < Audio::F32 || audio.encoding() > Audio::U64)
        return false;
    if ((audio.size &&
         (!audio.data || reinterpret_cast<uintptr_t>(audio.data) % audio.sample_bytes())) ||
        !hz || !confidence || reinterpret_cast<uintptr_t>(hz) % alignof(float) ||
        reinterpret_cast<uintptr_t>(confidence) % alignof(float))
        return false;
    if (audio.size < 2)
        return true;
    const ptrdiff_t limit = PTRDIFF_MAX / audio.sample_bytes() / (audio.size - 1);
    return audio.step >= -limit && audio.step <= limit;
}

int run(Audio audio, float threshold, float *hz, float *confidence) {
    if (!valid_threshold(threshold) || !valid(audio, hz, confidence))
        return -1;
    auto predict = backend().predict;
    if (!predict)
        return -3;
    try {
        return predict(audio, threshold, hz, confidence, nullptr);
    } catch (const std::bad_alloc &) {
        return -2;
    }
}

int run_batch(const astraf0_clip *clips, size_t count, float threshold, size_t &failed) {
    failed = count;
    if ((!clips && count) || count > PTRDIFF_MAX / sizeof(*clips) || !valid_threshold(threshold))
        return -1;
    if (!count)
        return 0;
    for (size_t i = 0; i < count; ++i) {
        const auto &clip = clips[i];
        if (!valid(view(clip), clip.hz, clip.confidence)) {
            failed = i;
            return -1;
        }
    }
    const auto &kernel = backend();
    if (!kernel.predict)
        return -3;
    if (count == 1) {
        int status = run(view(*clips), threshold, clips->hz, clips->confidence);
        if (status)
            failed = 0;
        return status;
    }

    return batch::execute(kernel, clips, count, threshold, failed);
}
}
#ifdef AF_X86
bool has_f16c() {
    static const bool supported = (cpuid(1).c & (1u << 29)) != 0;
    return supported;
}
#endif
}

const char *astraf0_backend() {
    return astra::backend().name;
}

int astraf0_predict(const float *x, size_t n, float threshold, float *hz, float *confidence) {
    return astra::run({x, n, astra::Audio::F32}, threshold, hz, confidence);
}

int astraf0_predict_f64(const double *x, size_t n, float threshold, float *hz, float *confidence) {
    return astra::run({x, n, astra::Audio::F64}, threshold, hz, confidence);
}

int astraf0_predict_i16(const int16_t *x, size_t n, float threshold, float *hz, float *confidence) {
    return astra::run({x, n, astra::Audio::S16}, threshold, hz, confidence);
}

int astraf0_predict_i32(const int32_t *x, size_t n, float threshold, float *hz, float *confidence) {
    return astra::run({x, n, astra::Audio::S32}, threshold, hz, confidence);
}

int astraf0_predict_u8(const uint8_t *x, size_t n, float threshold, float *hz, float *confidence) {
    return astra::run({x, n, astra::Audio::U8}, threshold, hz, confidence);
}

int astraf0_predict_strided(const void *x, size_t n, ptrdiff_t step, int format, float threshold,
                            float *hz, float *confidence) {
    return astra::run({x, n, format, step}, threshold, hz, confidence);
}

int astraf0_predict_batch(const astraf0_clip *clips, size_t count, float threshold,
                          size_t *failed_index) {
    size_t failed;
    int status;
    try {
        status = astra::run_batch(clips, count, threshold, failed);
    } catch (const std::bad_alloc &) {
        status = -2;
    }
    if (failed_index)
        *failed_index = failed;
    return status;
}
