#include "scheduling.h"
#include <thread>
#ifdef __linux__
#include <cstdio>
#include <cstring>
#include <sched.h>
#elif defined(__APPLE__) && defined(__aarch64__)
#include <sys/sysctl.h>
#elif defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#endif

namespace astra {
int cpu_quota() {
#ifdef __linux__
    char line[4096];
    const char *group = "";
    if (auto f = std::fopen("/proc/self/cgroup", "r")) {
        while (std::fgets(line, sizeof(line), f)) {
            if (std::strncmp(line, "0::/", 4) == 0 && std::strchr(line, '\n')) {
                line[std::strcspn(line, "\n")] = 0;
                if (line[4] && !std::strstr(line, "/.."))
                    group = line + 3;
                break;
            }
        }
        std::fclose(f);
    }
    int limit = Team::batch_maximum, length = int(std::strlen(group));
    for (;;) {
        char path[sizeof(line) + 32];
        std::snprintf(path, sizeof(path), "/sys/fs/cgroup%.*s/cpu.max", length, group);
        if (auto f = std::fopen(path, "r")) {
            long long quota, period;
            if (std::fscanf(f, "%lld %lld", &quota, &period) == 2 && quota > 0 && period > 0)
                limit = int(std::min<long long>(limit, 1 + (quota - 1) / period));
            std::fclose(f);
        }
        if (!length || limit == 1)
            return limit;
        while (length && group[--length] != '/') {
        }
    }
#else
    return Team::batch_maximum;
#endif
}

int available_cpus() {
#ifdef __linux__
    cpu_set_t cpus;
    if (sched_getaffinity(0, sizeof(cpus), &cpus) == 0)
        return CPU_COUNT(&cpus);
#elif defined(__APPLE__) && defined(__aarch64__)
    int n;
    size_t size = sizeof(n);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &size, nullptr, 0) == 0)
        return n;
#elif defined(_WIN32)
    DWORD_PTR process, system;
    if (GetProcessAffinityMask(GetCurrentProcess(), &process, &system)) {
        int count = 0;
        for (; process; process &= process - 1)
            ++count;
        return count;
    }
#endif
    return int(std::thread::hardware_concurrency());
}

}
