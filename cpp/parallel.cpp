#include "parallel.h"
#include "scheduling.h"
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <system_error>
#ifndef _WIN32
#include <unistd.h>
#endif
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif
#ifdef __linux__
#include <sched.h>
#elif defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#endif

namespace astra {
namespace {
inline void relax_cpu() {
#if defined(__SSE2__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ volatile("yield");
#endif
}

using Clock = std::chrono::steady_clock;
constexpr int burst_ms = 50;
constexpr auto idle = std::chrono::milliseconds(200);

thread_local int64_t headroom_until = 0;

auto now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch())
        .count();
}
}

#ifndef _WIN32
struct Worker {
    std::atomic<bool> claimed{false};
    std::mutex mutex;
    std::condition_variable cv;
    std::thread thread;
    std::atomic<Team *> team{nullptr};
    Team::Entry entry = nullptr;
    int index;
    bool live = false, stopping = false;
#ifdef __linux__
    cpu_set_t affinity;
#endif

    void loop() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            auto deadline = std::chrono::system_clock::now() + idle;
            if (!cv.wait_until(lock, deadline,
                               [&] { return team.load(std::memory_order_relaxed) || stopping; }) ||
                stopping)
                break;
            lock.unlock();
            entry(*team.load(std::memory_order_relaxed), index);
            lock.lock();
            team.store(nullptr, std::memory_order_release);
            cv.notify_one();
            lock.unlock();
            for (int i = 0; i < 2048; ++i) {
                if (team.load(std::memory_order_acquire))
                    break;
                relax_cpu();
            }
            lock.lock();
        }
        live = false;
    }

    void stop() {
        if (!thread.joinable())
            return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
            cv.notify_one();
        }
        thread.join();
        stopping = false;
    }
    ~Worker() { stop(); }

    void submit(Team &owner, Team::Entry fn, int i) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!live) {
            if (thread.joinable())
                thread.join();
            thread = std::thread(&Worker::loop, this);
            live = true;
        }
        index = i;
        entry = fn;
        team.store(&owner, std::memory_order_release);
        cv.notify_one();
    }

    void release() {
        for (int i = 0; i < 64 && team.load(std::memory_order_acquire); ++i)
            relax_cpu();
        if (team.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait(lock, [&] { return !team.load(std::memory_order_relaxed); });
        }
        claimed.store(false, std::memory_order_release);
    }
};
#endif

namespace {
struct Pool {
    std::atomic<int> busy{0};
    std::atomic<int> batches{0};
    std::mutex reservation;
    std::condition_variable freed;
    std::atomic<int64_t> last{0};
    const int quota = cpu_quota();
    int peak = 1, previous = 1;
    int64_t started = 0;

    int share(int limit) {
        std::lock_guard<std::mutex> lock(reservation);
        int calls = batches.fetch_add(1, std::memory_order_relaxed) + 1;
        const auto now = now_ms();
        if (calls == 1 || now - started >= idle.count()) {
            const auto gap = now - last.load(std::memory_order_relaxed);
            previous = gap < burst_ms ? peak : 1;
            started = now;
            peak = 1;
        }
        peak = std::max(peak, calls);
        return std::max(1, limit / std::max(peak, previous));
    }
#ifdef _WIN32
    PTP_POOL handle = CreateThreadpool(nullptr);
    std::mutex mutex;
    int capacity = 0;
    bool reserve(int count) {
        std::lock_guard<std::mutex> lock(mutex);
        if (count <= capacity)
            return true;
        if (!handle || !SetThreadpoolThreadMinimum(handle, count))
            return false;
        capacity = count;
        return true;
    }
    void trim() {
        std::lock_guard<std::mutex> lock(mutex);
        if (capacity && !busy.load(std::memory_order_relaxed)) {
            if (SetThreadpoolThreadMinimum(handle, 0))
                capacity = 0;
        }
    }
    ~Pool() {
        if (handle)
            CloseThreadpool(handle);
    }
#else
    const pid_t pid = getpid();
    Worker helpers[Team::batch_maximum - 1];
#endif
};

#ifdef _WIN32
Pool &pool() {
    static Pool instance;
    return instance;
}
#else
struct Owner {
    std::atomic<Pool *> current{nullptr};
    ~Owner() {
        auto p = current.load();
        if (p && p->pid == getpid())
            delete p;
    }
};
Owner owner;
Pool &pool() {
    auto p = owner.current.load(std::memory_order_acquire);
    if (!p || p->pid != getpid()) {
        auto fresh = new Pool;
        if (owner.current.compare_exchange_strong(p, fresh))
            return *fresh;
        delete fresh;
    }
    return *p;
}
#endif
}

ThreadBudget::ThreadBudget(int requested, int repeated, int jobs, bool batch) {
    if (!batch && requested == 1 && repeated == 1)
        return;
    const int maximum = batch ? Team::batch_maximum : Team::maximum;
    const char *value = std::getenv("ASTRAF0_THREADS");
    if (value) {
        const int cap = batch || jobs > 1 ? maximum : std::min(maximum, repeated);
        requested = std::clamp(std::atoi(value), 1, cap);
    }
    if (requested == 1 && (value || repeated == 1))
        return;
    const int cpus = available_cpus();
    if (cpus <= 1)
        return;
    track = true;
    auto &workers = pool();
    auto last = workers.last.load(std::memory_order_relaxed);
    const auto now = now_ms();
    warm = last && now - last < idle.count();
    if (warm && !value)
        requested = std::max(requested, repeated);
    if (requested == 1)
        return;
    const ThreadPolicy policy{cpus, workers.quota, jobs, batch, value != nullptr};
    const int limit = policy.capacity(requested);
    if (warm && now < headroom_until && policy.leave_slot(limit))
        requested = std::min(requested, limit - 1);
    if ((batch || !value) && limit > 1) {
        if (!value)
            requested = std::min(requested, workers.share(limit));
        else
            workers.batches.fetch_add(1, std::memory_order_relaxed);
        batch_limit = limit;
        batch_request = std::min(requested, limit);
    }
    if (requested > 1)
        acquire(requested, limit);
}

bool ThreadBudget::retry(size_t samples, double total) {
    if (acquire(batch_request, batch_limit))
        return true;
    const auto wait = std::chrono::microseconds(batch_wait_us(batch_request, samples, total));
    if (!wait.count())
        return false;
    auto &workers = pool();
    auto deadline = std::chrono::system_clock::now() + wait;
    std::unique_lock<std::mutex> lock(workers.reservation);
    return workers.freed.wait_until(lock, deadline,
                                    [&] { return acquire(batch_request, batch_limit); });
}

bool ThreadBudget::acquire(int requested, int limit) {
    auto &workers = pool();
    int active = workers.busy.load(std::memory_order_relaxed);
    while (active + 1 < limit) {
        int grant = std::min(requested, limit - active);
        if (batch_limit) {
            int calls = std::max(1, workers.batches.load(std::memory_order_relaxed));
            grant = std::min(grant, std::max(2, 1 + (limit - 1) / calls));
        }
        if (workers.busy.compare_exchange_weak(active, active + grant, std::memory_order_relaxed)) {
#ifdef _WIN32
            if (!workers.reserve(active + grant - 1)) {
                workers.busy.fetch_sub(grant, std::memory_order_relaxed);
                return false;
            }
#endif
            count = grant;
            return true;
        }
    }
    return false;
}

ThreadBudget::~ThreadBudget() {
    if (!track)
        return;
    if (batch_limit)
        pool().batches.fetch_sub(1, std::memory_order_relaxed);
    pool().last.store(now_ms(), std::memory_order_relaxed);
    if (count > 1) {
        auto &workers = pool();
        std::unique_lock<std::mutex> lock(workers.reservation);
        [[maybe_unused]] int active = workers.busy.fetch_sub(count, std::memory_order_relaxed);
        lock.unlock();
        workers.freed.notify_all();
#ifdef _WIN32
        if (active == count)
            workers.trim();
#endif
    }
}

void Team::launch(int n, Entry entry) {
    if (n <= 1)
        return;
    if (!finished)
        for (int i = 0; i < n - 1; ++i)
            slots[i].state.store(0, std::memory_order_relaxed);
    std::fegetenv(&environment);
#ifdef _WIN32
    start = entry;
    TP_CALLBACK_ENVIRON env;
    InitializeThreadpoolEnvironment(&env);
    SetThreadpoolCallbackPool(&env, pool().handle);
    auto callback = [](PTP_CALLBACK_INSTANCE, void *data, PTP_WORK) {
        auto &team = *static_cast<Team *>(data);
        team.start(team, team.next.fetch_add(1, std::memory_order_relaxed));
    };
    auto job = CreateThreadpoolWork(callback, this, &env);
    DestroyThreadpoolEnvironment(&env);
    if (job) {
        work = job;
        for (; count < n; ++count)
            SubmitThreadpoolWork(job);
    }
#else
#ifdef __linux__
    cpu_set_t mask{};
    bool known = sched_getaffinity(0, sizeof(mask), &mask) == 0;
#endif
    for (auto &worker : pool().helpers) {
        if (worker.claimed.load(std::memory_order_relaxed) ||
            worker.claimed.exchange(true, std::memory_order_acquire))
            continue;
        try {
#ifdef __linux__
            if (worker.thread.joinable() && (!known || !CPU_EQUAL(&mask, &worker.affinity)))
                worker.stop();
            worker.affinity = mask;
#endif
            worker.submit(*this, entry, count);
        } catch (const std::system_error &) {
            worker.claimed.store(false, std::memory_order_release);
            break;
        } catch (const std::bad_alloc &) {
            worker.claimed.store(false, std::memory_order_release);
            break;
        }
        helpers[count - 1] = &worker;
        if (++count == n)
            break;
    }
#endif
}

void Team::finish() {
    if (count > 1 && !finished) {
        task = nullptr;
        ready.signal();
        finished = true;
    }
}

Team::~Team() {
    finish();
#ifdef _WIN32
    if (work) {
        auto job = static_cast<PTP_WORK>(work);
        WaitForThreadpoolWorkCallbacks(job, FALSE);
        CloseThreadpoolWork(job);
    }
#else
    for (int i = 0; i < count - 1; i++)
        helpers[i]->release();
#endif
}

int Team::Event::wait(int seen) {
    for (int i = 0; i < 4096; ++i) {
        int round = generation.load(std::memory_order_acquire) >> 1;
        if (round != seen)
            return round;
        relax_cpu();
    }
    std::unique_lock<std::mutex> lock(mutex);
    generation.fetch_or(1, std::memory_order_acquire);
    int round;
    cv.wait(lock, [&] {
        round = generation.load(std::memory_order_acquire) >> 1;
        return round != seen;
    });
    return round;
}

void Team::Event::signal() {
    int next = (generation.load(std::memory_order_relaxed) | 1) + 1;
    if (generation.exchange(next, std::memory_order_release) & 1) {
        std::lock_guard<std::mutex> lock(mutex);
        cv.notify_all();
    }
}

bool Team::help(int index, int round) {
    auto &state = slots[index - 1].state;
    int available = 2 * round - 2;
    if (!state.compare_exchange_strong(available, 2 * round - 1, std::memory_order_relaxed))
        return true;
    if (!task)
        return false;
    run(index);
    if (state.exchange(2 * round, std::memory_order_release) < 0) {
        std::lock_guard<std::mutex> lock(mutex);
        done.notify_one();
    }
    return true;
}

void Team::worker(int index) {
    std::fesetenv(&environment);
    int seen = 0;
    do {
        seen = ready.wait(seen);
    } while (help(index, seen));
}

void Team::wait(Slot &slot, int round) {
    for (int i = 0; i < 4096; ++i) {
        if (slot.state.load(std::memory_order_acquire) == 2 * round)
            return;
        relax_cpu();
    }
    std::unique_lock<std::mutex> lock(mutex);
    int running = 2 * round - 1;
    if (slot.state.compare_exchange_strong(running, -running, std::memory_order_acquire))
        done.wait(lock, [&] { return slot.state.load(std::memory_order_acquire) == 2 * round; });
}

void Team::run(int index) const {
    const int first = index * regular + std::min(index, extra) * unit;
    if (first < length)
        task(data, first, std::min(length, first + regular + (index < extra ? unit : 0)), index);
}

void Team::submit(int n, int grain, const void *arg, Task fn) {
    const int blocks = (n + grain - 1) / grain;
    length = n;
    unit = grain;
    regular = blocks / count * grain;
    extra = blocks % count;
    data = arg;
    task = fn;
    ++generation;
    ready.signal();
    run(0);
    unsigned missed = 0;
    for (int i = 1; i < count; ++i)
        if (slots[i - 1].state.load(std::memory_order_relaxed) == 2 * generation - 2) {
            missed |= 1u << (i - 1);
            help(i, generation);
        }
    for (int i = 1; i < count; ++i)
        if (slots[i - 1].state.load(std::memory_order_acquire) != 2 * generation)
            wait(slots[i - 1], generation);
    if (missed && generation > 2) {
        unsigned consecutive = missed & late;
        late = consecutive ? consecutive : missed;
        streak = consecutive ? streak + 1 : 1;
        if (streak == 4)
            headroom_until = now_ms() + burst_ms;
    } else {
        late = 0;
    }
}
}
