#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cfenv>
#include <cstddef>
#include <mutex>
#include <thread>

namespace astra {

struct Worker;

struct ThreadBudget {
    ThreadBudget(int requested, int repeated, int jobs, bool batch = false);
    explicit ThreadBudget(int assigned) : count(assigned), warm(true) {}
    ~ThreadBudget();
    ThreadBudget(const ThreadBudget &) = delete;
    ThreadBudget &operator=(const ThreadBudget &) = delete;
    int count = 1;
    bool warm = false;
    bool deferred() const { return batch_request > 1 && count == 1; }
    bool retry(size_t samples, double total);

  private:
    bool acquire(int requested, int limit);
    int batch_limit = 0, batch_request = 0;
    bool track = false;
};

class Team {
  public:
    static constexpr int maximum = 32, batch_default = 64, batch_maximum = 96;
    using Entry = void (*)(Team &, int);

    void launch(int count, Entry entry);
    ~Team();
    int size() const { return count; }
    void worker(int index);
    void finish();

    template <class F> static void once(int n, const F &fn) {
        if (n == 1) {
            fn(0);
            return;
        }
        Team team;
        team.finished = true;
        team.data = &fn;
        team.task = [](const void *p, int i) { (*static_cast<const F *>(p))(i); };
        team.launch(n, [](Team &t, int i) {
            std::fesetenv(&t.environment);
            t.task(t.data, i);
        });
        fn(0);
    }

    template <class F> void ranges(int n, int grain, const F &fn) {
        if (count == 1 || n <= grain) {
            invoke(fn, 0, n, 0);
            return;
        }
        const int blocks = (n + grain - 1) / grain;
        auto slice = [&](int i) {
            int first = (blocks * i / count) * grain;
            int last = std::min(n, (blocks * (i + 1) / count) * grain);
            if (first < last)
                invoke(fn, first, last, i);
        };
        submit(&slice,
               [](const void *data, int i) { (*static_cast<const decltype(slice) *>(data))(i); });
    }

  private:
    template <class F>
    [[gnu::noinline]] static void invoke(const F &fn, int first, int last, int worker) {
        fn(first, last, worker);
    }

    using Task = void (*)(const void *, int);
    void submit(const void *data, Task task);
    int count = 1;
    bool finished = false;
    std::fenv_t environment;
#ifdef _WIN32
    void *work = nullptr;
    Entry start;
    std::atomic<int> next{1};
#else
    Worker *helpers[batch_maximum - 1];
#endif
    struct alignas(64) Event {
        std::atomic<int> generation{0};
        std::mutex mutex;
        std::condition_variable cv;
        void signal();
        void wait(int seen);
    };
    Event ready, done;
    int generation = 0;
    unsigned late = 0;
    int streak = 0;
    Task task = nullptr;
    const void *data = nullptr;
    alignas(64) std::atomic<int> remaining{0};
    static_assert(maximum <= 32);
    std::atomic<unsigned> unclaimed{0};
    unsigned mask() const { return (1u << (count - 1)) - 1; }
    bool help(int index);
};
}
