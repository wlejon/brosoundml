#include "soundml_async.h"
#include "host_class.h"
#include "object_builder.h"

#include <chrono>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace brosoundml::api {

namespace {

struct AsyncJobState {
    std::shared_ptr<HostAsyncHandle> handle;
    AsyncWorkFn work;
    std::atomic<bool> workDone{false};
    std::string error;       // written by the work thread before workDone
};

struct AsyncJob {
    std::shared_ptr<AsyncJobState> state;
    AsyncPollFn poll;
    AsyncDoneFn done;
    std::thread worker;

    ~AsyncJob() {
        if (worker.joinable()) {
            if (worker.get_id() == std::this_thread::get_id()) worker.detach();
            else worker.join();
        }
    }
};

struct Registry {
    std::mutex m;
    std::vector<std::shared_ptr<AsyncJob>> jobs;
    bool ticking = false;
};

Registry& registry() {
    static thread_local Registry r;
    return r;
}

HostClass g_asyncHandleClass;

std::shared_ptr<HostAsyncHandle>* handleOf(Value v) {
    return static_cast<std::shared_ptr<HostAsyncHandle>*>(g_asyncHandleClass.unwrap(v));
}

// Finish one job on the JS thread: join, final poll, done(). The job has
// already been removed from the registry by the caller.
void finishJob(const std::shared_ptr<AsyncJob>& job) {
    if (job->worker.joinable()) job->worker.join();
    struct FinishGuard {
        std::shared_ptr<HostAsyncHandle> h;
        ~FinishGuard() {
            if (h) h->finished.store(true, std::memory_order_release);
        }
    } guard{job->state->handle};
    if (job->poll) job->poll();
    const bool cancelled = job->state->handle->cancelled.load(std::memory_order_acquire);
    if (job->done) job->done(cancelled, job->state->error);
}

}  // namespace

void installAsyncHandleClass() {
    g_asyncHandleClass.install("AsyncHandle", 0, nullptr, [](ObjectBuilder& b) {
        b.def("cancel", 0, [](Value self, std::span<const Value>) -> Value {
            if (auto* h = handleOf(self); h && *h) {
                (*h)->cancelled.store(true, std::memory_order_release);
            }
            return ev::undefined();
        });
        // Block the JS thread until the job has delivered its callbacks.
        // For scripts that want the synchronous answer; ticks the registry
        // itself so the frame pump is not needed.
        b.def("wait", 0, [](Value self, std::span<const Value>) -> Value {
            auto* h = handleOf(self);
            if (!h || !*h) return ev::undefined();
            while (!(*h)->finished.load(std::memory_order_acquire)) {
                tickAsyncJobs();
                if ((*h)->finished.load(std::memory_order_acquire)) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            return ev::undefined();
        });
        b.accessor("finished", [](Value self, std::span<const Value>) -> Value {
            auto* h = handleOf(self);
            return ev::fromBool(h && *h && (*h)->finished.load(std::memory_order_acquire));
        });
        b.accessor("cancelled", [](Value self, std::span<const Value>) -> Value {
            auto* h = handleOf(self);
            return ev::fromBool(h && *h && (*h)->cancelled.load(std::memory_order_acquire));
        });
    }, /*global=*/false);
}

Value launchAsyncJob(AsyncWorkFn work, AsyncPollFn poll, AsyncDoneFn done) {
    if (!g_asyncHandleClass.installed()) installAsyncHandleClass();
    auto state = std::make_shared<AsyncJobState>();
    state->handle = std::make_shared<HostAsyncHandle>();
    state->work = std::move(work);

    auto job = std::make_shared<AsyncJob>();
    job->state = state;
    job->poll = std::move(poll);
    job->done = std::move(done);

    {
        std::lock_guard<std::mutex> lock(registry().m);
        registry().jobs.push_back(job);
    }

    // Capture only `state` (never `job`, which owns `std::thread`) so the
    // worker can never destroy its own `std::thread` and self-join.
    job->worker = std::thread([state] {
        try {
            if (state->work) state->work(state->handle->cancelled);
        } catch (const std::exception& e) {
            state->error = e.what();
            if (state->error.empty()) state->error = "operation failed";
        } catch (...) {
            state->error = "operation failed (unknown exception)";
        }
        state->workDone.store(true, std::memory_order_release);
    });

    auto* payload = new std::shared_ptr<HostAsyncHandle>(state->handle);
    return g_asyncHandleClass.make(payload, [](void* p) {
        delete static_cast<std::shared_ptr<HostAsyncHandle>*>(p);
    });
}

void tickAsyncJobs() {
    Registry& reg = registry();
    if (reg.ticking) return;
    struct TickGuard {
        bool& flag;
        ~TickGuard() { flag = false; }
    };
    reg.ticking = true;
    TickGuard guard{reg.ticking};

    std::vector<std::shared_ptr<AsyncJob>> snapshot;
    {
        std::lock_guard<std::mutex> lock(reg.m);
        if (reg.jobs.empty()) return;
        snapshot = reg.jobs;
    }
    for (auto& job : snapshot) {
        if (job->poll) job->poll();
        if (!job->state->workDone.load(std::memory_order_acquire)) continue;
        bool erased = false;
        {
            // Remove BEFORE done(): done() may launch a new job on this
            // model, and must never see this one still registered.
            std::lock_guard<std::mutex> lock(reg.m);
            auto& v = reg.jobs;
            for (size_t i = 0; i < v.size(); ++i) {
                if (v[i] == job) {
                    v.erase(v.begin() + static_cast<std::ptrdiff_t>(i));
                    erased = true;
                    break;
                }
            }
        }
        if (erased) finishJob(job);
    }
}

bool hasAsyncJobs() {
    std::lock_guard<std::mutex> lock(registry().m);
    return !registry().jobs.empty();
}

void shutdownAsyncJobs() {
    Registry& reg = registry();
    std::vector<std::shared_ptr<AsyncJob>> all;
    {
        std::lock_guard<std::mutex> lock(reg.m);
        all.swap(reg.jobs);
    }
    for (auto& job : all) job->state->handle->cancelled.store(true, std::memory_order_release);
    // ~AsyncJob joins, and releases the callbacks uncalled: the realm they
    // would run in is going away, and the page's engine may be gone already.
    all.clear();
}

} // namespace brosoundml::api
