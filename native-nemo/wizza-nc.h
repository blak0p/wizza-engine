#pragma once
#include <mutex>
#include <cstdio>
#include <cstdlib>
namespace wizza_nc {
struct pending {
    const void * owner;
    int block;
    void * data;
    void (*invoke)(void *);
};
inline thread_local pending * active = nullptr;
// Graph builders run synchronously. Never retain pointers beyond one graph node.
template<class F> struct defer {
    pending item;
    pending * prev;
    defer(const void * owner, int block, F & work)
        : item{owner, block, &work, [](void * p) { (*static_cast<F *>(p))(); }}, prev(active) { active = &item; }
    defer(const defer &) = delete;
    ~defer() { active = prev; }
};
inline bool prefetch(const void * owner, int layer) {
    const auto * p = active;
    if (!p || p->owner != owner || p->block != layer) return false;
    static const bool enabled = [] {
        const char * flag = std::getenv("WIZZA_NC_PREFETCH");
        if (!flag || flag[0] != '1') return false;
        fprintf(stderr, "[wizza-nc] exact CUDA prefetch before latent projection\n");
        return true;
    }();
    return enabled;
}
inline void after_lookup(const void * owner, int layer) {
    auto * p = active;
    if (p && p->owner == owner && p->block == layer) {
        active = nullptr;
        p->invoke(p->data);
    }
}
}
