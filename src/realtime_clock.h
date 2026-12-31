// Copyright (C) 2026 Weicong Zhang.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <iomanip>
#include <mutex>

namespace gold_realtime {
inline bool enabled() { const auto p=std::getenv("GOLD_INPUT_MODE"); return p && std::string(p)=="latest"; }
inline std::string root() { const auto p=std::getenv("GOLD_REALTIME_DIR"); return p?p:""; }
inline long long now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Clock {
    std::mutex mutex;
    long long start=0,deadline=0;
    double source_begin=0,source_end=0;
    bool load() {
        std::lock_guard<std::mutex> lock(mutex);
        if(start)return true;
        std::ifstream f(root()+"/clock.txt"); long long a,b;double c,d;
        if(f>>a>>b>>c>>d) { start=a;deadline=b;source_begin=c;source_end=d;return true; }
        return false;
    }
    double sourceNow() const { return source_begin+double(now()-start)/1e9; }
    bool expired() const { return deadline && now()>=deadline; }
};
inline Clock& clock() { static Clock c;return c; }
inline bool expired() { return enabled() && clock().load() && clock().expired(); }
}
