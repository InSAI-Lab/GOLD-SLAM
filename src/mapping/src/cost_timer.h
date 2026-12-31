// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>

inline long long costNow() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void costEvent(const char* category, long long begin, long long end,
                      unsigned long long stamp=0) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    static std::ofstream file(std::string(std::getenv("COST_OUTPUT"))+"/mapping_events.csv");
    static bool header=false;
    if (!header) { file<<"category,start_ns,end_ns,stamp_ns\n"; header=true; }
    file<<category<<','<<begin<<','<<end<<','<<stamp<<std::endl;
}
struct CostTimer {
    const char* category; long long begin; unsigned long long stamp;
    CostTimer(const char* name, unsigned long long timestamp=0)
        : category(name), begin(costNow()), stamp(timestamp) {}
    ~CostTimer() { costEvent(category,begin,costNow(),stamp); }
};
