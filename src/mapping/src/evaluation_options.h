// Copyright (C) 2026 Weicong Zhang.
// Developer: Weicong Zhang <2012303830@qq.com>
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstdlib>
#include <string>

namespace gold_evaluation {
inline bool flag(const char* name) {
    const char* value=std::getenv(name);
    return value && std::string(value)=="1";
}
struct Options {
    bool psnr=flag("GOLD_EVAL_PSNR"), ssim=flag("GOLD_EVAL_SSIM");
    bool lpips=flag("GOLD_EVAL_LPIPS"), depth=flag("GOLD_EVAL_DEPTH_L1");
    bool online=flag("GOLD_EVAL_ONLINE_MAP");
    int stride=std::getenv("GOLD_EVAL_STRIDE")?std::stoi(std::getenv("GOLD_EVAL_STRIDE")):1;
    bool enabled() const {return psnr || ssim || lpips || depth;}
    bool rgb() const {return psnr || ssim || lpips;}
};
}
