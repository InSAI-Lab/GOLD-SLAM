// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once
#include <cstdlib>

// Count received mapping frames, not optimization iterations or keyframes.
inline bool saveDiagnosticImages(int frame_index)
{
    return std::getenv("GOLD_OUTPUT_DIAGNOSTICS") && frame_index >= 0 && (frame_index + 1) % 100 == 0;
}
