// Copyright (C) 2026 Weicong Zhang.
// Developer: Weicong Zhang <2012303830@qq.com>
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once
#include "common_lib.h"
#include "erp_camera.h"
#include <deque>
#include <fstream>
namespace odgs {
struct RgbObservation {V3D center,ray; M3D covariance;};
struct RgbTrack {int id,age;cv::Point2f pixel;std::deque<RgbObservation> past;};
class BlindRgb {
public:
  int mode=0; // 1: observe only; 2: update state.
  void open(const std::string& output);
  void process(const cv::Mat& image,ErpCamera* cam,const M3D& Rci,const V3D& Pci,
               StatesGroup& state,const std::vector<V3D>& lidar,int frame);
private:
  cv::Mat previous;
  std::vector<RgbTrack> tracks;
  int next_id=0;
  std::ofstream summary,points;
};
}
