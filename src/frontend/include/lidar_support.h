// Copyright (C) 2026 Weicong Zhang.
// Developer: Weicong Zhang <2012303830@qq.com>
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once
#include "blind_rgb.h"
namespace odgs {
// Project LiDAR support using patch eligibility, integer pixel coordinates,
// vertical clipping and horizontal wrapping.
inline cv::Mat featureSupportMask(cv::Size size, ErpCamera* cam, const M3D& Rcw,
                                  const V3D& center, const std::vector<V3D>& lidar) {
  cv::Mat sparse=cv::Mat::zeros(size,CV_8U);
  for(const auto& p:lidar) {
    V2D uv=cam->world2cam(V3D(Rcw*(p-center)));
    if(cam->patch(uv,1))sparse.at<uchar>(int(uv.y()),ErpCamera::wrap(int(uv.x()),size.width))=255;
  }
  cv::Mat padded,dilated;
  cv::copyMakeBorder(sparse,padded,0,0,5,5,cv::BORDER_WRAP);
  cv::dilate(padded,dilated,cv::Mat::ones(11,11,CV_8U),cv::Point(-1,-1),1,cv::BORDER_CONSTANT,cv::Scalar(0));
  return dilated(cv::Rect(5,0,size.width,size.height)).clone();
}
}
