// Copyright (C) 2026 Weicong Zhang.
// Developer: Weicong Zhang <2012303830@qq.com>
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once
#include <Eigen/Core>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace odgs {
// Standard deviation of a zero-mean patch brightness gain. Zero disables it.
inline double supportedGainStd() {
  static const double value=[] {
    const char* text=std::getenv("ODGS_SUPPORTED_GAIN_STD");
    if(!text || !*text) return 0.;
    char* end=nullptr; const double result=std::strtod(text,&end);
    if(end==text || *end || !std::isfinite(result) || result<0. || result>1.)
      throw std::invalid_argument("ODGS_SUPPORTED_GAIN_STD must be in [0,1]");
    return result;
  }();
  return value;
}

// R = pixel_variance I + gain_std^2 reference reference^T.
// Whiten H and residual by (R / pixel_variance)^(-1/2);
// the filter applies pixel_variance separately.
inline void whitenSupportedGainOnly(Eigen::MatrixXd& H, Eigen::VectorXd& residual,
                               int row, const Eigen::VectorXd& reference,
                               double pixel_variance, double gain_std) {
  if(gain_std==0.) return;
  if(!(pixel_variance>0.) || !std::isfinite(pixel_variance))
    throw std::invalid_argument("Photometric pixel variance must be positive");
  const int count=reference.size();
  const double norm=reference.squaredNorm();
  if(norm<1e-9) return;
  Eigen::VectorXd direction=reference/std::sqrt(norm);
  const double attenuation=1.-1./std::sqrt(1.+norm*gain_std*gain_std/pixel_variance);
  const double projected_residual=direction.dot(residual.segment(row,count));
  Eigen::RowVectorXd projected_H=direction.transpose()*H.block(row,0,count,H.cols());
  residual.segment(row,count)-=attenuation*direction*projected_residual;
  H.block(row,0,count,H.cols())-=attenuation*direction*projected_H;
}
}

namespace odgs {
inline double supportedOffsetStd() {
  static const double value=[] {
    const char* text=std::getenv("DIAG_SUPPORTED_OFFSET_STD");
    if(!text || !*text) return 0.;
    char* end=nullptr; const double v=std::strtod(text,&end);
    if(end==text || *end || !std::isfinite(v) || v<0. || v>32.)
      throw std::invalid_argument("DIAG_SUPPORTED_OFFSET_STD must be in [0,32]");
    return v;
  }();
  return value;
}
// Exact inverse-covariance weighting for R = v I + a^2 rr^T + b^2 11^T.
// First whiten gain, then whiten the transformed offset direction.
inline void whitenSupportedGain(Eigen::MatrixXd& H, Eigen::VectorXd& z,
                               int row, const Eigen::VectorXd& ref,
                               double variance, double gain_std) {
  whitenSupportedGainOnly(H,z,row,ref,variance,gain_std);
  const double offset_std=supportedOffsetStd();
  if(offset_std==0.) return;
  Eigen::VectorXd q=Eigen::VectorXd::Ones(ref.size());
  const double norm=ref.squaredNorm();
  if(gain_std!=0. && norm>=1e-9) {
    Eigen::VectorXd direction=ref/std::sqrt(norm);
    const double c=1.-1./std::sqrt(1.+norm*gain_std*gain_std/variance);
    const double sum=direction.sum();
    q-=c*direction*sum;
  }
  whitenSupportedGainOnly(H,z,row,q,variance,offset_std);
}
}
