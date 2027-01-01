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
// The warped reference is constant over the IEKF iterations at a pyramid
// level. Cache only the two directions, never a residual or Jacobian.
struct BrightnessPrior {
  struct Axis {
    Eigen::VectorXd direction;
    double factor=0.;
    void prepare(const Eigen::VectorXd& ref,double variance,double sigma) {
      if(sigma==0.) return;
      if(!(variance>0.) || !std::isfinite(variance))
        throw std::invalid_argument("Photometric pixel variance must be positive");
      double norm=ref.squaredNorm();
      if(norm<1e-9) return;
      direction=ref/std::sqrt(norm);
      factor=1.-1./std::sqrt(1.+norm*sigma*sigma/variance);
    }
    void apply(Eigen::MatrixXd& H,Eigen::VectorXd& z,int row) const {
      if(!direction.size()) return;
      const int n=direction.size();
      const double projected=direction.dot(z.segment(row,n));
      Eigen::Matrix<double,1,7> jac=direction.transpose()*H.middleRows(row,n);
      z.segment(row,n)-=factor*direction*projected;
      H.middleRows(row,n)-=factor*direction*jac;
    }
  };
  Axis gain,offset;
  bool ready=false;
  void prepare(const Eigen::VectorXd& ref,double variance,double gain_std) {
    gain.prepare(ref,variance,gain_std);
    double offset_std=supportedOffsetStd();
    if(offset_std) {
      Eigen::VectorXd q=Eigen::VectorXd::Ones(ref.size());
      if(gain.direction.size()) q-=gain.factor*gain.direction*gain.direction.sum();
      offset.prepare(q,variance,offset_std);
    }
    ready=true;
  }
  void apply(Eigen::MatrixXd& H,Eigen::VectorXd& z,int row) const {
    gain.apply(H,z,row);
    offset.apply(H,z,row);
  }
};
} // namespace odgs
