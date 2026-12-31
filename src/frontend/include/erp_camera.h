// Copyright (C) 2026 Weicong Zhang.
// Developer: Weicong Zhang <2012303830@qq.com>
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once
#include <vikit/abstract_camera.h>
#include <opencv2/opencv.hpp>
#include <cmath>
#include <stdexcept>

namespace odgs {
class ErpCamera final : public vk::AbstractCamera {
public:
  cv::Mat valid, integral;
  ErpCamera(int w, int h, const std::string& mask) : AbstractCamera(w,h,1.) {
    valid=mask.empty()?cv::Mat(h,w,CV_8U,cv::Scalar(255)):cv::imread(mask,cv::IMREAD_GRAYSCALE);
    if(valid.empty() || valid.cols!=w || valid.rows!=h) throw std::runtime_error("ERP mask size mismatch");
    cv::Mat invalid, padded;
    cv::compare(valid,0,invalid,cv::CMP_EQ); invalid/=255;
    cv::copyMakeBorder(invalid,padded,0,0,w,w,cv::BORDER_WRAP);
    cv::integral(padded,integral,CV_32S);
  }
  static int wrap(int x,int w) {return (x%w+w)%w;}
  double wrapU(double u) const {return u-width_*std::floor(u/width_);}
  Eigen::Vector3d cam2world(const double& u,const double& v) const override {
    double a=2*M_PI*u/width_-M_PI,b=M_PI*(v/height_-.5);
    return {std::cos(b)*std::sin(a),std::sin(b),std::cos(b)*std::cos(a)};
  }
  Eigen::Vector3d cam2world(const Eigen::Vector2d& p) const override {return cam2world(p.x(),p.y());}
  Eigen::Vector2d world2cam(const Eigen::Vector3d& p) const override {
    return {wrapU(width_*(std::atan2(p.x(),p.z())/(2*M_PI)+.5)),
      height_*(std::atan2(p.y(),std::hypot(p.x(),p.z()))/M_PI+.5)};
  }
  Eigen::Vector2d world2cam(const Eigen::Vector2d& p) const override {return world2cam(Eigen::Vector3d(p.x(),p.y(),1.));}
  double fx() const override {return width_/(2*M_PI);} double fy() const override {return height_/M_PI;}
  double cx() const override {return width_/2.;} double cy() const override {return height_/2.;}
  double errorMultiplier() const override {return fx();} double errorMultiplier2() const override {return fx();}
  Eigen::Matrix<double,2,3> jacobian(const Eigen::Vector3d& p) const {
    double x=p.x(),y=p.y(),z=p.z(),s=x*x+z*z,r=std::sqrt(s),d=s+y*y;
    Eigen::Matrix<double,2,3> j;
    j<<fx()*z/s,0,-fx()*x/s,-fy()*x*y/(d*r),fy()*r/d,-fy()*z*y/(d*r);
    return j;
  }
  Eigen::Vector2d delta(Eigen::Vector2d a,const Eigen::Vector2d& b) const {
    a-=b; a.x()-=width_*std::round(a.x()/width_); return a;
  }
  bool patch(const Eigen::Vector2d& p,int margin) const {
    if(!p.allFinite() || margin>=width_/2 || p.y()<margin || p.y()>=height_-margin-1) return false;
    int u=int(wrapU(p.x()))+width_,v=int(p.y());
    int l=u-margin,r=u+margin+2,t=v-margin,b=v+margin+2;
    return integral.at<int>(b,r)-integral.at<int>(b,l)-integral.at<int>(t,r)+integral.at<int>(t,l)==0;
  }
};
inline float pixel(const cv::Mat& im,int u,int v,bool erp) {
  if(v<0 || v>=im.rows) return 0;
  if(erp) u=ErpCamera::wrap(u,im.cols);
  if(u<0 || u>=im.cols) return 0;
  return im.at<unsigned char>(v,u);
}
inline float sample(const cv::Mat& im,double u,double v,bool erp) {
  int x=std::floor(u),y=std::floor(v);double a=u-x,b=v-y;
  return (1-b)*((1-a)*pixel(im,x,y,erp)+a*pixel(im,x+1,y,erp))+
    b*((1-a)*pixel(im,x,y+1,erp)+a*pixel(im,x+1,y+1,erp));
}
}
