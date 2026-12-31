// Copyright (C) 2026 Weicong Zhang.
// Developer: Weicong Zhang <2012303830@qq.com>
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once
#include "erp_camera.h"
#include "common_lib.h"
#include <Eigen/Eigenvalues>
#include <array>
#include <memory>
#include <vector>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <map>

// Sparse photometric update with geometry fixed during pose optimization.
// Current-image depth observations are incorporated after the pose update.
namespace odgs { namespace direct {
using StateMatrix=Eigen::Matrix<double,DIM_STATE,DIM_STATE>;
using StateVector=Eigen::Matrix<double,DIM_STATE,1>;
using PoseRow=Eigen::Matrix<double,1,6>;
using PoseCov=Eigen::Matrix<double,6,6>;
struct Host {
  std::array<cv::Mat,3> pyramid;
  M3D Rcw; V3D center; double pose_variance; int frame;
  M3D Rwi=M3D::Identity();V3D imu_position=V3D::Zero();
  PoseCov pose_cov=PoseCov::Identity()*1e-5;
};
struct Seed {
  std::shared_ptr<Host> host;
  V2D uv; V3D ray;
  double rho=.2, variance=1., parallax=0.;
  int observations=0, bad=0;
  V3D last_depth_center=V3D::Zero();
  bool has_depth_center=false;
  bool mature() const {return observations>=3 && parallax>1.5*M_PI/180. && std::sqrt(variance)<.15*rho;}
};
struct Pixel {
  V3D world, derivative_rho;
  double reference, current, variance;
  PoseRow J;
  int patch,host;
};
inline M3D hat(const V3D& x) {M3D s;s<<0,-x.z(),x.y(),x.z(),0,-x.x(),-x.y(),x.x(),0;return s;}
inline Eigen::Matrix<double,3,6> hostPointJacobian(const Host& host,const V3D& world) {
  Eigen::Matrix<double,3,6> J;
  J<<-host.Rwi*hat(host.Rwi.transpose()*(world-host.imu_position)),M3D::Identity();return J;
}
inline double inverseDepthPoseVariance(double rho,double baseline_squared,double translation_variance,double rotation_variance) {
  // rho=angular disparity / perpendicular baseline: d(rho)/db=-rho/b.
  return (rho*rho*translation_variance+rotation_variance)/std::max(.0036,baseline_squared);
}
inline StatesGroup retractDirect(const StatesGroup& state,const StateVector& dx) {
  StatesGroup out=state;out+=dx;V3D angle=dx.head<3>();double theta=angle.norm();M3D A=hat(angle);
  // StatesGroup::operator+ rounds rotations below 1e-5 to zero.
  // Retain their first-order effect for subpixel photometric optimization.
  double a=theta<1e-5?1-theta*theta/6:std::sin(theta)/theta;
  double b=theta<1e-5?.5-theta*theta/24:(1-std::cos(theta))/(theta*theta);
  out.rot_end=state.rot_end*(M3D::Identity()+a*A+b*A*A);return out;
}
inline double huber(double r) {double a=std::abs(r);return a<=2.5?.5*r*r:2.5*(a-1.25);}
inline std::array<cv::Mat,3> pyramid(const cv::Mat& im) {
  std::array<cv::Mat,3> out;out[0]=im.clone();
  for(int l=1;l<3;++l) {
    // Pad horizontally before filtering: cv::pyrDown's default reflects at the ERP seam.
    cv::Mat padded,down;cv::copyMakeBorder(out[l-1],padded,0,0,4,4,cv::BORDER_WRAP);
    cv::pyrDown(padded,down);out[l]=down(cv::Rect(2,0,out[l-1].cols/2,out[l-1].rows/2)).clone();
  }return out;
}
inline const std::array<V2D,9>& pattern() {
  static const std::array<V2D,9> p={V2D(0,0),V2D(-2,0),V2D(2,0),V2D(0,-2),V2D(0,2),V2D(-2,-2),V2D(2,2),V2D(-2,2),V2D(2,-2)};return p;
}
inline V3D point(const Seed& s,const V2D& uv,double rho,ErpCamera* cam) {
  V3D ray=cam->cam2world(uv);
  // Warp the host tangent-plane patch through the spherical camera model.
  return s.host->center+s.host->Rcw.transpose()*ray/(rho*ray.dot(s.ray));
}
inline bool projected(const V3D& world,const M3D& Rcw,const V3D& c,ErpCamera* cam,int level,V2D& uv) {
  V3D q=Rcw*(world-c);if(q.norm()<.3)return false;
  uv=cam->world2cam(q);return cam->patch(uv,3*(1<<level));
}
inline cv::Mat supportMask(cv::Size size,ErpCamera* cam,const M3D& Rcw,const V3D& center,const std::vector<V3D>& lidar) {
  // 11x11 support with horizontal wrapping.
  // Pad vertically before dilation to preserve centers just beyond a pole row.
  cv::Mat sparse=cv::Mat::zeros(size.height+10,size.width,CV_8U);
  for(const auto& p:lidar) {
    V3D q=Rcw*(p-center);if(q.norm()<.1)continue;V2D uv=cam->world2cam(q);
    int y=int(uv.y())+5;
    if(y>=0 && y<sparse.rows)sparse.at<uchar>(y,ErpCamera::wrap(int(uv.x()),size.width))=255;
  }
  cv::Mat padded,dilated;cv::copyMakeBorder(sparse,padded,0,0,5,5,cv::BORDER_WRAP);
  cv::dilate(padded,dilated,cv::Mat::ones(11,11,CV_8U));
  return dilated(cv::Rect(5,5,size.width,size.height)).clone();
}
struct Engine {
  std::vector<Seed> seeds;
  std::ofstream audit;
  int last_host=-100, last_frame=-1;
  void open(const std::string& out) {
    seeds.clear();last_host=-100;last_frame=-1;
    audit.open(out+"/direct.csv");
    audit<<"frame,seeds,mature,patches,depth_matches,created,update_m,update_deg,scale,photo_before,photo_after,accepted_update,elapsed_s,prepare_s,photometric_s,depth_filter_s,selection_s\n";
  }
  double patchCost(const Seed& s,double rho,const M3D& Rcw,const V3D& c,ErpCamera* cam,const std::array<cv::Mat,3>& im,int level) const {
    const double factor=1<<level;std::array<double,9> a,b;double ma=0,mb=0;
    int k=0;for(const auto& offset:pattern()) {
      V2D u=s.uv+factor*offset,v;V3D p=point(s,u,rho,cam);
      if(!cam->patch(u,2*(1<<level)) || !projected(p,Rcw,c,cam,level,v))return 1e6;
      a[k]=sample(s.host->pyramid[level],u.x()/factor,u.y()/factor,true);
      b[k]=sample(im[level],v.x()/factor,v.y()/factor,true);ma+=a[k];mb+=b[k];++k;
    }
    ma/=9;mb/=9;double aa=0,bb=0,ab=0;
    for(k=0;k<9;++k){aa+=(a[k]-ma)*(a[k]-ma);bb+=(b[k]-mb)*(b[k]-mb);ab+=(a[k]-ma)*(b[k]-mb);}
    if(aa<9*16 || bb<9*16)return 1e6;
    return 1.-ab/std::sqrt(aa*bb); // affine-brightness-invariant epipolar matching
  }
  bool updateDepth(Seed& s,const M3D& Rcw,const V3D& c,ErpCamera* cam,const std::array<cv::Mat,3>& im,double current_translation_variance=0,double current_rotation_variance=0) {
    V3D worldray=s.host->Rcw.transpose()*s.ray;
    V3D baseline=c-s.host->center;
    if((baseline-worldray*baseline.dot(worldray)).norm()<.06)return false;
    // Repeated, almost identical views must not create artificial depth maturity.
    if(s.has_depth_center && (c-s.last_depth_center).norm()<.03)return false;
    double lo=.02,hi=2.;
    if(s.observations) {lo=std::max(lo,s.rho-3*std::sqrt(s.variance));hi=std::min(hi,s.rho+3*std::sqrt(s.variance));}
    V2D a,b;if(!projected(point(s,s.uv,lo,cam),Rcw,c,cam,1,a) || !projected(point(s,s.uv,hi,cam),Rcw,c,cam,1,b))return false;
    double length=cam->delta(a,b).norm();if(length<2.)return false;
    int count=std::clamp(int(std::ceil(length/1.5))+1,9,96);
    std::vector<double> costs(count);int best=0;
    for(int i=0;i<count;++i){costs[i]=patchCost(s,lo+(hi-lo)*i/(count-1),Rcw,c,cam,im,1);if(costs[i]<costs[best])best=i;}
    if(best==0 || best==count-1 || costs[best]>.15){++s.bad;return false;}
    double second=1e6;for(int i=0;i<count;++i)if(std::abs(i-best)>2)second=std::min(second,costs[i]);
    if(second<costs[best]+.025){++s.bad;return false;}
    double step=(hi-lo)/(count-1),rho=lo+step*best;
    // Subpixel inverse-range search on the original ERP image, not a free 2D flow.
    for(int it=0;it<4;++it) {
      step*=.5;double mid=patchCost(s,rho,Rcw,c,cam,im,0),left=patchCost(s,rho-step,Rcw,c,cam,im,0),right=patchCost(s,rho+step,Rcw,c,cam,im,0);
      if(left<mid && left<right)rho-=step;else if(right<mid)rho+=step;
    }
    if(patchCost(s,rho,Rcw,c,cam,im,0)>.12){++s.bad;return false;}
    V3D pw=point(s,s.uv,rho,cam),q=Rcw*(pw-c);
    V3D jr=-Rcw*(pw-s.host->center)/rho;
    V2D dr=cam->jacobian(q)*jr;
    // A one-pixel floor plus historical/current pose uncertainty; do not treat
    // repeated images as independent high-precision depth measurements.
    double var=std::max(1e-8,2.25/std::max(1e-8,dr.squaredNorm()));
    double perpendicular_squared=(baseline-worldray*baseline.dot(worldray)).squaredNorm();
    var+=inverseDepthPoseVariance(rho,perpendicular_squared,
      s.host->pose_variance+current_translation_variance,
      s.host->pose_cov.topLeftCorner<3,3>().trace()/3+current_rotation_variance);
    if(s.observations && std::pow(rho-s.rho,2)>9*(s.variance+var)){++s.bad;return false;}
    if(s.observations) {
      double old=s.variance, gain=old/(old+var);
      s.rho+=gain*(rho-s.rho);s.variance=std::max(.5*var,(1-gain)*old);
    }else {s.rho=rho;s.variance=var;}
    s.parallax=std::max(s.parallax,std::acos(std::clamp(worldray.dot((pw-c).normalized()),-1.,1.)));
    ++s.observations;s.last_depth_center=c;s.has_depth_center=true;s.bad=0;return true;
  }
  std::vector<Pixel> pixels(const StatesGroup& state,const M3D& Rci,const V3D& Pci,ErpCamera* cam,const std::array<cv::Mat,3>& im,const cv::Mat& support,int level,int& patches) const {
    std::vector<Pixel> out;patches=0;double factor=1<<level;
    M3D Rcw=Rci*state.rot_end.transpose();V3D c=state.pos_end-Rcw.transpose()*Pci;
    for(const auto& s:seeds) {
      if(!s.mature())continue;V2D middle;
      if(!projected(point(s,s.uv,s.rho,cam),Rcw,c,cam,level,middle))continue;
      if(support.at<uchar>(int(middle.y()),int(middle.x())))continue;
      if(patchCost(s,s.rho,Rcw,c,cam,im,level)>.25)continue;
      std::vector<Pixel> patch;
      for(const auto& offset:pattern()) {
        V2D u=s.uv+factor*offset,v;
        if(!cam->patch(u,3*(1<<level)))break;
        V3D pw=point(s,u,s.rho,cam);if(!projected(pw,Rcw,c,cam,level,v))break;
        V3D q=Rcw*(pw-c);V2D vp=v/factor;
        double ref=sample(s.host->pyramid[level],u.x()/factor,u.y()/factor,true),cur=sample(im[level],vp.x(),vp.y(),true);
        if(ref<5 || ref>250 || cur<5 || cur>250)break;
        Eigen::RowVector2d grad;
        grad<<.5*(sample(im[level],vp.x()+1,vp.y(),true)-sample(im[level],vp.x()-1,vp.y(),true)),.5*(sample(im[level],vp.x(),vp.y()+1,true)-sample(im[level],vp.x(),vp.y()-1,true));
        Eigen::RowVector3d Jp=grad*cam->jacobian(q)/factor;
        V3D body=state.rot_end.transpose()*(pw-state.pos_end);
        PoseRow J;J<<Jp*Rci*hat(body),-Jp*Rcw;
        V3D drho=-(pw-s.host->center)/s.rho;
        double depth_j=(Jp*Rcw*drho)(0);
        PoseRow host_j=Jp*Rcw*hostPointJacobian(*s.host,pw);
        double host_variance=std::max(0.,(host_j*s.host->pose_cov*host_j.transpose())(0));
        double variance=64.+depth_j*depth_j*s.variance+host_variance;
        patch.push_back({pw,drho,ref,cur,variance,J,patches,s.host->frame});
      }
      if(patch.size()==9) {out.insert(out.end(),patch.begin(),patch.end());++patches;}
    }return out;
  }
  using Brightness=std::map<int,Eigen::Vector2d>;
  static Eigen::Vector2d brightnessSingle(const std::vector<Pixel>& px) {
    Eigen::Vector2d ab(1,0);
    for(int it=0;it<3;++it) {
      Eigen::Matrix2d H=Eigen::Matrix2d::Zero();Eigen::Vector2d b=Eigen::Vector2d::Zero();
      H(0,0)=4;H(1,1)=1./900;b(0)=4;
      for(const auto& p:px) {
        Eigen::Vector2d j(p.reference,1);double r=p.current-ab.dot(j);
        double w=std::min(1.,2.5*std::sqrt(p.variance)/std::max(1e-9,std::abs(r)))/(9*p.variance);
        H+=w*j*j.transpose();b+=w*j*p.current;
      }ab=H.ldlt().solve(b);ab[0]=std::clamp(ab[0],.5,2.);ab[1]=std::clamp(ab[1],-60.,60.);
    }return ab;
  }
  static Brightness brightness(const std::vector<Pixel>& px) {
    std::map<int,std::vector<Pixel>> groups;for(const auto& p:px)groups[p.host].push_back(p);
    Brightness out;for(const auto& g:groups)out[g.first]=brightnessSingle(g.second);return out;
  }
  static std::vector<Pixel> rejectPhotometricOutliers(const std::vector<Pixel>& px,int& patches) {
    const auto ab=brightness(px);std::map<int,double> energy;
    for(const auto& p:px) {
      const auto& exposure=ab.at(p.host);
      double residual=p.current-exposure[0]*p.reference-exposure[1];
      energy[p.patch]+=residual*residual/p.variance;
    }
    // Reject inconsistent patches before robust optimization. A Huber loss alone
    // still lets a whole wrongly matched patch accumulate biased information.
    std::vector<Pixel> out;patches=0;
    for(const auto& item:energy)if(item.second<=21.7)++patches;
    for(const auto& p:px)if(energy.at(p.patch)<=21.7)out.push_back(p);
    return out;
  }
  static void normalSingle(const std::vector<Pixel>& px,const Eigen::Vector2d& ab,StateMatrix& H,StateVector& b) {
    Eigen::Matrix<double,6,6> Hp=Eigen::Matrix<double,6,6>::Zero();Eigen::Matrix<double,6,2> Hpa=Eigen::Matrix<double,6,2>::Zero();
    Eigen::Matrix2d Ha=Eigen::Matrix2d::Zero();Ha.diagonal()<<4,1./900;
    Eigen::Matrix<double,6,1> bp=Eigen::Matrix<double,6,1>::Zero();Eigen::Vector2d ba(4*(ab[0]-1),ab[1]/900);
    for(const auto& p:px) {
      double r=p.current-ab[0]*p.reference-ab[1],n=r/std::sqrt(p.variance);
      double w=std::min(1.,2.5/std::max(1e-9,std::abs(n)))/(9*p.variance);
      Eigen::Vector2d Ja(-p.reference,-1);
      Hp+=w*p.J.transpose()*p.J;bp+=w*p.J.transpose()*r;Hpa+=w*p.J.transpose()*Ja.transpose();Ha+=w*Ja*Ja.transpose();ba+=w*Ja*r;
    }
    H.setZero();b.setZero();H.topLeftCorner<6,6>()=Hp-Hpa*Ha.ldlt().solve(Hpa.transpose());b.head<6>()=bp-Hpa*Ha.ldlt().solve(ba);
    H=.5*(H+H.transpose()).eval();
  }
  static void normal(const std::vector<Pixel>& px,const Brightness& ab,StateMatrix& H,StateVector& b) {
    H.setZero();b.setZero();std::map<int,std::vector<Pixel>> groups;
    for(const auto& p:px)groups[p.host].push_back(p);
    for(const auto& g:groups) {StateMatrix Hg;StateVector bg;normalSingle(g.second,ab.at(g.first),Hg,bg);H+=Hg;b+=bg;}
  }
  static double objective(const std::vector<Pixel>& px,const StatesGroup& state,const M3D& Rci,const V3D& Pci,ErpCamera* cam,const std::array<cv::Mat,3>& im,int level,const Brightness& brightness) {
    M3D Rcw=Rci*state.rot_end.transpose();V3D c=state.pos_end-Rcw.transpose()*Pci;double cost=0,factor=1<<level;
    for(const auto& p:px) {
      const auto& ab=brightness.at(p.host);
      V2D v;if(!projected(p.world,Rcw,c,cam,level,v)){cost+=100.;continue;}
      double cur=sample(im[level],v.x()/factor,v.y()/factor,true);
      cost+=huber((cur-ab[0]*p.reference-ab[1])/std::sqrt(p.variance))/9;
    }return cost;
  }
  void process(const cv::Mat& image,ErpCamera* cam,const M3D& Rci,const V3D& Pci,StatesGroup& state,const std::vector<V3D>& lidar,int frame,int mode,double weight,std::ofstream& summary);
};
inline Engine& engine() {static Engine e;return e;}
inline void Engine::process(const cv::Mat& image,ErpCamera* cam,const M3D& Rci,const V3D& Pci,StatesGroup& state,const std::vector<V3D>& lidar,int frame,int mode,double weight,std::ofstream& summary) {
  auto start=std::chrono::steady_clock::now();auto im=pyramid(image);
  StatesGroup prior=state,cur=state;
  M3D Rcw=Rci*state.rot_end.transpose();V3D center=state.pos_end-Rcw.transpose()*Pci;
  cv::Mat support=supportMask(image.size(),cam,Rcw,center,lidar);
  int mature=0,patches=0,matches=0,created=0;for(const auto& s:seeds)mature+=s.mature();
  auto prepared=std::chrono::steady_clock::now();
  StateMatrix P=.5*(prior.cov+prior.cov.transpose()),information;
  StateVector rhs;
  Eigen::LLT<StateMatrix> chol(P);if(chol.info()!=Eigen::Success)throw std::runtime_error("Invalid direct-update prior covariance");
  StateMatrix L=chol.matrixL(),Pinv=chol.solve(StateMatrix::Identity());
  double scale=0,before=0,after=0;bool accepted=false;
  int base_patches=0;auto base=pixels(prior,Rci,Pci,cam,im,support,0,base_patches);
  base=rejectPhotometricOutliers(base,base_patches);
  auto initial_ab=brightness(base);before=objective(base,prior,Rci,Pci,cam,im,0,initial_ab);after=before;
  if(mode==2 && weight>0 && base_patches>=12) {
    for(int level=2;level>=0;--level)for(int iteration=0;iteration<3;++iteration) {
      auto px=pixels(cur,Rci,Pci,cam,im,support,level,patches);if(patches<12)break;
      px=rejectPhotometricOutliers(px,patches);if(patches<12)break;
      auto ab=brightness(px);normal(px,ab,information,rhs);
      Eigen::SelfAdjointEigenSolver<StateMatrix> eigen(L.transpose()*information*L);
      if(eigen.info()!=Eigen::Success || eigen.eigenvalues().minCoeff()<-1e-6)break;
      scale=weight*std::min(1.,.2/std::max(1e-12,eigen.eigenvalues().maxCoeff()));
      StateMatrix post=(Pinv+scale*information).ldlt().solve(StateMatrix::Identity());
      StateVector delta=cur-prior,dx=-post*(scale*rhs+Pinv*delta);
      if(!dx.allFinite())break;
      double objective0=scale*objective(px,cur,Rci,Pci,cam,im,level,ab)+.5*delta.dot(Pinv*delta);
      bool advanced=false;
      for(int trial=0;trial<5;++trial) {
        StatesGroup candidate=retractDirect(cur,dx);StateVector change=candidate-prior;
        if(change.head<3>().norm()<2*M_PI/180. && change.segment<3>(3).norm()<.15) {
          double objective1=scale*objective(px,candidate,Rci,Pci,cam,im,level,ab)+.5*change.dot(Pinv*change);
          if(objective1<objective0) {cur=candidate;advanced=true;break;}
        }dx*=.5;
      }
      if(!advanced || dx.norm()<1e-6)break;
    }
    // Compare identical level-zero residuals, including visibility penalties.
    // The same exposure model is used on each side; geometry is still frozen.
    after=objective(base,cur,Rci,Pci,cam,im,0,initial_ab);
    StateVector dx=cur-prior;
    if(after<before && dx.norm()>1e-10 && dx.allFinite()) {
      auto px=pixels(cur,Rci,Pci,cam,im,support,0,patches);
      px=rejectPhotometricOutliers(px,patches);
      if(patches>=12) {
        normal(px,brightness(px),information,rhs);
        Eigen::SelfAdjointEigenSolver<StateMatrix> eigen(L.transpose()*information*L);
        if(eigen.info()==Eigen::Success && eigen.eigenvalues().minCoeff()>-1e-6) {
          scale=weight*std::min(1.,.2/std::max(1e-12,eigen.eigenvalues().maxCoeff()));
          StateMatrix posterior=(Pinv+scale*information).ldlt().solve(StateMatrix::Identity());
          StateMatrix reset=StateMatrix::Identity();reset.topLeftCorner<3,3>()-=.5*hat(dx.head<3>());
          posterior=(reset*posterior*reset.transpose()).eval();state=cur;state.cov=.5*(posterior+posterior.transpose());accepted=true;
        }
      }
    }
  }
  StateVector change=state-prior;
  Rcw=Rci*state.rot_end.transpose();center=state.pos_end-Rcw.transpose()*Pci;
  auto tracked=std::chrono::steady_clock::now();
  // These inverse-depth observations become available to the next pose update.
  for(auto& s:seeds)if(frame>s.host->frame && (frame-s.host->frame)%2==0)
    matches+=updateDepth(s,Rcw,center,cam,im,state.cov.block<3,3>(3,3).trace()/3,state.cov.topLeftCorner<3,3>().trace()/3);
  auto depth_done=std::chrono::steady_clock::now();
  seeds.erase(std::remove_if(seeds.begin(),seeds.end(),[&](const Seed& s){return frame-s.host->frame>60 || s.bad>6;}),seeds.end());
  if(seeds.size()<160 && frame-last_host>=5) {
    auto host=std::make_shared<Host>();host->pyramid=im;host->Rcw=Rcw;host->center=center;host->frame=frame;
    host->pose_variance=std::max(1e-5,state.cov.block<3,3>(3,3).trace()/3);
    host->Rwi=state.rot_end;host->imu_position=state.pos_end;host->pose_cov=state.cov.topLeftCorner<6,6>();
    cv::Mat allowed=cam->valid.clone();allowed.setTo(0,support);
    for(const auto& s:seeds) {V2D uv;
      if(projected(point(s,s.uv,s.rho,cam),Rcw,center,cam,0,uv))for(int wrap=-1;wrap<=1;++wrap)cv::circle(allowed,cv::Point(int(uv.x())+wrap*image.cols,int(uv.y())),12,cv::Scalar(0),-1);
    }
    // Grid-distributed intensity gradients, including edges: no corner score.
    const int cell=32;std::vector<std::pair<double,V2D>> candidates;
    for(int y=16;y<image.rows-16;y+=cell)for(int x=0;x<image.cols;x+=cell) {
      double best=64.;V2D uv(-1,-1);
      for(int dy=0;dy<cell && y+dy<image.rows-16;dy+=2)for(int dx=0;dx<cell && x+dx<image.cols;dx+=2) {
        int u=x+dx,v=y+dy;if(!allowed.at<uchar>(v,u))continue;
        double gx=sample(image,u+1,v,true)-sample(image,u-1,v,true),gy=sample(image,u,v+1,true)-sample(image,u,v-1,true);
        double score=(gx*gx+gy*gy)*std::cos(M_PI*(double(v)/image.rows-.5));
        if(score>best && cam->patch(V2D(u,v),14)){best=score;uv=V2D(u,v);}
      }if(uv.x()>=0)candidates.push_back({best,uv});
    }
    // Cycle the starting cell to retain spatial coverage under a bounded budget.
    if(!candidates.empty())std::rotate(candidates.begin(),candidates.begin()+(frame/5)%candidates.size(),candidates.end());
    for(const auto& p:candidates) {
      if(seeds.size()>=200)break;Seed s;s.host=host;s.uv=p.second;s.ray=cam->cam2world(s.uv);seeds.push_back(s);++created;
    }last_host=frame;
  }
  double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  double distance=change.segment<3>(3).norm(),angle=change.head<3>().norm()*180/M_PI;
  summary<<frame<<','<<seeds.size()<<','<<seeds.size()<<','<<mature<<','<<(accepted?patches:0)<<','<<distance<<','<<angle<<','<<scale<<','<<elapsed<<'\n';
  audit<<frame<<','<<seeds.size()<<','<<mature<<','<<base_patches<<','<<matches<<','<<created<<','<<distance<<','<<angle<<','<<scale<<','<<before<<','<<after<<','<<accepted<<','<<elapsed<<','<<std::chrono::duration<double>(prepared-start).count()<<','<<std::chrono::duration<double>(tracked-prepared).count()<<','<<std::chrono::duration<double>(depth_done-tracked).count()<<','<<std::chrono::duration<double>(std::chrono::steady_clock::now()-depth_done).count()<<'\n';last_frame=frame;
}
}} // namespace odgs::direct
