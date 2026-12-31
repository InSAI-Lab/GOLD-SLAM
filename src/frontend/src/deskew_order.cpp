// GOLD-SLAM extensions (2026-10-24).
// Developer: Weicong Zhang <2012303830@qq.com>

/* 
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/
#include "LIVMapper.h"

#include <fstream>
#include <iomanip>
#include <cstdlib>
#include <algorithm>
#include <stdexcept>

__attribute__((visibility("default")))
bool LIVMapper::sync_packages(LidarMeasureGroup& measurement) {
  const bool ready=goldNativeSyncPackages(measurement);
  if(!ready || measurement.lio_vio_flg!=LIO)return ready;
  auto& points=measurement.pcl_proc_cur->points;
  size_t inversions=0;
  double max_backwards_ms=0.;
  const double interval_ms=(measurement.measures.back().lio_time-measurement.last_lio_update_time)*1000.;
  size_t before_window=0,after_window=0;
  double min_ms=points.empty()?0:points.front().curvature,max_ms=min_ms;
  for(const auto& point:points) {
    min_ms=std::min(min_ms,double(point.curvature));
    max_ms=std::max(max_ms,double(point.curvature));
    before_window+=point.curvature<-.001;
    after_window+=point.curvature>interval_ms+.001;
  }
  for(size_t i=1;i<points.size();++i) {
    const double backwards=points[i-1].curvature-points[i].curvature;
    if(backwards>0){++inversions;max_backwards_ms=std::max(max_backwards_ms,backwards);}
  }
  const char* enabled=std::getenv("GOLD_SORT_DESKEW");
  const bool sort=enabled && std::string(enabled)=="1";
  if(sort && inversions)
    std::stable_sort(points.begin(),points.end(),
      [](const PointType& a,const PointType& b){return a.curvature<b.curvature;});
  const char* path=std::getenv("GOLD_DESKEW_ORDER_TRACE");
  if(path) {
    static std::ofstream output(path);
    static bool header=false;
    if(!header) {
      output<<std::setprecision(17)<<"stamp,points,backwards_transitions,max_backwards_ms,sort_enabled,interval_ms,min_ms,max_ms,before_window,after_window\n";
      header=true;
    }
    output<<measurement.measures.back().lio_time<<','<<points.size()<<','
      <<inversions<<','<<max_backwards_ms<<','<<sort<<','<<interval_ms<<','<<min_ms<<','
      <<max_ms<<','<<before_window<<','<<after_window<<'\n';
  }
  return ready;
}
