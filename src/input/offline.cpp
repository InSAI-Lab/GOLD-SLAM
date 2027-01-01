// Copyright (C) 2026 Weicong Zhang.
// Developer: Weicong Zhang <2012303830@qq.com>
// SPDX-License-Identifier: GPL-2.0-or-later

#include "LIVMapper.h"
#include "gs_bridge.h"
#include "gs_stream.h"
#include <rosbag/bag.h>
#include <rosbag/view.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <map>
#include <sys/resource.h>
#include <thread>
#include <filesystem>
#include "../realtime_clock.h"

namespace {
Eigen::Vector3d body_origin,body_axis;
double body_radius=0,body_height=0;

struct Sensor {
  std::string topic;
  Eigen::Matrix3d rotation;
  Eigen::Vector3d translation;
};
struct Point {
  Eigen::Vector3d xyz;
  double offset;
  float intensity;
  uint16_t ring;
};
struct Scan {
  ros::Time stamp;
  std::vector<Point> points;
};
struct Event {
  std::shared_ptr<const rosbag::MessageInstance> message;
  double time;
  int sensor;  // -1: IMU, -2: image.
};

template<typename T> T read(const uint8_t* p) {
  T value;
  std::memcpy(&value, p, sizeof(T));
  return value;
}
double fieldValue(const uint8_t* p, const sensor_msgs::PointField& f) {
  p += f.offset;
  switch (f.datatype) {
    case sensor_msgs::PointField::UINT8: return read<uint8_t>(p);
    case sensor_msgs::PointField::UINT16: return read<uint16_t>(p);
    case sensor_msgs::PointField::UINT32: return read<uint32_t>(p);
    case sensor_msgs::PointField::FLOAT32: return read<float>(p);
    case sensor_msgs::PointField::FLOAT64: return read<double>(p);
    default: throw std::runtime_error("Unsupported point field datatype");
  }
}
Scan decodeScan(const rosbag::MessageInstance& message) {
  Scan scan;
  if (message.isType<livox_ros_driver::CustomMsg>()) {
    auto m = message.instantiate<livox_ros_driver::CustomMsg>();
    scan.stamp = m->header.stamp;
    for (const auto& p : m->points)
      scan.points.push_back({Eigen::Vector3d(p.x,p.y,p.z), p.offset_time*1e-9,
                             float(p.reflectivity), p.line});
  } else {
    auto m = message.instantiate<sensor_msgs::PointCloud2>();
    if (!m || m->is_bigendian) throw std::runtime_error("Expected little-endian PointCloud2");
    scan.stamp = m->header.stamp;
    std::map<std::string, sensor_msgs::PointField> fields;
    for (const auto& f : m->fields) fields[f.name] = f;
    const bool relative = fields.count("time");
    const auto& time = fields.at(relative ? "time" : "timestamp");
    for (uint32_t r=0; r<m->height; ++r) for (uint32_t c=0; c<m->width; ++c) {
      const uint8_t* p = m->data.data() + r*m->row_step + c*m->point_step;
      double offset = fieldValue(p,time);
      if (!relative) offset -= scan.stamp.toSec();
      scan.points.push_back({Eigen::Vector3d(fieldValue(p,fields.at("x")),
          fieldValue(p,fields.at("y")),fieldValue(p,fields.at("z"))), offset,
          float(fieldValue(p,fields.at("intensity"))), uint16_t(fieldValue(p,fields.at("ring")))});
    }
  }
  if (scan.points.empty()) throw std::runtime_error("Empty input scan");
  for (const auto& p : scan.points)
    if (!p.xyz.allFinite() || !std::isfinite(p.offset) || p.offset < -.003 || p.offset > .21)
      throw std::runtime_error("Invalid coordinates or per-point time units");
  std::stable_sort(scan.points.begin(),scan.points.end(),[](const Point& a,const Point& b){return a.offset<b.offset;});
  double origin = scan.points.front().offset;
  scan.stamp += ros::Duration(origin);
  for (auto& p : scan.points) p.offset -= origin;
  return scan;
}

sensor_msgs::PointCloud2::Ptr encodeScan(const Scan& scan, const Sensor& sensor) {
  pcl::PointCloud<xt32_ros::Point> cloud;
  cloud.reserve(scan.points.size());
  for (const auto& p : scan.points) {
    Eigen::Vector3d xyz = sensor.rotation*p.xyz + sensor.translation;
    if(body_radius>0) {
      auto delta=xyz-body_origin;double axial=delta.dot(body_axis);
      if(axial>=0 && axial<=body_height && (delta-axial*body_axis).norm()<=body_radius) continue;
    }
    xt32_ros::Point q{};
    q.x=xyz.x(); q.y=xyz.y(); q.z=xyz.z(); q.intensity=p.intensity;
    q.timestamp=p.offset; q.ring=p.ring;
    cloud.push_back(q);
  }
  sensor_msgs::PointCloud2::Ptr result(new sensor_msgs::PointCloud2());
  pcl::toROSMsg(cloud,*result);
  result->header.stamp=scan.stamp;
  result->header.frame_id="primary_lidar";
  return result;
}
void savePose(std::ostream& stream, const LIVMapper& mapper) {
  Eigen::Quaterniond q(mapper._state.rot_end);
  if (!mapper._state.pos_end.allFinite() || !q.coeffs().allFinite() ||
      (mapper._state.rot_end.transpose()*mapper._state.rot_end-Eigen::Matrix3d::Identity()).norm()>1e-5)
    throw std::runtime_error("Invalid estimator pose");
  stream << std::fixed << std::setprecision(9) << mapper.LidarMeasures.last_lio_update_time << ' '
         << mapper._state.pos_end.transpose() << ' ' << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w() << std::endl;
}
}

int main(int argc,char** argv) {
  ros::init(argc,argv,"laserMapping");
  ros::NodeHandle nh, priv("~");
  cv::setNumThreads(1);
  std::string bag_path, output;
  priv.getParam("bag",bag_path); priv.getParam("output",output);
  double duration=-1.; priv.param("duration",duration,-1.);
  std::vector<std::string> topics;
  priv.getParam("lidar_topics",topics);
  std::vector<Sensor> sensors;
  for (size_t i=0;i<topics.size();++i) {
    std::vector<double> transform;
    priv.getParam("primary_from_lidar"+std::to_string(i),transform);
    if(transform.size()!=16) throw std::runtime_error("Missing calibrated LiDAR transform");
    Eigen::Matrix4d t=Eigen::Map<Eigen::Matrix<double,4,4,Eigen::RowMajor>>(transform.data());
    sensors.push_back({topics[i],t.topLeftCorner<3,3>(),t.topRightCorner<3,1>()});
  }
  if(priv.hasParam("body_filter")) {
    std::vector<double> o,a;priv.getParam("body_filter/origin_lidar",o);priv.getParam("body_filter/axis_lidar",a);
    body_origin=Eigen::Map<Eigen::Vector3d>(o.data());body_axis=Eigen::Map<Eigen::Vector3d>(a.data());
    priv.getParam("body_filter/radius_m",body_radius);priv.getParam("body_filter/height_m",body_height);
  }
  LIVMapper mapper(nh);
  image_transport::ImageTransport it(nh);
  mapper.initializeSubscribersAndPublishers(nh,it);
  // Feed synchronized sensor events directly into the estimator callbacks.
  mapper.sub_pcl.shutdown(); mapper.sub_imu.shutdown(); mapper.sub_img.shutdown();
  mapper.imu_prop_timer.stop();
  rosbag::Bag bag(bag_path,rosbag::bagmode::Read);
  rosbag::View view(bag);
  std::vector<Event> events;
  double max_span=0., begin=std::numeric_limits<double>::infinity();
  std::map<std::string,size_t> counts, points;
  auto wall_start=std::chrono::steady_clock::now();
  for (const auto& message : view) {
    int sensor=-3;
    double stamp=0.;
    auto found=std::find(topics.begin(),topics.end(),message.getTopic());
    if (found!=topics.end()) {
      sensor=std::distance(topics.begin(),found);
      stamp=message.isType<livox_ros_driver::CustomMsg>() ? message.instantiate<livox_ros_driver::CustomMsg>()->header.stamp.toSec() : message.instantiate<sensor_msgs::PointCloud2>()->header.stamp.toSec();
      max_span=.22; // decodeScan accepts point offsets up to 0.21 s.
    } else if(message.getTopic()==mapper.imu_topic) {
      sensor=-1; stamp=message.instantiate<sensor_msgs::Imu>()->header.stamp.toSec();
    } else if(message.getTopic()==mapper.img_topic) {
      sensor=-2; stamp=message.instantiate<sensor_msgs::Image>()->header.stamp.toSec();
    }
    if (sensor==-3) continue;
    begin=std::min(begin,stamp);
    double arrival=stamp;
    if(gold_realtime::enabled() && sensor>=0) { auto scan=decodeScan(message);arrival=scan.stamp.toSec()+scan.points.back().offset; }
    events.push_back({std::make_shared<rosbag::MessageInstance>(message),arrival,sensor});
    counts[message.getTopic()]++;
  }
  // Deliver images after the overlapping LiDAR and IMU data are available;
  // retain the original measurement timestamps.
  for(auto& e:events) if(!gold_realtime::enabled() && e.sensor==-2) e.time += max_span+.001;
  std::stable_sort(events.begin(),events.end(),[](const Event& a,const Event& b){return a.time<b.time;});
  std::ofstream trajectory(output+"/trajectory.txt"), vio_trajectory(output+"/trajectory_post_vio.txt");
  std::ofstream audit(output+"/delivery.txt");
  std::ofstream timing(output+"/timing.csv");
  timing<<"stamp_s,lio_s,vio_s,visual_points,back_hemisphere_points,pending_images,pending_lidar,pending_imu,realtime_backlog_s\n";
  std::string dap_root;priv.param<std::string>("dap_root",dap_root,"");
  if(!dap_root.empty() && !mapper.dense_map_en)throw std::runtime_error("DAP support requires undownsampled deskewed LiDAR");
  int dap_stride=1;priv.param("dap_stride",dap_stride,1);
  int dap_phase=0;priv.param("dap_phase",dap_phase,0);
  if(dap_stride<=0 || dap_phase<0 || dap_phase>=dap_stride)throw std::runtime_error("Invalid DAP frame schedule");
  mapper.vio_manager->dap_enabled=!dap_root.empty();
  priv.param("exposure_mode",mapper.vio_manager->exposure_mode,0);
  priv.param("rgb_mode",mapper.vio_manager->blind_rgb.mode,0);
  if(mapper.vio_manager->exposure_mode==1)mapper.vio_manager->exposure_estimate_en=false;
  mapper.vio_manager->blind_rgb.open(output);

  priv.param("dap_correlation_mode",mapper.vio_manager->dap_correlation_mode,0);
  priv.param("dap_shared_sigma",mapper.vio_manager->dap_shared_sigma,.2);
  if(mapper.vio_manager->dap_correlation_mode<0 || mapper.vio_manager->dap_correlation_mode>2 || mapper.vio_manager->dap_shared_sigma<0)
    throw std::runtime_error("Invalid DAP correlation configuration");
  const bool diagnostics=std::getenv("GOLD_OUTPUT_DIAGNOSTICS");
  if(diagnostics)mapper.vio_manager->feature_audit.open(output+"/features.csv");
  mapper.vio_manager->feature_audit<<"frame,id,dap,u,v,depth,streak,observations,age,rms,weight,pose_before,pose_after,valid,birth,region\n";
  if(diagnostics)mapper.vio_manager->dap_correlation_audit.open(output+"/correlation.csv");
  mapper.vio_manager->dap_correlation_audit<<"frame,level,iteration,groups,dap_pose_before,dap_pose_after,lidar_pose,residual_before,residual_after,shared_norm\n";
  priv.param("dap_weight_cap",mapper.vio_manager->dap_weight_cap,.1);
  if(mapper.vio_manager->dap_enabled && (!mapper.vio_manager->erp || mapper.vio_manager->inverse_composition_en))throw std::runtime_error("DAP requires ERP forward photometric update");
  std::ofstream dap_audit(output+"/dap.csv");dap_audit<<"stamp_s,added,matches,mean_weight,information_fraction,scale,log_depth_scatter\n";
  bool export_gs=false;priv.param("export_gs",export_gs,false);
  bool stream_gs=false;priv.param("stream_gs",stream_gs,false);
  if(stream_gs && export_gs)throw std::runtime_error("Select a single GS transport mode");
  // Keep the estimator running during warmup, but start the map, its
  // camera trajectory and the keyframe counter on the same observation.
  int warmup=0;
  priv.param("mapping_warmup_frames",warmup,0);
  if(warmup<0 || (warmup && (gold_realtime::enabled() || !(stream_gs || export_gs))))
    throw std::runtime_error("Mapping warmup requires sequential mapping and a nonnegative frame count");
  int remaining_warmup=warmup;
  int stream_window=20;double startup_timeout=180,progress_timeout=300;
  priv.param("stream_window",stream_window,20);priv.param("startup_timeout",startup_timeout,180.);priv.param("progress_timeout",progress_timeout,300.);
  if(stream_window<=0)throw std::runtime_error("Invalid stream window");
  GsStream stream;if(stream_gs)stream.init(stream_window,startup_timeout,progress_timeout,output);
  rosbag::Bag gsbag;if(export_gs) {gsbag.open(output+"/gs_input.bag",rosbag::bagmode::Write);gsbag.setCompression(rosbag::compression::LZ4);}
  PointCloudXYZI bridge_cloud;
  std::map<double,ros::Time> image_stamps;
  std::map<double,std::pair<uint64_t,size_t>> dap_stamps;size_t image_index=0;
  size_t peak_images=0,peak_lidar=0,peak_imu=0;
  double lio_seconds=0,backlog=0,previous_stamp=-1,cycle_cpu=0;
  auto cycle_start=std::chrono::steady_clock::now();
  audit << std::setprecision(17) << "max_scan_span_s " << max_span << '\n';
  for(const auto& c:counts) audit << "input " << c.first << ' ' << c.second << ' ' << points[c.first] << '\n';
  auto processing_start=std::chrono::steady_clock::now();
  size_t lio_updates=0,vio_updates=0;
  std::map<std::string,size_t> delivered;
  double first_image=std::numeric_limits<double>::infinity(),last_image=-1;
  for(const auto& e:events)if(e.sensor==-2){first_image=std::min(first_image,e.time);last_image=std::max(last_image,e.time);}
  long long last_candidate_bucket=-1;size_t candidate_count=0,dropped_images=0,dropped_scans=0;
  std::ofstream realtime_poses;
  if(gold_realtime::enabled()) {
    realtime_poses.open(output+"/realtime_poses.csv");realtime_poses<<"stamp_s,completed_ns,latency_s\n";
    std::ofstream ready(gold_realtime::root()+"/frontend_ready.txt");
    ready<<std::setprecision(17)<<begin<<' '<<first_image<<' '<<last_image<<'\n';ready.close();
    while(ros::ok() && !gold_realtime::clock().load())std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  auto deliverEvent=[&](const Event& e) {
      if(e.sensor>=0) {
        if(mapper.p_pre->lidar_type == AVIA) {
          const auto& sensor = sensors[e.sensor];
          if(!e.message->isType<livox_ros_driver::CustomMsg>() ||
              !sensor.rotation.isApprox(Eigen::Matrix3d::Identity()) || !sensor.translation.isZero())
            throw std::runtime_error("Native Livox input requires the original calibrated sensor frame");
          mapper.livox_pcl_cbk(e.message->instantiate<livox_ros_driver::CustomMsg>());
        } else mapper.standard_pcl_cbk(encodeScan(decodeScan(*e.message),sensors[e.sensor]));
      }
      else if(e.sensor==-1) mapper.imu_cbk(e.message->instantiate<sensor_msgs::Imu>());
      else {auto msg=e.message->instantiate<sensor_msgs::Image>();mapper.img_cbk(msg);dap_stamps[msg->header.stamp.toSec()+mapper.img_time_offset]={msg->header.stamp.toNSec(),image_index++};if(export_gs || stream_gs || gold_realtime::enabled())image_stamps[msg->header.stamp.toSec()+mapper.img_time_offset]=msg->header.stamp;}
      peak_images=std::max(peak_images,mapper.img_buffer.size());peak_lidar=std::max(peak_lidar,mapper.lid_raw_data_buffer.size());peak_imu=std::max(peak_imu,mapper.imu_buffer.size());
      if(!gold_realtime::enabled() && (peak_images>32 || mapper.lid_raw_data_buffer.size()>256 || mapper.imu_buffer.size()>10000)) throw std::runtime_error("Input synchronization stalled; bounded queue limit exceeded");
      delivered[e.message->getTopic()]++;
  };
  auto processAvailable=[&]() {
      for(;;) {
        if(gold_realtime::expired()) break;
        auto images_before=mapper.img_buffer.size();
        if(!mapper.sync_packages(mapper.LidarMeasures)) {
          if(mapper.img_buffer.size()<images_before) continue;
          break;
        }
        auto step_start=std::chrono::steady_clock::now();
        mapper.handleFirstFrame();
        mapper.processImu();
        if(mapper.LidarMeasures.lio_vio_flg==VIO) {
          const auto entry=dap_stamps.at(mapper.LidarMeasures.measures.back().vio_time-mapper.exposure_time_init);
          mapper.vio_manager->dap_enabled=!dap_root.empty() && entry.second % dap_stride==dap_phase;
          mapper.vio_manager->dap_file=dap_root+"/"+std::to_string(entry.first)+".png";
          if(mapper.vio_manager->dap_enabled || mapper.vio_manager->blind_rgb.mode) {
            mapper.vio_manager->dap_lidar_world.clear();
            for(const auto& p:mapper.pcl_w_wait_pub->points)mapper.vio_manager->dap_lidar_world.emplace_back(p.x,p.y,p.z);
          }
          mapper.vio_manager->dap_added=0;mapper.vio_manager->dap_matches=0;
          mapper.vio_manager->dap_weight_mean=0;mapper.vio_manager->dap_info_fraction=0;
          mapper.vio_manager->dap_scale=0;mapper.vio_manager->dap_scatter=0;
          dap_stamps.erase(dap_stamps.begin(),dap_stamps.upper_bound(mapper.LidarMeasures.measures.back().vio_time-mapper.exposure_time_init));
        }
        mapper.stateEstimationAndMapping();
        if(gold_realtime::expired())break;
        double step_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-step_start).count();
        if(mapper.LidarMeasures.lio_vio_flg==LIO) {lio_seconds=step_seconds;if(export_gs || stream_gs)bridge_cloud=*mapper.feats_undistort;}
        if(!mapper.p_imu->imu_need_init) {
          if(mapper.LidarMeasures.lio_vio_flg==LIO && !mapper.feats_undistort->empty()) {savePose(trajectory,mapper);++lio_updates;}
          if(mapper.LidarMeasures.lio_vio_flg==VIO && lio_updates>0) {
            if(remaining_warmup>0) {
              --remaining_warmup;
              image_stamps.erase(image_stamps.begin(),image_stamps.upper_bound(mapper.LidarMeasures.last_lio_update_time));
              cycle_start=std::chrono::steady_clock::now();
              continue;
            }
            savePose(vio_trajectory,mapper);++vio_updates;
            const auto* dv=mapper.vio_manager.get();
            dap_audit<<std::setprecision(16)<<mapper.LidarMeasures.last_lio_update_time<<','<<dv->dap_added<<','<<dv->dap_matches<<','<<dv->dap_weight_mean<<','<<dv->dap_info_fraction<<','<<dv->dap_scale<<','<<dv->dap_scatter<<std::endl;
            double now=mapper.LidarMeasures.last_lio_update_time;
            double cpu=std::chrono::duration<double>(std::chrono::steady_clock::now()-cycle_start).count();
            backlog=previous_stamp<0?0:std::max(0.,backlog+cpu-(now-previous_stamp));previous_stamp=now;
            size_t back_points=0;
            for(auto* point:mapper.vio_manager->visual_submap->voxel_points) if(mapper.vio_manager->new_frame_->w2f(point->pos_).z()<0)++back_points;
            if(diagnostics && (vio_updates==10 || vio_updates%100==0))cv::imwrite(output+"/tracks_"+std::to_string(vio_updates)+".jpg",mapper.vio_manager->img_cp);
            timing<<std::setprecision(12)<<now<<','<<lio_seconds<<','<<step_seconds<<','<<mapper.vio_manager->total_points<<','<<back_points<<','<<mapper.img_buffer.size()<<','<<mapper.lid_raw_data_buffer.size()<<','<<mapper.imu_buffer.size()<<','<<backlog<<std::endl;
            if(export_gs) {exportGsFrame(gsbag,mapper,bridge_cloud,image_stamps.at(now));image_stamps.erase(image_stamps.begin(),image_stamps.upper_bound(now));}
            if(gold_realtime::enabled()) {
              auto stamp=image_stamps.at(now);
              realtime_poses<<std::setprecision(17)<<stamp.toSec()<<','<<gold_realtime::now()<<','
                <<(gold_realtime::clock().sourceNow()-stamp.toSec())<<std::endl;
              const auto bucket=static_cast<long long>(std::floor((stamp.toSec()-first_image)/(std::getenv("GOLD_KF_INTERVAL_S")?std::stod(std::getenv("GOLD_KF_INTERVAL_S")):.5)+1e-7));
              if(bucket>last_candidate_bucket) {
                if(stream_gs){exportGsFrame(stream,mapper,bridge_cloud,stamp);stream.commit(stamp);}
                last_candidate_bucket=bucket;++candidate_count;
              }
              image_stamps.erase(image_stamps.begin(),image_stamps.upper_bound(now));
            } else if(stream_gs) {auto stamp=image_stamps.at(now);stream.waitForCapacity();exportGsFrame(stream,mapper,bridge_cloud,stamp);stream.commit(stamp);image_stamps.erase(image_stamps.begin(),image_stamps.upper_bound(now));}
            cycle_start=std::chrono::steady_clock::now();
          }
        }
      }
  };
  try {
    if(gold_realtime::enabled()) {
      size_t cursor=0;
      while(ros::ok() && !gold_realtime::expired()) {
        const double available=gold_realtime::clock().sourceNow();
        size_t stop=cursor;while(stop<events.size() && events[stop].time<=available)++stop;
        // Keep the newest camera observation and all IMU samples. Pending LiDAR
        // points are limited to one scan interval, with their original times.
        size_t latest=events.size();
        for(size_t j=cursor;j<stop;++j)if(events[j].sensor==-2)latest=j;
        for(;cursor<stop;++cursor) {
          const auto& e=events[cursor];
          if(e.sensor==-2 && cursor!=latest){++dropped_images;++delivered[e.message->getTopic()];continue;}
          if(e.sensor>=0 && latest<events.size() && e.time<events[latest].time-.12){++dropped_scans;++delivered[e.message->getTopic()];continue;}
          deliverEvent(e);
        }
        if(mapper.LidarMeasures.lio_vio_flg!=LIO && !mapper.img_buffer.empty() && !mapper.lid_raw_data_buffer.empty() && !mapper.imu_buffer.empty()) {
          const double covered=std::min(mapper.last_timestamp_imu,mapper.lid_header_time_buffer.back()+mapper.lid_raw_data_buffer.back()->points.back().curvature/1000.);
          while(mapper.img_buffer.size()>1 && mapper.img_time_buffer[1]+mapper.exposure_time_init<=covered) {
            mapper.img_buffer.pop_front();mapper.img_time_buffer.pop_front();++dropped_images;
          }
          const double oldest=mapper.img_time_buffer.front()+mapper.exposure_time_init-.12;
          while(mapper.lid_raw_data_buffer.size()>1 && mapper.lid_header_time_buffer.front()+mapper.lid_raw_data_buffer.front()->points.back().curvature/1000.<oldest) {
            mapper.lid_raw_data_buffer.pop_front();mapper.lid_header_time_buffer.pop_front();++dropped_scans;
          }
          auto& carry=mapper.LidarMeasures.pcl_proc_next->points;
          const double origin=mapper.LidarMeasures.last_lio_update_time;
          carry.erase(std::remove_if(carry.begin(),carry.end(),[&](const PointType& p){return origin+p.curvature/1000.<oldest;}),carry.end());
        }
        processAvailable();
        if(stop==cursor)std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      std::ofstream report(output+"/realtime.json");
      report<<"{\"vio_updates\":"<<vio_updates<<",\"lio_updates\":"<<lio_updates<<",\"candidates\":"<<candidate_count
            <<",\"dropped_images\":"<<dropped_images<<",\"dropped_scans\":"<<dropped_scans
            <<",\"events_consumed\":"<<cursor<<",\"events_total\":"<<events.size()
            <<",\"finished_ns\":"<<gold_realtime::now()<<",\"deadline_ns\":"<<gold_realtime::clock().deadline<<"}";
    } else {
      for(const auto& e:events) {
        if(!ros::ok())throw std::runtime_error("Interrupted");
        if(duration>0 && e.time>begin+duration+max_span+.001)break;
        deliverEvent(e);processAvailable();
      }
    }
    if(warmup && !vio_updates) throw std::runtime_error("No mapping frames after warmup");
    if(stream_gs)stream.finish();
  } catch(const std::exception& e) {
    audit << "failure " << e.what() << std::endl;
    std::cerr << e.what() << std::endl;
    return 2;
  }
  auto end=std::chrono::steady_clock::now();
  if(export_gs)gsbag.close();
  audit<<"peak_images "<<peak_images<<"\npeak_lidar "<<peak_lidar<<"\npeak_imu "<<peak_imu<<"\n";
  rusage usage{}; getrusage(RUSAGE_SELF,&usage);
  audit << "lio_updates " << lio_updates << "\nvio_updates " << vio_updates
        << "\nprocessing_wall_s " << std::chrono::duration<double>(end-processing_start).count()
        << "\ntotal_wall_s " << std::chrono::duration<double>(end-wall_start).count()
        << "\npeak_rss_kib " << usage.ru_maxrss << '\n';
  for(const auto& c:delivered) audit << "delivered " << c.first << ' ' << c.second << '\n';
  audit << "pending_images " << mapper.img_buffer.size() << "\npending_lidar " << mapper.lid_raw_data_buffer.size()
        << "\npending_imu " << mapper.imu_buffer.size() << std::endl;
  return trajectory.good() && lio_updates>0 ? 0 : 3;
}
