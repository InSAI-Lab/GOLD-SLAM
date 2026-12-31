// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once
#include "LIVMapper.h"
#include <rosbag/bag.h>
#include <geometry_msgs/PoseStamped.h>

// The same synchronized observation feeds either a bag or the bounded ROS stream.
template<class Sink> inline void exportGsFrame(Sink& bag,const LIVMapper& m, const PointCloudXYZI& lidar, ros::Time stamp) {
 const auto& v=*m.vio_manager;
 if(!v.erp || !v.new_frame_) return;
 cv::Mat rgb=v.img_rgb;
 if(rgb.channels()==1) cv::cvtColor(rgb,rgb,cv::COLOR_GRAY2BGR);
 cv::Mat depth(rgb.rows,rgb.cols,CV_32F,cv::Scalar(0));
 Eigen::Matrix3d ric=v.Rci.transpose();Eigen::Vector3d pic=-ric*v.Pci;
 Eigen::Matrix3d rwc=m._state.rot_end*ric;Eigen::Vector3d pwc=m._state.rot_end*pic+m._state.pos_end;
 pcl::PointCloud<pcl::PointXYZRGB> points;
 for(const auto& q:lidar.points) {
  Eigen::Vector3d pl(q.x,q.y,q.z),pc=v.Rcl*pl+v.Pcl;
  if(pc.squaredNorm()<1e-12)continue;
  auto uv=v.erp->world2cam(pc);int x=int(uv.x()),y=int(uv.y());
  if(y<0 || y>=rgb.rows || !v.erp->valid.at<uchar>(y,x))continue;
  float range=pc.norm();float& z=depth.at<float>(y,x);if(z==0 || range<z)z=range;
  Eigen::Vector3d pw=rwc*pc+pwc;auto color=rgb.at<cv::Vec3b>(y,x);
  pcl::PointXYZRGB out;out.x=pw.x();out.y=pw.y();out.z=pw.z();out.b=color[0];out.g=color[1];out.r=color[2];points.push_back(out);
 }
 std_msgs::Header head;head.stamp=stamp;head.frame_id="map";
 geometry_msgs::PoseStamped pose;pose.header=head;pose.pose.position.x=pwc.x();pose.pose.position.y=pwc.y();pose.pose.position.z=pwc.z();Eigen::Quaterniond q(rwc);
 pose.pose.orientation.x=q.x();pose.pose.orientation.y=q.y();pose.pose.orientation.z=q.z();pose.pose.orientation.w=q.w();
 sensor_msgs::PointCloud2 cloud;pcl::toROSMsg(points,cloud);cloud.header=head;
 bag.write("/image_for_gs",stamp,*cv_bridge::CvImage(head,"bgr8",rgb).toImageMsg());
 bag.write("/depth_for_gs",stamp,*cv_bridge::CvImage(head,"32FC1",depth).toImageMsg());
 bag.write("/pose_for_gs",stamp,pose);bag.write("/points_for_gs",stamp,cloud);
}
