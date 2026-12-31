// Copyright (C) 2026 Weicong Zhang.
// Developer: Weicong Zhang <2012303830@qq.com>
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once
#include <ros/ros.h>
#include <ros/callback_queue.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/PointCloud2.h>
#include <geometry_msgs/PoseStamped.h>
#include <std_msgs/UInt64.h>
#include <chrono>
#include <fstream>
#include <map>
#include <stdexcept>
#include <std_msgs/UInt8MultiArray.h>
#include <ros/serialization.h>
#include "../realtime_clock.h"

// Acknowledged frame window bounds all four topic queues without dropping observations.
class GsStream {
    using Clock = std::chrono::steady_clock;
    ros::CallbackQueue callbacks_;
    ros::NodeHandle node_;
    ros::Subscriber completed_sub_, end_sub_;
    ros::Publisher end_pub_;
    std::map<std::string, ros::Publisher> publishers_;
    std::ofstream log_;
    uint64_t sent_=0, completed_=0, end_accepted_=0;
    unsigned limit_=0;
    std_msgs::UInt8MultiArray packet_;
    ros::Publisher packet_pub_;
    double timeout_=0, wait_seconds_=0;
    Clock::time_point last_progress_=Clock::now();

    void poll() {
        callbacks_.callAvailable(ros::WallDuration(.002));
        if(!ros::ok())throw std::runtime_error("Streaming input interrupted");
        if(timeout_>0 && std::chrono::duration<double>(Clock::now()-last_progress_).count()>timeout_)
            throw std::runtime_error("Mapper acknowledgement timed out");
    }
public:
    void init(unsigned limit, double startup_timeout, double progress_timeout, const std::string& output) {
        if(!limit)throw std::runtime_error("Streaming frame window must be positive");
        limit_=limit;timeout_=progress_timeout;node_.setCallbackQueue(&callbacks_);
        if(gold_realtime::enabled()) {
            packet_pub_=node_.advertise<std_msgs::UInt8MultiArray>("/gold/realtime_packet",1);
            const auto start=Clock::now();
            while(packet_pub_.getNumSubscribers()==0) {
                if(!ros::ok() || std::chrono::duration<double>(Clock::now()-start).count()>startup_timeout)
                    throw std::runtime_error("Realtime mapper subscriber unavailable");
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            log_.open(output+"/stream.csv");log_<<"index,stamp_ns,monotonic_ns,in_flight,wait_s\n";
            return;
        }

        completed_sub_=node_.subscribe<std_msgs::UInt64>("/timing/completed_frames",1,[this](const std_msgs::UInt64::ConstPtr& message){
            if(message->data<completed_ || message->data>sent_)throw std::runtime_error("Invalid mapper acknowledgement");
            if(message->data>completed_)last_progress_=Clock::now();
            completed_=message->data;
        });
        end_sub_=node_.subscribe<std_msgs::UInt64>("/timing/input_end_ack",1,[this](const std_msgs::UInt64::ConstPtr& message){end_accepted_=message->data;});
        publishers_["/image_for_gs"]=node_.advertise<sensor_msgs::Image>("/image_for_gs",limit);
        publishers_["/depth_for_gs"]=node_.advertise<sensor_msgs::Image>("/depth_for_gs",limit);
        publishers_["/pose_for_gs"]=node_.advertise<geometry_msgs::PoseStamped>("/pose_for_gs",limit);
        publishers_["/points_for_gs"]=node_.advertise<sensor_msgs::PointCloud2>("/points_for_gs",limit);
        end_pub_=node_.advertise<std_msgs::UInt64>("/timing/input_end",1,true);
        const auto start=Clock::now();
        for(;;) {
            bool ready=end_pub_.getNumSubscribers()>0 && completed_sub_.getNumPublishers()>0 && end_sub_.getNumPublishers()>0;
            for(auto& entry:publishers_)ready=ready && entry.second.getNumSubscribers()>0;
            if(ready)break;
            if(!ros::ok() || std::chrono::duration<double>(Clock::now()-start).count()>startup_timeout)
                throw std::runtime_error("Streaming mapper subscriptions unavailable");
            callbacks_.callAvailable(ros::WallDuration(.01));
        }
        last_progress_=Clock::now();
        log_.open(output+"/stream.csv");
        log_<<"index,stamp_ns,monotonic_ns,in_flight,wait_s\n";
    }

    void waitForCapacity() {
        if(gold_realtime::enabled())return;
        const auto begin=Clock::now();
        callbacks_.callAvailable(ros::WallDuration(0));
        // A long frontend computation is not a stalled mapping acknowledgement.
        last_progress_=Clock::now();
        while(sent_-completed_>=limit_)poll();
        wait_seconds_=std::chrono::duration<double>(Clock::now()-begin).count();
    }

    template<class Message> void write(const std::string& topic, ros::Time, const Message& message) {
        if(gold_realtime::enabled()) {
            const uint32_t n=ros::serialization::serializationLength(message);
            const auto offset=packet_.data.size();packet_.data.resize(offset+4+n);
            std::memcpy(packet_.data.data()+offset,&n,4);
            ros::serialization::OStream stream(packet_.data.data()+offset+4,n);
            ros::serialization::serialize(stream,message);
        } else publishers_.at(topic).publish(message);
    }

    void commit(ros::Time stamp) {
        if(gold_realtime::enabled()){packet_pub_.publish(packet_);packet_.data.clear();}
        log_<<sent_<<','<<stamp.toNSec()<<','
            <<std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count()
            <<','<<(gold_realtime::enabled()?0:sent_+1-completed_)<<','<<wait_seconds_<<std::endl;
        ++sent_;
    }

    void finish() {
        if(gold_realtime::enabled())return;
        if(!sent_)throw std::runtime_error("No frontend observations to stream");
        std_msgs::UInt64 end;end.data=sent_;end_pub_.publish(end);
        last_progress_=Clock::now();
        while(completed_<sent_ || end_accepted_!=sent_)poll();
        if(!log_)throw std::runtime_error("Streaming audit write failed");
    }
};
