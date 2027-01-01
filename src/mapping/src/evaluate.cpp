// Copyright (C) 2026 Weicong Zhang.
// Developer: Weicong Zhang <2012303830@qq.com>
// SPDX-License-Identifier: GPL-3.0-or-later

#include "evaluation_options.h"
#include "rasterizer/rasterizer.h"
#include "loss_utils.h"
#include <torch/script.h>
#include <torch/serialize.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <chrono>

using Clock=std::chrono::steady_clock;
int evaluate(int argc,char** argv) {
    TORCH_CHECK(argc==4,"Usage: gold_evaluate model.bin evaluation_inputs output");
    const gold_evaluation::Options options;TORCH_CHECK(options.enabled(),"No evaluation metric selected");
    torch::NoGradGuard guard;torch::set_num_threads(1);
    const std::filesystem::path model_file=argv[1],input=argv[2],output=argv[3];
    TORCH_CHECK(!std::filesystem::exists(output) || std::filesystem::is_empty(output),"Evaluation output is not empty");
    std::filesystem::create_directories(output);
    const auto begin=Clock::now();
    std::vector<torch::Tensor> settings;torch::load(settings,(input/"settings.pt").string());
    auto values=settings.at(1).accessor<double,1>();
    const int height=values[0],width=values[1],degree=values[2];const bool white=values[3],normalized=values[4];
    TORCH_CHECK(height>0 && width==2*height && degree>=0 && degree<=3,"Invalid evaluation settings");
    auto mask=settings.at(0).to(torch::kCUDA).to(torch::kBool).reshape({height,width});
    TORCH_CHECK(mask.any().item<bool>(),"Empty evaluation mask");
    std::ifstream stream(model_file,std::ios::binary);int64_t count=0;
    stream.read(reinterpret_cast<char*>(&count),sizeof(count));TORCH_CHECK(stream && count>0,"Invalid map header");
    const int rest=(degree+1)*(degree+1)-1;
    TORCH_CHECK(std::filesystem::file_size(model_file)==8+uint64_t(count)*uint64_t(14+rest*3)*4,"Map size mismatch");
    std::vector<torch::Tensor> parameters;
    for(const std::vector<int64_t>& shape:std::vector<std::vector<int64_t>>{{count,3},{count,1,3},{count,rest,3},{count,1},{count,3},{count,4}}) {
        auto cpu=torch::empty(shape,torch::kFloat32);stream.read(static_cast<char*>(cpu.data_ptr()),cpu.nbytes());
        TORCH_CHECK(stream && torch::isfinite(cpu).all().item<bool>(),"Invalid map parameter");parameters.push_back(cpu.cuda());
    }
    auto alpha=parameters[3].sigmoid(),scale=parameters[4].exp(),rotation=torch::nn::functional::normalize(parameters[5]);
    parameters[3]=torch::Tensor();parameters[4]=torch::Tensor();parameters[5]=torch::Tensor();
    auto bg=(white?torch::ones({3}):torch::zeros({3})).cuda(),empty=torch::empty({0},bg.options());
    torch::jit::script::Module perceptual;
    if(options.lpips) {
        const char* weights=std::getenv("GOLD_LPIPS_WEIGHTS");TORCH_CHECK(weights,"Missing LPIPS weights path");
        perceptual=torch::jit::load(weights,torch::kCUDA);perceptual.eval();
    }
    const bool count_blends=gold_evaluation::flag("GOLD_EVAL_BLEND_COUNTS");
    std::ofstream blends;
    torch::Tensor contributions;
    if (count_blends) {
        blends.open(output/"blends.csv");
        blends<<"frame_index,split,blends,valid_pixels\n";
        contributions=torch::empty({3,height,width},bg.options());
    }
    std::ofstream scores(output/"per_frame.csv");scores<<"frame_index,split";
    if(options.psnr)scores<<",psnr_db";if(options.ssim)scores<<",ssim";if(options.lpips)scores<<",lpips";
    if(options.depth)scores<<",depth_l1_m,depth_pixels";scores<<'\n'<<std::setprecision(12);
    std::ifstream manifest(input/"frames.csv");std::string line;std::getline(manifest,line);
    int completed=0;double render_seconds=0,metric_seconds=0,load_seconds=0;
    while(std::getline(manifest,line)) {
        auto first=line.find(','),second=line.find(',',first+1);
        TORCH_CHECK(first!=std::string::npos && second!=std::string::npos,"Malformed evaluation manifest");
        const auto frame=line.substr(0,first),split=line.substr(first+1,second-first-1),name=line.substr(second+1);
        TORCH_CHECK(std::filesystem::path(name).filename()==name,"Invalid observation filename");
        auto load_begin=Clock::now();std::vector<torch::Tensor> sample;torch::load(sample,(input/name).string());
        TORCH_CHECK(sample.size()==7,"Malformed evaluation observation");
        auto f=sample[6].accessor<double,1>();
        auto view=sample[3].cuda(),projection=sample[4].cuda(),camera=sample[5].cuda();
        GaussianRasterizationSettings raster_settings(height,width,f[0],f[1],f[2],f[3],f[4],f[5],bg,1,
            view,projection,degree,camera,false,false,!options.rgb(),0,true);
        // Render the full panorama. Only scores are restricted to observed rays.
        raster_settings.normalize_depth_gradient_=normalized;
        if (count_blends) raster_settings.visibility_weights_=contributions;
        torch::Tensor ground_truth;
        if(options.rgb()) {
            auto png=sample[0].contiguous();TORCH_CHECK(png.numel()>0,"Missing RGB observation");
            cv::Mat encoded(1,png.numel(),CV_8UC1,png.data_ptr<uint8_t>());
            cv::Mat bgr=cv::imdecode(encoded,cv::IMREAD_COLOR),rgb;
            TORCH_CHECK(!bgr.empty() && bgr.rows==height && bgr.cols==width,"Invalid evaluation RGB");
            cv::cvtColor(bgr,rgb,cv::COLOR_BGR2RGB);rgb.convertTo(rgb,CV_32FC3,1.0f/255.0f);
            ground_truth=torch::from_blob(rgb.data,{height,width,3},torch::kFloat32).clone().permute({2,0,1}).contiguous().cuda();
        }
        torch::cuda::synchronize();load_seconds+=std::chrono::duration<double>(Clock::now()-load_begin).count();
        auto render_begin=Clock::now();GaussianRasterizer rasterizer(raster_settings);
        auto pkg=rasterizer.forward(parameters[0],torch::zeros_like(parameters[0]),alpha,parameters[1],parameters[2],empty,scale,rotation,empty);
        torch::cuda::synchronize();render_seconds+=std::chrono::duration<double>(Clock::now()-render_begin).count();
        auto metric_begin=Clock::now();auto image=std::get<0>(pkg).clamp(0,1),depth=std::get<2>(pkg).reshape({height,width});
        if (count_blends) {
            const auto used=contributions[0].masked_select(mask);
            blends<<frame<<','<<split<<','<<used.sum(torch::kLong).item<int64_t>()<<','<<used.numel()<<'\n';
            TORCH_CHECK(blends,"Failed to write blend counts");
        }
        // Optional full-frame previews use the same camera as the metrics
        // below. The normal evaluation path performs no image readback.
        if (options.rgb() && split=="test" && gold_evaluation::flag("GOLD_EVAL_PREVIEWS")) {
            auto save=[&](torch::Tensor data, const std::string& suffix) {
                auto bytes=data.mul(255).round().to(torch::kUInt8).permute({1,2,0}).contiguous().cpu();
                cv::Mat rgb(height,width,CV_8UC3,bytes.data_ptr<uint8_t>()),bgr;
                cv::cvtColor(rgb,bgr,cv::COLOR_RGB2BGR);
                TORCH_CHECK(cv::imwrite((output/(frame+suffix)).string(),bgr,
                    {cv::IMWRITE_JPEG_QUALITY,95}),"Preview write failed");
            };
            save(image,"-render.jpg");
            save(ground_truth,"-rgb.jpg");
        }
        scores<<frame<<','<<split;
        if(options.psnr)scores<<','<<loss_utils::masked_psnr(image,ground_truth,mask).item<double>();
        if(options.ssim || options.lpips) {
            auto m=mask.to(torch::kFloat32).unsqueeze(0),background=bg.reshape({3,1,1});
            auto masked_image=image*m+background*(1-m),masked_gt=ground_truth*m+background*(1-m);
            if(options.ssim)scores<<','<<loss_utils::ssim_masked(masked_image,masked_gt,mask).item<double>();
            if(options.lpips)scores<<','<<perceptual.forward({masked_image.unsqueeze(0),masked_gt.unsqueeze(0),m.unsqueeze(0)}).toTensor().item<double>();
        }
        if(options.depth) {
            auto indices=sample[1].cuda(),reference=sample[2].cuda();
            auto predicted=depth.flatten().index_select(0,indices);
            auto valid=mask.flatten().index_select(0,indices)&torch::isfinite(predicted)&(predicted>0)&torch::isfinite(reference)&(reference>0);
            const int64_t pixels=valid.sum().item<int64_t>();scores<<',';
            if(pixels)scores<<(predicted-reference).abs().masked_select(valid).mean().item<double>();
            scores<<','<<pixels;
        }
        torch::cuda::synchronize();metric_seconds+=std::chrono::duration<double>(Clock::now()-metric_begin).count();
        scores<<'\n';scores.flush();++completed;
        std::cout<<"evaluated "<<completed<<" frames"<<std::endl;
    }
    TORCH_CHECK(completed>0 && scores,"No evaluated frames or output write failed");
    std::ofstream timing(output/"timing.json");
    timing<<std::setprecision(12)<<"{\"frames\":"<<completed<<",\"wall_s\":"<<std::chrono::duration<double>(Clock::now()-begin).count()
          <<",\"observation_load_s\":"<<load_seconds<<",\"render_s\":"<<render_seconds<<",\"metrics_s\":"<<metric_seconds
          <<",\"lpips_loaded\":"<<(options.lpips?"true":"false")<<"}\n";
    TORCH_CHECK(timing,"Evaluation timing write failed");return 0;
}
int main(int argc,char** argv) {
    try {return evaluate(argc,argv);}catch(const std::exception& error){std::cerr<<error.what()<<std::endl;return 1;}
}
