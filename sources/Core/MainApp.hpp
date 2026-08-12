#pragma once
#include <Core/Window.hpp>
#include <ImageProcessing/FaceAggregator.hpp>
#include <opencv2/core/mat.hpp>
#include <VideoCapture/AsyncVideoSource.hpp>

#include <chrono>

namespace cv
{
    class Mat;
    class VideoCapture;
}

namespace core
{
    class App
    {
    public:
        App();

        void Start();

    private:
        void Update(float dt);

        Window main_window;

        cv::Mat current_frame;

        video::AsyncVideoSource capture_stream;

        cv::Mat buffer;

        image::FaceAggregator img_processor;

        mutable std::chrono::steady_clock::time_point last_tick;
    };
}
