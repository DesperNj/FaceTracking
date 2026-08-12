#pragma once
#include <atomic>
#include <memory>
#include <string>
#include <thread>

namespace cv
{
    class Mat;
    class VideoCapture;
}

namespace video
{
    class AsyncVideoSource
    {
    public:
        AsyncVideoSource();

        ~AsyncVideoSource();

        bool Start(int cameraIndex = 0);

        bool Start(const std::string& path);

        void Stop();

        bool IsRunning() const;

        bool TryGetLatest(cv::Mat& out);

        const cv::Size2f& GetFrameSize() const;

    private:
        void CaptureLoop(int cameraIndex);
        void CaptureLoop(const std::string& path);

        void ReadLoop(cv::VideoCapture& cap);

    private:
        std::atomic_bool running {false};
        std::thread worker;

        cv::Size2f frame_size;

        class Impl;
        std::unique_ptr<Impl> ring_impl;
    };
}
