#include <Core/MainApp.hpp>
#include <ImageProcessing/FaceAggregator.hpp>
#include <opencv2/opencv.hpp>

using namespace core;

App::App() {}

void App::Start()
{
    if (!main_window.Init())
    {
        return;
    }

    capture_stream.Start();

    cv::Mat probe_image;
    while (!capture_stream.TryGetLatest(probe_image))
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    img_processor.UpdateFrameSize(capture_stream.GetFrameSize());
    img_processor.Init();
    main_window.ResizeWindow(probe_image.cols * 2, probe_image.rows * 2);

    while (cv::waitKey(1) != 27)
    {
        const auto now = std::chrono::steady_clock::now();
        const auto dt = std::chrono::duration<float>(now - last_tick).count();
        last_tick = now;

        Update(dt);
    }
    capture_stream.Stop();
}

//float App::GetLastTick()
//{
//  //  return last_tick.time_since_epoch().count();
//}

void App::Update(float dt)
{
    if (!capture_stream.TryGetLatest(current_frame))
    {
        return;
    }

    img_processor.ProcessMat(current_frame, dt);

    main_window.Draw(&img_processor);
}
