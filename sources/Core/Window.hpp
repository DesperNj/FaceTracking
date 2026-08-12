#pragma once

#include <types.hpp>

#include <chrono>
#include <memory>

namespace image
{
    class FaceAggregator;
}

struct ImVec2;

namespace cv
{
    class Mat;
}

struct GLFWwindow;

namespace core
{
    struct OpenCVTexture
    {
        unsigned int id = 0;
        int width = 0;
        int height = 0;
        int channels = 0;
        int internalFormat = 0;
        int uploadFormat = 0;
    };

    class Window
    {
    public:
        Window();

        ~Window();

        bool Init();

        void Draw(image::FaceAggregator* mat);

        void UpdateMat(const cv::Mat& mat);

        void ResizeWindow(int x, int y);

    private:
        OpenCVTexture current_tex;

        GLFWwindow* window = nullptr;

        // std::array<cv::Point3f, face_processor::VERTEX_COUNT> point_vert_buf {};
    };
}
