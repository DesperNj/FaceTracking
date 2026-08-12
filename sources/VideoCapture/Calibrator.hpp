#pragma once
#include <opencv2/core/mat.hpp>

namespace video
{
    class Calibrator
    {
    public:
        Calibrator(const cv::Size2i& inner_corners = {10, 7}, float square_mm_size = 20.f);

        void Init(const cv::Size2f& size);

        bool CalibrateCameraFromFrame(const cv::Mat& frame);

        int GetSamplesCount() const;

        int GetMaxSamples() const;

        void SaveCalibration() const;

        bool LoadCalibration();

        void InitApproximateMatrix(const cv::Size2f& frame);

        bool IsCalibrationValid() const;

        const cv::Mat& GetCameraMatrix() const;
        const cv::Mat& GetCameraDistortion() const;

        bool IsBusy() const;

        void BeginCalibration();

    private:
        bool IsSampleDifferent(const std::vector<cv::Point2f>& corners) const;

        void PerformCalibration(const cv::Mat& frame);

    private:
        cv::Mat cameraMatrix;
        cv::Mat distortionCoefficients;
        std::vector<cv::Mat> rotationVectors;
        std::vector<cv::Mat> translationVectors;
        std::vector<cv::Point3f> board_points;
        std::vector<std::vector<cv::Point2f>> allImagePoints;
        std::vector<std::vector<cv::Point3f>> allObjectPoints;
        cv::Size inner_corners;
        float square_size;
        float rmsError = 999.0;
        bool is_busy = false;
    };
}
