#pragma once

#include <opencv2/core.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <cmath>

namespace filter
{
    class RoiFilter
    {
    public:
        struct Params
        {
            float positionProcessNoise = 0.05f;
            float sizeProcessNoise = 0.01f;
            float velocityProcessNoise = 0.5f;

            float positionMeasurementNoise = 4.0f;
            float sizeMeasurementNoise = 9.0f;

            float initialError = 10.0f;

            float minDt = 1.0f / 80.0f;
            float maxDt = 1.0f / 5.0f;

            float outputScale = 1.0f;
        };

        explicit RoiFilter(const Params& params = {});

        void Reset();

        void Reset(const cv::Rect2f& bbox);

        [[nodiscard]] bool IsInitialized() const;

        cv::Rect2f Predict(float dt);

        cv::Rect2f Filter(const cv::Rect2f& bbox, float dt);

        [[nodiscard]] cv::Rect2f GetCurrent() const;

        void SetParams(const Params& params);

        [[nodiscard]] const Params& GetParams() const;

    private:
        struct Measurement
        {
            cv::Point2f center;
            float size;
        };

        static bool IsValid(const cv::Rect2f& bbox);

        static Measurement ToMeasurement(const cv::Rect2f& bbox);

        float ClampDt(float dt) const;

        void Configure();

        void UpdateTransitionMatrix(float dt);

        cv::Rect2f StateToRect(const cv::Mat& state) const;

        cv::Rect2f ApplyOutputScale(const cv::Rect2f& rect) const;

    private:
        Params params_;
        cv::KalmanFilter kalman_;
        cv::Mat measurement_;
        bool initialized_ = false;
    };
}
