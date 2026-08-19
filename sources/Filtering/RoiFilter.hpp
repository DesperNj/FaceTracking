#pragma once

#include <types.hpp>

#include <Filtering/OneEuro.hpp>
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

            float rotationMinCutoff = 1.0f;
            float rotationBeta = 0.02f;
            float rotationDerivativeCutoff = 1.0f;
            float rotationDeadZone = 0.0f;

            float minDt = 1.0f / 80.0f;
            float maxDt = 1.0f / 5.0f;

            float outputScale = 1.0f;
        };

        explicit RoiFilter(const Params& params = {});

        void Reset();
        void Reset(const FaceRoi& roi);

        [[nodiscard]] bool IsInitialized() const;

        FaceRoi Predict(float dt);
        FaceRoi Filter(const FaceRoi& roi, float dt);

        [[nodiscard]] FaceRoi GetCurrent() const;

        void SetParams(const Params& params);

        [[nodiscard]] const Params& GetParams() const;

    private:
        struct Measurement
        {
            cv::Point2f center;
            cv::Size2f size;
        };

        static bool IsValid(const FaceRoi& roi);
        static Measurement ToMeasurement(const FaceRoi& roi);
        static float NormalizeAngle(float angle);
        static float UnwrapAngle(float angle, float reference);
        static cv::Matx23f ToMatx23f(const cv::Mat& matrix);
        static bool UpdateTransforms(FaceRoi& roi);

        float ClampDt(float dt) const;
        float FilterRotation(float rotation, float dt);

        void Configure();
        void ConfigureRotationFilter();
        void UpdateTransitionMatrix(float dt);

        FaceRoi StateToRoi(const cv::Mat& state) const;
        FaceRoi ApplyOutputScale(FaceRoi roi) const;

    private:
        Params params_;
        cv::KalmanFilter kalman_;
        cv::Mat measurement_;
        OneEuroFilter<float> rotation_filter_;
        float rotation_reference_ = 0.0f;
        float filtered_rotation_ = 0.0f;
        bool initialized_ = false;
        bool rotation_initialized_ = false;
    };
}
