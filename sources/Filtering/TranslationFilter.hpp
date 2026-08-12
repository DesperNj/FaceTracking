#pragma once
#include <Filtering/OneEuro.hpp>
#include <types/Quaternion.hpp>

namespace filter
{
    struct FilteredTranslation
    {
        OneEuroFilter<float> x {0.8f, 0.02f, 1.0, 0.5, 1 / 120.f, 1 / 20.f};
        OneEuroFilter<float> y {0.8f, 0.02f, 1.0, 0.5, 1 / 120.f, 1 / 20.f};
        OneEuroFilter<float> z {0.5f, 0.01f, 1.0, 0.5, 1 / 120.f, 1 / 20.f};

        cv::Vec3f Filter(const cv::Vec3f& value, float dt)
        {
            return {x.Filter(value[0], dt), y.Filter(value[1], dt), z.Filter(value[2], dt)};
        }

        void Reset()
        {
            x.Reset();
            y.Reset();
            z.Reset();
        }
    };

    class RotationFilter
    {
    public:
        Quaternion Filter(const cv::Vec3d& measuredRvec, double dt)
        {
            Quaternion measured = RvecToQuaternion(measuredRvec);

            if (!valid)
            {
                filtered = measured;
                valid = true;
                return filtered;
            }

            const double alpha = ComputeRotationAlpha(filtered, measured, dt);

            filtered = Slerp(filtered, measured, alpha);

            return filtered;
        }

        void Reset()
        {
            filtered = {};
            valid = false;
        }

        static double AngularDistance(const Quaternion& a, const Quaternion& b)
        {
            const double dot = std::clamp(std::abs(Dot(a, b)), 0.0, 1.0);

            return 2.0 * std::acos(dot);
        }

        static double ComputeRotationAlpha(const Quaternion& previous, const Quaternion& measured, double dt)
        {
            const double angle = AngularDistance(previous, measured);

            const double angularSpeed = angle / std::max(dt, 1e-6);

            constexpr double minAlpha = 0.04;
            constexpr double maxAlpha = 0.85;

            constexpr double lowSpeed = 5.0 * CV_PI / 180.0;

            constexpr double highSpeed = 60.0 * CV_PI / 180.0;

            const double factor = std::clamp((angularSpeed - lowSpeed) / (highSpeed - lowSpeed), 0.0, 1.0);

            return std::lerp(minAlpha, maxAlpha, factor);
        }

    private:
        Quaternion filtered;

        bool valid = false;
    };

    struct FaceSpatialData
    {
        cv::Vec3f rvec;
        cv::Vec3f tvec;

        bool IsPoseValid()
        {
            return cv::checkRange(cv::Mat(rvec)) && cv::checkRange(cv::Mat(tvec)) && tvec[2] > 0.0;
        }

        void Filter(const cv::Vec3d& measuredRvec, const cv::Vec3d& measuredTvec, double dt)
        {
            dt = std::clamp(dt, 1.0 / 240.0, 1.0 / 5.0);

            const cv::Vec3d filteredTvec = translation.Filter(measuredTvec, dt);

            const Quaternion filteredQuaternion = rotation.Filter(measuredRvec, dt);

            rvec = QuaternionToRvec(filteredQuaternion);
            tvec = filteredTvec;
        }

        void Reset()
        {
            translation.Reset();
            rotation.Reset();
        }

    private:
        FilteredTranslation translation;
        RotationFilter rotation;
    };
}
