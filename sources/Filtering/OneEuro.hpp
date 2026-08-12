#pragma once
#include <Filtering/FilterDetails.hpp>

namespace filter
{
    template<typename T>
    class LowPassFilter
    {
    public:
        T Filter(const T& value, float alpha)
        {
            alpha = std::clamp(alpha, 0.0f, 1.0f);

            if (!initialized_)
            {
                initialized_ = true;
                filtered_value_ = value;
                return filtered_value_;
            }

            filtered_value_ = value * alpha + filtered_value_ * (1.0f - alpha);

            return filtered_value_;
        }

        void Reset()
        {
            initialized_ = false;
            filtered_value_ = T {};
        }

    private:
        bool initialized_ {false};
        T filtered_value_ {};
    };

    template<typename T>
    class OneEuroFilter
    {
    public:
        explicit OneEuroFilter(
            float min_cutoff = 1.0f, float beta = 0.02f, float derivative_cutoff = 1.0f, float dead_zone = 0.0f,
            float min_delta_time = 1.0f / 240.0f, float max_delta_time = 1.0f / 15.0f
        )
            : min_cutoff_(std::max(min_cutoff, minimum_cutoff))
            , beta_(std::max(beta, 0.0f))
            , derivative_cutoff_(std::max(derivative_cutoff, minimum_cutoff))
            , dead_zone_(std::max(dead_zone, 0.0f))
            , min_delta_time_(std::max(min_delta_time, minimum_delta_time))
            , max_delta_time_(std::max(max_delta_time, min_delta_time_))
        {
        }

        T Filter(const T& value, float delta_time)
        {
            if (!filter_detail::IsFinite(value) || !std::isfinite(delta_time) || delta_time <= 0.0f)
            {
                return value;
            }

            delta_time = std::clamp(delta_time, min_delta_time_, max_delta_time_);

            if (!initialized_)
            {
                initialized_ = true;
                previous_value_ = value;

                value_filter_.Reset();
                derivative_filter_.Reset();

                value_filter_.Filter(value, 1.0f);
                derivative_filter_.Filter(T {}, 1.0f);

                return value;
            }

            const T delta = value - previous_value_;
            const float delta_magnitude = filter_detail::Magnitude(delta);

            T derivative {};

            if (delta_magnitude > dead_zone_)
            {
                // Smooth radial dead zone: subtract the dead-zone radius while
                // preserving the direction of motion. This prevents small jitter
                // from increasing the adaptive cutoff through beta.
                const float effective_magnitude = delta_magnitude - dead_zone_;
                const float dead_zone_scale = effective_magnitude / delta_magnitude;

                derivative = delta * (dead_zone_scale / delta_time);
            }

            previous_value_ = value;

            const float derivative_alpha = CalculateAlpha(derivative_cutoff_, delta_time);

            const T filtered_derivative = derivative_filter_.Filter(derivative, derivative_alpha);

            const float derivative_magnitude = filter_detail::Magnitude(filtered_derivative);

            const float adaptive_cutoff = min_cutoff_ + beta_ * derivative_magnitude;

            const float value_alpha = CalculateAlpha(adaptive_cutoff, delta_time);

            return value_filter_.Filter(value, value_alpha);
        }

        void Reset()
        {
            initialized_ = false;
            previous_value_ = T {};

            value_filter_.Reset();
            derivative_filter_.Reset();
        }

        void SetMinCutoff(float min_cutoff)
        {
            min_cutoff_ = std::max(min_cutoff, minimum_cutoff);
        }

        void SetBeta(float beta)
        {
            beta_ = std::max(beta, 0.0f);
        }

        void SetDerivativeCutoff(float derivative_cutoff)
        {
            derivative_cutoff_ = std::max(derivative_cutoff, minimum_cutoff);
        }

        void SetDeadZone(float dead_zone)
        {
            dead_zone_ = std::max(dead_zone, 0.0f);
        }

        void SetDeltaTimeRange(float min_delta_time, float max_delta_time)
        {
            min_delta_time_ = std::max(min_delta_time, minimum_delta_time);
            max_delta_time_ = std::max(max_delta_time, min_delta_time_);
        }

    private:
        static float CalculateAlpha(float cutoff, float delta_time)
        {
            constexpr float pi = 3.14159265358979323846f;

            cutoff = std::max(cutoff, minimum_cutoff);

            const float tau = 1.0f / (2.0f * pi * cutoff);

            return 1.0f / (1.0f + tau / delta_time);
        }

    private:
        static constexpr float minimum_cutoff = 0.0001f;
        static constexpr float minimum_delta_time = 0.000001f;

        float min_cutoff_ {1.0f};
        float beta_ {0.02f};
        float derivative_cutoff_ {1.0f};
        float dead_zone_ {0.0f};
        float min_delta_time_ {1.0f / 240.0f};
        float max_delta_time_ {1.0f / 15.0f};

        bool initialized_ {false};
        T previous_value_ {};

        LowPassFilter<T> value_filter_;
        LowPassFilter<T> derivative_filter_;
    };
}
