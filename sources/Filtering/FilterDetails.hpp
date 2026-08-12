#pragma once
#include <opencv2/core/types.hpp>

#include <algorithm>
#include <type_traits>

namespace filter_detail
{
    template<typename T>
    typename std::enable_if<std::is_arithmetic<T>::value, bool>::type IsFinite(const T& value)
    {
        return std::isfinite(static_cast<double>(value));
    }

    template<typename T>
    bool IsFinite(const cv::Point_<T>& value)
    {
        return std::isfinite(static_cast<double>(value.x)) && std::isfinite(static_cast<double>(value.y));
    }

    template<typename T>
    bool IsFinite(const cv::Point3_<T>& value)
    {
        return std::isfinite(static_cast<double>(value.x)) && std::isfinite(static_cast<double>(value.y))
            && std::isfinite(static_cast<double>(value.z));
    }

    template<typename T>
    typename std::enable_if<std::is_arithmetic<T>::value, float>::type Magnitude(const T& value)
    {
        return static_cast<float>(std::abs(static_cast<double>(value)));
    }

    template<typename T>
    float Magnitude(const cv::Point_<T>& value)
    {
        return static_cast<float>(cv::norm(value));
    }

    template<typename T>
    float Magnitude(const cv::Point3_<T>& value)
    {
        return static_cast<float>(cv::norm(value));
    }

    template<typename T>
    bool IsFinite(const cv::Size_<T>& value)
    {
        return std::isfinite(static_cast<double>(value.width)) && std::isfinite(static_cast<double>(value.height));
    }

    template<typename T>
    float Magnitude(const cv::Size_<T>& value)
    {
        const double width = static_cast<double>(value.width);
        const double height = static_cast<double>(value.height);

        return static_cast<float>(std::sqrt(width * width + height * height));
    }
}
