#include <Filtering/RoiFilter.hpp>

filter::RoiFilter::RoiFilter(const Params& params)
    : params_(params)
    , kalman_(6, 3, 0, CV_32F)
    , measurement_(3, 1, CV_32F)
{
    Configure();
}

void filter::RoiFilter::Reset()
{
    initialized_ = false;
    kalman_.statePre.setTo(0);
    kalman_.statePost.setTo(0);
    cv::setIdentity(kalman_.errorCovPost, cv::Scalar::all(params_.initialError));
}

void filter::RoiFilter::Reset(const cv::Rect2f& bbox)
{
    const auto m = ToMeasurement(bbox);

    kalman_.statePost.setTo(0);
    kalman_.statePost.at<float>(0) = m.center.x;
    kalman_.statePost.at<float>(1) = m.center.y;
    kalman_.statePost.at<float>(2) = m.size;

    kalman_.statePre = kalman_.statePost.clone();

    cv::setIdentity(kalman_.errorCovPost, cv::Scalar::all(params_.initialError));

    initialized_ = true;
}

bool filter::RoiFilter::IsInitialized() const
{
    return initialized_;
}

cv::Rect2f filter::RoiFilter::Predict(float dt)
{
    if (!initialized_)
    {
        return {};
    }

    UpdateTransitionMatrix(ClampDt(dt));
    const cv::Mat prediction = kalman_.predict();
    return StateToRect(prediction);
}

cv::Rect2f filter::RoiFilter::Filter(const cv::Rect2f& bbox, float dt)
{
    if (!IsValid(bbox))
    {
        return Predict(dt);
    }

    if (!initialized_)
    {
        Reset(bbox);
        return ApplyOutputScale(bbox);
    }

    UpdateTransitionMatrix(ClampDt(dt));
    kalman_.predict();

    const auto raw = ToMeasurement(bbox);

    measurement_.at<float>(0) = raw.center.x;
    measurement_.at<float>(1) = raw.center.y;
    measurement_.at<float>(2) = raw.size;

    const cv::Mat corrected = kalman_.correct(measurement_);
    return StateToRect(corrected);
}

cv::Rect2f filter::RoiFilter::GetCurrent() const
{
    if (!initialized_)
    {
        return {};
    }

    return StateToRect(kalman_.statePost);
}

void filter::RoiFilter::SetParams(const Params& params)
{
    params_ = params;
    Configure();
}

const filter::RoiFilter::Params& filter::RoiFilter::GetParams() const
{
    return params_;
}

bool filter::RoiFilter::IsValid(const cv::Rect2f& bbox)
{
    return std::isfinite(bbox.x) && std::isfinite(bbox.y) && std::isfinite(bbox.width) && std::isfinite(bbox.height) && bbox.width > 0.0f
        && bbox.height > 0.0f;
}

filter::RoiFilter::Measurement filter::RoiFilter::ToMeasurement(const cv::Rect2f& bbox)
{
    const float size = std::max(bbox.width, bbox.height);

    return {
        {bbox.x + bbox.width * 0.5f, bbox.y + bbox.height * 0.5f},
        size
    };
}

float filter::RoiFilter::ClampDt(float dt) const
{
    if (!std::isfinite(dt) || dt <= 0.0f)
    {
        return params_.minDt;
    }

    return std::clamp(dt, params_.minDt, params_.maxDt);
}

void filter::RoiFilter::Configure()
{
    // State: [cx, cy, size, vx, vy, vsize]
    // Measurement: [cx, cy, size]

    kalman_.transitionMatrix = cv::Mat::eye(6, 6, CV_32F);

    kalman_.measurementMatrix = cv::Mat::zeros(3, 6, CV_32F);
    kalman_.measurementMatrix.at<float>(0, 0) = 1.0f;
    kalman_.measurementMatrix.at<float>(1, 1) = 1.0f;
    kalman_.measurementMatrix.at<float>(2, 2) = 1.0f;

    kalman_.processNoiseCov = cv::Mat::zeros(6, 6, CV_32F);
    kalman_.processNoiseCov.at<float>(0, 0) = params_.positionProcessNoise;
    kalman_.processNoiseCov.at<float>(1, 1) = params_.positionProcessNoise;
    kalman_.processNoiseCov.at<float>(2, 2) = params_.sizeProcessNoise;
    kalman_.processNoiseCov.at<float>(3, 3) = params_.velocityProcessNoise;
    kalman_.processNoiseCov.at<float>(4, 4) = params_.velocityProcessNoise;
    kalman_.processNoiseCov.at<float>(5, 5) = params_.velocityProcessNoise;

    kalman_.measurementNoiseCov = cv::Mat::zeros(3, 3, CV_32F);
    kalman_.measurementNoiseCov.at<float>(0, 0) = params_.positionMeasurementNoise;
    kalman_.measurementNoiseCov.at<float>(1, 1) = params_.positionMeasurementNoise;
    kalman_.measurementNoiseCov.at<float>(2, 2) = params_.sizeMeasurementNoise;

    cv::setIdentity(kalman_.errorCovPost, cv::Scalar::all(params_.initialError));
}

void filter::RoiFilter::UpdateTransitionMatrix(float dt)
{
    kalman_.transitionMatrix = cv::Mat::eye(6, 6, CV_32F);
    kalman_.transitionMatrix.at<float>(0, 3) = dt;
    kalman_.transitionMatrix.at<float>(1, 4) = dt;
    kalman_.transitionMatrix.at<float>(2, 5) = dt;
}

cv::Rect2f filter::RoiFilter::StateToRect(const cv::Mat& state) const
{
    const cv::Point2f center {state.at<float>(0), state.at<float>(1)};

    const float size = std::max(state.at<float>(2), 1.0f);

    return ApplyOutputScale({center.x - size * 0.5f, center.y - size * 0.5f, size, size});
}

cv::Rect2f filter::RoiFilter::ApplyOutputScale(const cv::Rect2f& rect) const
{
    const float scale = std::max(params_.outputScale, 0.01f);

    if (std::abs(scale - 1.0f) < 1e-6f)
    {
        return rect;
    }

    const cv::Point2f center {rect.x + rect.width * 0.5f, rect.y + rect.height * 0.5f};

    const float width = rect.width * scale;
    const float height = rect.height * scale;

    return {center.x - width * 0.5f, center.y - height * 0.5f, width, height};
}
