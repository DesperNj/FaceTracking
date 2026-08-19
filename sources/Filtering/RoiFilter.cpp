#include <Filtering/RoiFilter.hpp>

#include <array>

filter::RoiFilter::RoiFilter(const Params& params)
    : params_(params)
    , kalman_(8, 4, 0, CV_32F)
    , measurement_(4, 1, CV_32F)
    , rotation_filter_(
          params.rotationMinCutoff, params.rotationBeta, params.rotationDerivativeCutoff, params.rotationDeadZone, params.minDt,
          params.maxDt
      )
{
    Configure();
}

void filter::RoiFilter::Reset()
{
    initialized_ = false;
    rotation_initialized_ = false;
    rotation_reference_ = 0.0f;
    filtered_rotation_ = 0.0f;

    kalman_.statePre.setTo(0);
    kalman_.statePost.setTo(0);

    cv::setIdentity(kalman_.errorCovPost, cv::Scalar::all(params_.initialError));

    rotation_filter_.Reset();
}

void filter::RoiFilter::Reset(const FaceRoi& roi)
{
    if (!IsValid(roi))
    {
        Reset();
        return;
    }

    const auto measurement = ToMeasurement(roi);

    kalman_.statePost.setTo(0);
    kalman_.statePost.at<float>(0) = measurement.center.x;
    kalman_.statePost.at<float>(1) = measurement.center.y;
    kalman_.statePost.at<float>(2) = measurement.size.width;
    kalman_.statePost.at<float>(3) = measurement.size.height;
    kalman_.statePre = kalman_.statePost.clone();

    cv::setIdentity(kalman_.errorCovPost, cv::Scalar::all(params_.initialError));

    rotation_filter_.Reset();
    rotation_reference_ = NormalizeAngle(roi.rotation);
    filtered_rotation_ = rotation_filter_.Filter(rotation_reference_, params_.minDt);

    initialized_ = true;
    rotation_initialized_ = true;
}

bool filter::RoiFilter::IsInitialized() const
{
    return initialized_;
}

FaceRoi filter::RoiFilter::Predict(float dt)
{
    if (!initialized_)
    {
        return {};
    }

    UpdateTransitionMatrix(ClampDt(dt));

    const cv::Mat prediction = kalman_.predict();

    return StateToRoi(prediction);
}

FaceRoi filter::RoiFilter::Filter(const FaceRoi& roi, float dt)
{
    if (!IsValid(roi))
    {
        return Predict(dt);
    }

    if (!initialized_)
    {
        Reset(roi);
        return StateToRoi(kalman_.statePost);
    }

    const float clamped_dt = ClampDt(dt);

    UpdateTransitionMatrix(clamped_dt);
    kalman_.predict();

    const auto raw = ToMeasurement(roi);

    measurement_.at<float>(0) = raw.center.x;
    measurement_.at<float>(1) = raw.center.y;
    measurement_.at<float>(2) = raw.size.width;
    measurement_.at<float>(3) = raw.size.height;

    const cv::Mat corrected = kalman_.correct(measurement_);

    filtered_rotation_ = FilterRotation(roi.rotation, clamped_dt);

    return StateToRoi(corrected);
}

FaceRoi filter::RoiFilter::GetCurrent() const
{
    if (!initialized_)
    {
        return {};
    }

    return StateToRoi(kalman_.statePost);
}

void filter::RoiFilter::SetParams(const Params& params)
{
    params_ = params;
    Configure();
    ConfigureRotationFilter();
}

const filter::RoiFilter::Params& filter::RoiFilter::GetParams() const
{
    return params_;
}

bool filter::RoiFilter::IsValid(const FaceRoi& roi)
{
    return std::isfinite(roi.center.x) && std::isfinite(roi.center.y) && std::isfinite(roi.size.width) && std::isfinite(roi.size.height)
        && std::isfinite(roi.rotation) && roi.size.width > 0.0f && roi.size.height > 0.0f;
}

filter::RoiFilter::Measurement filter::RoiFilter::ToMeasurement(const FaceRoi& roi)
{
    return {roi.center, roi.size};
}

float filter::RoiFilter::NormalizeAngle(float angle)
{
    angle = std::fmod(angle + 180.0f, 360.0f);

    if (angle < 0.0f)
    {
        angle += 360.0f;
    }

    return angle - 180.0f;
}

float filter::RoiFilter::UnwrapAngle(float angle, float reference)
{
    return reference + NormalizeAngle(angle - reference);
}

cv::Matx23f filter::RoiFilter::ToMatx23f(const cv::Mat& matrix)
{
    cv::Mat matrix32f;
    matrix.convertTo(matrix32f, CV_32F);

    return {
        matrix32f.at<float>(0, 0),
        matrix32f.at<float>(0, 1),
        matrix32f.at<float>(0, 2),
        matrix32f.at<float>(1, 0),
        matrix32f.at<float>(1, 1),
        matrix32f.at<float>(1, 2)
    };
}

bool filter::RoiFilter::UpdateTransforms(FaceRoi& roi)
{
    if (!IsValid(roi))
    {
        return false;
    }

    constexpr float local_width = static_cast<float>(face_processor::MODEL_INPUT_SIZE);

    constexpr float local_height = static_cast<float>(face_processor::MODEL_INPUT_SIZE);

    const float radians = roi.rotation * static_cast<float>(CV_PI) / 180.0f;

    const cv::Point2f x_axis {std::cos(radians), std::sin(radians)};

    const cv::Point2f y_axis {-std::sin(radians), std::cos(radians)};

    const cv::Point2f half_x = x_axis * (roi.size.width * 0.5f);

    const cv::Point2f half_y = y_axis * (roi.size.height * 0.5f);

    const std::array<cv::Point2f, 3> frame_points {
        roi.center - half_x - half_y, roi.center + half_x - half_y, roi.center - half_x + half_y
    };

    const std::array<cv::Point2f, 3> local_points {
        cv::Point2f {0.0f,        0.0f        },
         cv::Point2f {local_width, 0.0f        },
         cv::Point2f {0.0f,        local_height}
    };

    const cv::Mat frame_to_local = cv::getAffineTransform(frame_points.data(), local_points.data());

    cv::Mat local_to_frame;

    cv::invertAffineTransform(frame_to_local, local_to_frame);

    roi.frameToLocal = ToMatx23f(frame_to_local);
    roi.localToFrame = ToMatx23f(local_to_frame);

    return true;
}

float filter::RoiFilter::ClampDt(float dt) const
{
    if (!std::isfinite(dt) || dt <= 0.0f)
    {
        return params_.minDt;
    }

    return std::clamp(dt, params_.minDt, params_.maxDt);
}

float filter::RoiFilter::FilterRotation(float rotation, float dt)
{
    const float normalized_rotation = NormalizeAngle(rotation);

    if (!rotation_initialized_)
    {
        rotation_filter_.Reset();
        rotation_reference_ = normalized_rotation;
        filtered_rotation_ = rotation_filter_.Filter(rotation_reference_, dt);
        rotation_initialized_ = true;
        return NormalizeAngle(filtered_rotation_);
    }

    const float unwrapped_rotation = UnwrapAngle(normalized_rotation, rotation_reference_);

    rotation_reference_ = unwrapped_rotation;
    filtered_rotation_ = rotation_filter_.Filter(unwrapped_rotation, dt);

    return NormalizeAngle(filtered_rotation_);
}

void filter::RoiFilter::Configure()
{
    kalman_.transitionMatrix = cv::Mat::eye(8, 8, CV_32F);

    kalman_.measurementMatrix = cv::Mat::zeros(4, 8, CV_32F);

    kalman_.measurementMatrix.at<float>(0, 0) = 1.0f;
    kalman_.measurementMatrix.at<float>(1, 1) = 1.0f;
    kalman_.measurementMatrix.at<float>(2, 2) = 1.0f;
    kalman_.measurementMatrix.at<float>(3, 3) = 1.0f;

    kalman_.processNoiseCov = cv::Mat::zeros(8, 8, CV_32F);

    kalman_.processNoiseCov.at<float>(0, 0) = params_.positionProcessNoise;

    kalman_.processNoiseCov.at<float>(1, 1) = params_.positionProcessNoise;

    kalman_.processNoiseCov.at<float>(2, 2) = params_.sizeProcessNoise;

    kalman_.processNoiseCov.at<float>(3, 3) = params_.sizeProcessNoise;

    kalman_.processNoiseCov.at<float>(4, 4) = params_.velocityProcessNoise;

    kalman_.processNoiseCov.at<float>(5, 5) = params_.velocityProcessNoise;

    kalman_.processNoiseCov.at<float>(6, 6) = params_.velocityProcessNoise;

    kalman_.processNoiseCov.at<float>(7, 7) = params_.velocityProcessNoise;

    kalman_.measurementNoiseCov = cv::Mat::zeros(4, 4, CV_32F);

    kalman_.measurementNoiseCov.at<float>(0, 0) = params_.positionMeasurementNoise;

    kalman_.measurementNoiseCov.at<float>(1, 1) = params_.positionMeasurementNoise;

    kalman_.measurementNoiseCov.at<float>(2, 2) = params_.sizeMeasurementNoise;

    kalman_.measurementNoiseCov.at<float>(3, 3) = params_.sizeMeasurementNoise;

    cv::setIdentity(kalman_.errorCovPost, cv::Scalar::all(params_.initialError));
}

void filter::RoiFilter::ConfigureRotationFilter()
{
    rotation_filter_.SetMinCutoff(params_.rotationMinCutoff);
    rotation_filter_.SetBeta(params_.rotationBeta);
    rotation_filter_.SetDerivativeCutoff(params_.rotationDerivativeCutoff);
    rotation_filter_.SetDeadZone(params_.rotationDeadZone);
    rotation_filter_.SetDeltaTimeRange(params_.minDt, params_.maxDt);
}

void filter::RoiFilter::UpdateTransitionMatrix(float dt)
{
    kalman_.transitionMatrix = cv::Mat::eye(8, 8, CV_32F);

    kalman_.transitionMatrix.at<float>(0, 4) = dt;
    kalman_.transitionMatrix.at<float>(1, 5) = dt;
    kalman_.transitionMatrix.at<float>(2, 6) = dt;
    kalman_.transitionMatrix.at<float>(3, 7) = dt;
}

FaceRoi filter::RoiFilter::StateToRoi(const cv::Mat& state) const
{
    FaceRoi roi;

    roi.center = {state.at<float>(0), state.at<float>(1)};

    roi.size = {std::max(state.at<float>(2), 1.0f), std::max(state.at<float>(3), 1.0f)};

    roi.rotation = NormalizeAngle(filtered_rotation_);

    roi = ApplyOutputScale(roi);
    UpdateTransforms(roi);

    return roi;
}

FaceRoi filter::RoiFilter::ApplyOutputScale(FaceRoi roi) const
{
    const float scale = std::max(params_.outputScale, 0.01f);

    roi.size.width *= scale;
    roi.size.height *= scale;

    return roi;
}
