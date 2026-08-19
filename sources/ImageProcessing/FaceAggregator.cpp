#include <ImageProcessing/FaceAggregator.hpp>
#include <litert/cc/litert_compiled_model.h>
#include <litert/cc/litert_environment.h>

#include <algorithm>
#include <cmath>

using namespace image;

FaceAggregator::FaceAggregator()
    : face_detector(std::make_unique<FaceDetector>())
    , face_processor(std::make_unique<FaceProcessor>())
    , face_blendshape(std::make_unique<FaceBlendshape>())
    , roi_filter(std::make_unique<filter::RoiFilter>())
    , face_blendshapes()
    , face_model()
{
}

FaceAggregator::~FaceAggregator() = default;

bool FaceAggregator::Init()
{
    auto env = litert::Environment::Create({});
    if (!env)
    {
        return false;
    }

    local_env = std::make_unique<litert::Environment>(std::move(*env));

    face_detector->InitModel(local_env.get(), frame_size);
    face_processor->InitModel(local_env.get(), frame_size);
    face_blendshape->InitModel(local_env.get());

    camera_calibrator.Init(frame_size);
    face_model.Init(&camera_calibrator);

    return true;
}

void FaceAggregator::ProcessMat(cv::Mat& source, float dt)
{
    output_image = source;

    if (camera_calibrator.IsBusy())
    {
        camera_calibrator.CalibrateCameraFromFrame(source);
        return;
    }

    if (!IsRoiValid())
    {
        const auto detected_roi = face_detector->FindFace(output_image);

        if (HasValidRoi(detected_roi))
        {
            UpdateFaceRoi(detected_roi, dt);
        }
    }

    if (!HasValidRoi(face_roi))
    {
        return;
    }

    if (!face_processor->Run(output_image, face_roi, face_vertex, dt))
    {
        return;
    }

    face_blendshape->Run(face_vertex, face_blendshapes);
    face_model.UpdateModel(face_vertex, face_roi, dt);
}

void FaceAggregator::UpdateFrameSize(const cv::Size2f& size)
{
    frame_size = size;
}

bool FaceAggregator::IsRoiValid()
{
    if (!HasValidRoi(face_roi))
    {
        reset_count = 0;
        return false;
    }

    constexpr float w_margin = face_processor::MODEL_INPUT_SIZE / 10.0f;
    constexpr float h_margin = face_processor::MODEL_INPUT_SIZE / 10.0f;

    const cv::Rect2f safe_roi {
        w_margin, h_margin, face_processor::MODEL_INPUT_SIZE - 2.0f * w_margin, face_processor::MODEL_INPUT_SIZE - 2.0f * h_margin
    };

    for (int index : face_mapping::kBorderPoints)
    {
        const auto& point = face_vertex[index];

        const cv::Point2f local_point = TransformPoint(cv::Point2f {point.x, point.y}, face_roi.frameToLocal);

        if (!safe_roi.contains(local_point))
        {
            reset_count = 0;
            return false;
        }
    }

    const auto screen_pts = face_model.GetFacePoints();

    const auto eye_dist = screen_pts[face_mapping::RightEyeOuterCorner] - screen_pts[face_mapping::LeftEyeOuterCorner];

    const float eye_width = static_cast<float>(cv::norm(eye_dist));

    const float eye_to_roi_ratio = eye_width / face_roi.size.width;

    constexpr float min_ratio = 0.35f;

    if (eye_to_roi_ratio < min_ratio || face_processor->GetModelConfidence() < 0.8f)
    {
        reset_count = 0;
        return false;
    }

    auto norm = eye_dist / eye_width;
    auto angle = std::atan2(norm.y, norm.x) * 180.0f / static_cast<float>(CV_PI);

    if (std::abs(angle - face_roi.rotation) > 5)
    {
        reset_count = 0;
        return false;
    }

    ++reset_count;
    return true;
}

void FaceAggregator::UpdateFaceRoi(const FaceRoi& face_region, float dt)
{
    if (!HasValidRoi(face_region) || frame_size.width <= 0.0f || frame_size.height <= 0.0f)
    {
        return;
    }

    //cv::Rect roi_rect {
    //    static_cast<int>(std::floor(face_region.center.x - face_region.size.width * 0.5f)),
    //    static_cast<int>(std::floor(face_region.center.y - face_region.size.height * 0.5f)),
    //    static_cast<int>(std::ceil(face_region.size.width)),
    //    static_cast<int>(std::ceil(face_region.size.height))
    //};

    //if (roi_rect.width <= 0 || roi_rect.height <= 0)
    //{
    //    return;
    //}

    if (reset_count > 10)
    {
        roi_filter->Reset(face_region);
    }
    auto filtered = roi_filter->Filter(face_region, dt);

    if (filtered.size.width <= 0 || filtered.size.height <= 0)
    {
        return;
    }
    face_roi = filtered;

    FaceProcessor::UpdateRoiTransforms(face_roi);
}

cv::Point2f FaceAggregator::TransformPoint(const cv::Point2f& point, const cv::Matx23f& transform)
{
    return {
        transform(0, 0) * point.x + transform(0, 1) * point.y + transform(0, 2),

        transform(1, 0) * point.x + transform(1, 1) * point.y + transform(1, 2)
    };
}

bool FaceAggregator::HasValidRoi(const FaceRoi& roi)
{
    return roi.size.width > 0.0f && roi.size.height > 0.0f;
}
