#include <ImageProcessing/FaceAggregator.hpp>
#include <litert/cc/litert_compiled_model.h>
#include <litert/cc/litert_environment.h>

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
        auto roi = face_detector->FindFace(output_image);
        if (roi.area() > 0)
        {
            UpdateFaceRoi(roi, dt);
            face_processor->Run(output_image, face_roi, face_vertex, dt);
        }
    }

    if (face_roi.area() > 0)
    {
        face_processor->Run(output_image, face_roi, face_vertex, dt);
        face_blendshape->Run(face_vertex, face_blendshapes);

        face_model.UpdateModel(face_vertex, face_roi, dt);
    }
}

void FaceAggregator::UpdateFrameSize(const cv::Size2f& size)
{
    frame_size = size;
}

bool FaceAggregator::IsRoiValid()
{
    if (face_roi.area() < 1.f)
    {
        return false;
    }

    constexpr float w_margin = face_processor::MODEL_INPUT_SIZE / 10.f;
    constexpr float h_margin = face_processor::MODEL_INPUT_SIZE / 10.f;

    const cv::Rect2f safeRoi {
        w_margin, h_margin, face_processor::MODEL_INPUT_SIZE - 2.0f * w_margin, face_processor::MODEL_INPUT_SIZE - 2.0f * h_margin
    };

    for (int index : face_mapping::kBorderPoints)
    {
        const auto& p = face_vertex[index];

        if (!safeRoi.contains(cv::Point2f {p.x, p.y}))
        {
            reset_count = 0;
            return false;
        }
    }

    auto screen_pts = face_model.GetFacePoints();
    const auto eye_width = cv::norm(screen_pts[face_mapping::LeftEyeOuterCorner] - screen_pts[face_mapping::RightEyeOuterCorner]);

    const auto eye_to_rect_ratio = eye_width / face_roi.width;

    constexpr float minRatio = 0.35f;

    if (eye_to_rect_ratio < minRatio || face_processor->GetModelConfidence() < 0.8f)
    {
        reset_count = 0;
        return false;
    }
    ++reset_count;
    return true;
}

void FaceAggregator::UpdateFaceRoi(const cv::Rect2f& face_region, float dt)
{
    const cv::Rect2f imageBounds {0.f, 0.f, frame_size.width, frame_size.height};

    constexpr auto roi_scale = 2.f;

    cv::Point2f center {face_region.x + face_region.width * 0.5f, face_region.y + face_region.height * 0.5f};

    const float side = std::max(face_region.width, face_region.height) * roi_scale;

    cv::Rect2f scaled_face_region = {center.x - side * 0.5f, center.y - side * 0.5f, side, side};
    scaled_face_region = scaled_face_region & imageBounds;

    if (scaled_face_region.width <= 0.f || scaled_face_region.height <= 0.f)
    {
        return;
    }

    cv::Rect roiRect {
        static_cast<int>(std::floor(scaled_face_region.x)),
        static_cast<int>(std::floor(scaled_face_region.y)),
        static_cast<int>(std::ceil(scaled_face_region.width)),
        static_cast<int>(std::ceil(scaled_face_region.height))
    };

    if (reset_count > 10)
    {
        roi_filter->Reset(face_roi);
    }

    roiRect = roi_filter->Filter(roiRect, dt);
    face_roi = roiRect & cv::Rect {0, 0, static_cast<int>(frame_size.width), static_cast<int>(frame_size.height)};
}
