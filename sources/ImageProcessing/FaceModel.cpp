#include <ImageProcessing/FaceModel.hpp>
#include <ImageProcessing/Models/FaceRegions.hpp>
#include <models.h>

void face::FaceModel::Init(video::Calibrator* calibrator)
{
    camera_data = calibrator;
    canonical_topology = face::FaceTopology::LoadFromObj(resources::kFaceTopology);
}

cv::Point3f face::FaceModel::CalculatePivot(const PointsSubset& points) const
{
    cv::Point3f ret {0.0f, 0.0f, 0.0f};

    for (auto p : points)
    {
        ret += p;
    }

    constexpr float invCount = 1.0f / static_cast<float>(face_mapping::kStablePoints.size());

    return ret * invCount;
}

void face::FaceModel::UpdateModel(const face_processor::VertexArray& detector_result, const cv::Rect2f& face_roi, float dt)
{
    PointsSubset focus_set;

    for (size_t i = 0; i < face_mapping::kStablePoints.size(); ++i)
    {
        focus_set[i] = detector_result[face_mapping::kStablePoints[i]];
    }

    UpdateSpatialData(focus_set, face_roi);

    const cv::Vec3f raw_rvec = spatial_data.rvec;

    cv::Matx33f raw_rotation;
    cv::Rodrigues(raw_rvec, raw_rotation);

    const cv::Matx33f inverse_rotation = raw_rotation.t();

    const cv::Vec3f raw_pivot = CalculatePivot(focus_set);

    const float raw_scale = face_roi.width / static_cast<float>(face_processor::MODEL_INPUT_SIZE);

    const cv::Vec3f raw_frame_pivot = {
        face_roi.x + raw_pivot[0] * raw_scale, face_roi.y + raw_pivot[1] * raw_scale, raw_pivot[2] * raw_scale
    };

    spatial_data.Filter(spatial_data.rvec, spatial_data.tvec, dt);

    cv::Matx33f filtered_rotation;
    cv::Rodrigues(spatial_data.rvec, filtered_rotation);

    for (size_t i = 0; i < face_processor::VERTEX_COUNT; ++i)
    {
        const cv::Vec3f p = detector_result[i];

        cv::Vec3f local = p - raw_pivot;

        local = inverse_rotation * local;
        local = filtered_rotation * local;

        local *= raw_scale;
        face_points[i] = local + raw_frame_pivot;
    }
}

const face_processor::VertexArray& face::FaceModel::GetFacePoints() const
{
    return face_points;
}

void face::FaceModel::UpdateSpatialData(const PointsSubset& work_set, const cv::Rect2f& face_roi)
{
    const auto& measuredPoints = canonical_topology.GetStablePoints();

    std::array<cv::Point2f, face_mapping::kStablePoints.size()> img_point;

    for (size_t i = 0; i < work_set.size(); ++i)
    {
        img_point[i] = {
            face_roi.x + work_set[i].x * face_roi.width / face_processor::MODEL_INPUT_SIZE,
            face_roi.y + work_set[i].y * face_roi.height / face_processor::MODEL_INPUT_SIZE
        };
    }

    auto solved = cv::solvePnP(
        measuredPoints,
        img_point,
        camera_data->GetCameraMatrix(),
        camera_data->GetCameraDistortion(),
        spatial_data.rvec,
        spatial_data.tvec,
        true,
        cv::SOLVEPNP_ITERATIVE
    );
}
