#include <ImageProcessing/FaceModel.hpp>
#include <ImageProcessing/Models/FaceRegions.hpp>
#include <models.h>
#include <opencv2/calib3d.hpp>

void face::FaceModel::Init(video::Calibrator* calibrator)
{
    camera_data = calibrator;
    canonical_topology = face::FaceTopology::LoadFromObj(resources::kFaceTopology);
}

cv::Point3f face::FaceModel::CalculatePivot(const PointsSubset& points) const
{
    cv::Point3f ret {0.0f, 0.0f, 0.0f};

    for (const auto& point : points)
    {
        ret += point;
    }

    constexpr float inv_count = 1.0f / static_cast<float>(face_mapping::kStablePoints.size());

    return ret * inv_count;
}

void face::FaceModel::UpdateModel(const face_processor::VertexArray& detector_result, const FaceRoi& face_roi, float dt)
{
    PointsSubset frame_focus_set;
    PointsSubset local_focus_set;

    for (size_t i = 0; i < face_mapping::kStablePoints.size(); ++i)
    {
        const auto point_index = face_mapping::kStablePoints[i];

        frame_focus_set[i] = detector_result[point_index];
        local_focus_set[i] = ToLocalPoint(detector_result[point_index], face_roi);
    }

    UpdateSpatialData(frame_focus_set);

    const cv::Vec3f raw_rvec = spatial_data.rvec;

    cv::Matx33f raw_rotation;
    cv::Rodrigues(raw_rvec, raw_rotation);

    const cv::Matx33f inverse_rotation = raw_rotation.t();

    const cv::Vec3f raw_pivot = CalculatePivot(local_focus_set);

    const float depth_scale = (face_roi.size.width + face_roi.size.height) * 0.5f / static_cast<float>(face_processor::MODEL_INPUT_SIZE);

    spatial_data.Filter(spatial_data.rvec, spatial_data.tvec, dt);

    cv::Matx33f filtered_rotation;
    cv::Rodrigues(spatial_data.rvec, filtered_rotation);

    for (size_t i = 0; i < face_processor::VERTEX_COUNT; ++i)
    {
        const cv::Vec3f local_point = ToLocalPoint(detector_result[i], face_roi);

        cv::Vec3f local = local_point - raw_pivot;

        local = inverse_rotation * local;
        local = filtered_rotation * local;

        const cv::Vec3f stabilized_local = local + raw_pivot;

        const cv::Point2f frame_point = TransformPoint(cv::Point2f {stabilized_local[0], stabilized_local[1]}, face_roi.localToFrame);

        face_points[i] = {frame_point.x, frame_point.y, stabilized_local[2] * depth_scale};
    }
}

const face_processor::VertexArray& face::FaceModel::GetFacePoints() const
{
    return face_points;
}

void face::FaceModel::UpdateSpatialData(const PointsSubset& work_set)
{
    const auto& measured_points = canonical_topology.GetStablePoints();

    std::array<cv::Point2f, face_mapping::kStablePoints.size()> image_points;

    for (size_t i = 0; i < work_set.size(); ++i)
    {
        image_points[i] = {work_set[i].x, work_set[i].y};
    }

    cv::solvePnP(
        measured_points,
        image_points,
        camera_data->GetCameraMatrix(),
        camera_data->GetCameraDistortion(),
        spatial_data.rvec,
        spatial_data.tvec,
        true,
        cv::SOLVEPNP_ITERATIVE
    );
}

cv::Point2f face::FaceModel::TransformPoint(const cv::Point2f& point, const cv::Matx23f& transform)
{
    return {
        transform(0, 0) * point.x + transform(0, 1) * point.y + transform(0, 2),

        transform(1, 0) * point.x + transform(1, 1) * point.y + transform(1, 2)
    };
}

cv::Point3f face::FaceModel::ToLocalPoint(const cv::Point3f& point, const FaceRoi& face_roi)
{
    const cv::Point2f local_point = TransformPoint(cv::Point2f {point.x, point.y}, face_roi.frameToLocal);

    return {local_point.x, local_point.y, point.z};
}
