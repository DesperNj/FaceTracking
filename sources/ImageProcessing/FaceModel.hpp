#pragma once
#include <opencv2/core/types.hpp>
#include <types.hpp>

#include <Filtering/TranslationFilter.hpp>
#include <VideoCapture/Calibrator.hpp>

#include "Face.hpp"

namespace face
{
    class FaceModel
    {
        struct RigidAlignment
        {
            cv::Matx33f rotation = cv::Matx33f::eye();
            cv::Vec3f translation {0.0f, 0.0f, 0.0f};
            cv::Vec3f rvec {0.0f, 0.0f, 0.0f};
            double rmsError = 0.0;
        };

        using PointsSubset = std::array<cv::Point3f, face_mapping::kStablePoints.size()>;

    public:
        void Init(video::Calibrator* calibrator);

        cv::Point3f CalculatePivot(const PointsSubset& points) const;

        void UpdateModel(const face_processor::VertexArray& detector_result, const FaceRoi& face_roi, float dt);

        const face_processor::VertexArray& GetFacePoints() const;

    private:
        void UpdateSpatialData(const PointsSubset& work_set);

        static cv::Point2f TransformPoint(const cv::Point2f& point, const cv::Matx23f& transform);

        static cv::Point3f ToLocalPoint(const cv::Point3f& point, const FaceRoi& face_roi);

    private:
        video::Calibrator* camera_data = nullptr;

        filter::OneEuroFilter<cv::Point3f> face_pivot {0.5f, 2.f};

        face::FaceTopology canonical_topology;

        filter::FaceSpatialData spatial_data;

        face_processor::VertexArray face_points;
    };
}
