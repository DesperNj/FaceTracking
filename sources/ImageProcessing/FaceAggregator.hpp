#pragma once
#include <types.hpp>

#include <Core/Window.hpp>
#include <Filtering/RoiFilter.hpp>
#include <Filtering/TranslationFilter.hpp>
#include <ImageProcessing/Models/FaceDetector.hpp>
#include <ImageProcessing/Models/FaceProcessor.hpp>
#include <opencv2/core.hpp>
#include <opencv2/core/mat.hpp>
#include <VideoCapture/Calibrator.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "Face.hpp"
#include "FaceModel.hpp"
#include "Models/FaceBlendshape.hpp"

namespace litert
{
    class CompiledModel;
}

namespace image
{
    class FaceAggregator
    {
        friend class core::Window;

    public:
        FaceAggregator();
        ~FaceAggregator();

        bool Init();

        void ProcessMat(cv::Mat& source, float dt);

        void UpdateFrameSize(const cv::Size2f& size);

        int reset_count = 0;

    private:
        bool IsRoiValid();

        void UpdateFaceRoi(const FaceRoi& face_region, float dt);

        static cv::Point2f TransformPoint(const cv::Point2f& point, const cv::Matx23f& transform);

        static bool HasValidRoi(const FaceRoi& roi);

    private:
        std::unique_ptr<FaceDetector> face_detector;
        std::unique_ptr<FaceProcessor> face_processor;
        std::unique_ptr<FaceBlendshape> face_blendshape;

        std::unique_ptr<filter::RoiFilter> roi_filter;

        face_blendshape::BlendshapesArray face_blendshapes;

        cv::Size2f frame_size;

        std::unique_ptr<litert::Environment> local_env;

        FaceRoi face_roi;

        face_processor::VertexArray face_vertex {};

        video::Calibrator camera_calibrator;

        cv::Mat output_image;

        face::FaceModel face_model;
    };
}
