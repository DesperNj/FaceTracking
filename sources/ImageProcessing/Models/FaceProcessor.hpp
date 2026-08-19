#pragma once
#include <opencv2/core/types.hpp>
#include <types.hpp>

#include <opencv2/core/mat.hpp>

#include <memory>

#include "ModelWrapper.hpp"

namespace litert
{
    class Environment;
    class TensorBuffer;
    class CompiledModel;
}

namespace image
{
    class FaceProcessor : public ai::ModelWrapper
    {
    public:
        ~FaceProcessor();

        bool InitModel(litert::Environment* env, const cv::Size2f& origin_frame_size);

        bool Run(const cv::Mat& origin, const FaceRoi& face_region, face_processor::VertexArray& output_buf, float dt);

        // Recomputes frameToLocal/localToFrame from center/size/rotation.
        // Positive rotation follows image coordinates (visually clockwise because Y points down).
        static bool UpdateRoiTransforms(FaceRoi& roi);

        cv::Mat debug_image_input;

        float GetModelConfidence() const;

    private:
        void ReadOutput(face_processor::VertexArray& targ, const FaceRoi& face_region, float dt);

        static cv::Point2f TransformPoint(const cv::Point2f& point, const cv::Matx23f& transform);

    private:
        float model_confidence = 0.f;
    };
}
