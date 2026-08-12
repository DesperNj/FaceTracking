#pragma once
#include <types.hpp>

#include <opencv2/core/mat.hpp>

#include <string>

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

        bool Run(const cv::Mat& origin, const cv::Rect2f& face_region, face_processor::VertexArray& output_buf, float dt);

        cv::Mat debug_image_input;

        float GetModelConfidence() const;

    private:
        void ReadOutput(face_processor::VertexArray& targ, float dt);

    private:
        float model_confidence = 0.f;
    };
}
