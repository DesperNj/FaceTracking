#pragma once

#include <opencv2/core/types.hpp>
#include <types.hpp>

#include <Core/Window.hpp>
#include <opencv2/core/mat.hpp>

#include <array>
#include <memory>
#include <vector>

#include "ModelWrapper.hpp"

namespace litert
{
    class TensorBuffer;
    class CompiledModel;
    class Environment;
}

namespace image
{
    class FaceDetector : public ai::ModelWrapper
    {
        friend class core::Window;

        struct ModelRawResult
        {
            std::array<float, face_detector::ANCHORS_COUNT * 16> boxes {};
            std::array<float, face_detector::ANCHORS_COUNT> scores {};
        };

    public:
        FaceDetector();
        ~FaceDetector();

        bool InitModel(litert::Environment* env, const cv::Size2f& origin_frame_size);

        FaceRoi FindFace(cv::Mat& frame);

        static float IoU(const cv::Rect2f& a, const cv::Rect2f& b);

    private:
        bool DecodeFaceRoi(uint face_id, FaceRoi& output, cv::Rect2f& decoded_box) const;

        cv::Point2f ModelToOriginal(float x_norm, float y_norm) const;

        static bool UpdateRoiTransforms(FaceRoi& roi);

        void PrepareAnchors();

        static float CalculateScale(float min_scale, float max_scale, int stride_index, int num_strides);

        cv::Mat ResizeMat(const cv::Mat& input) const;

        ModelRawResult raw_model_result;

        std::vector<Anchor> canvas_anchors;

        bool face_valid {false};
    };
}
