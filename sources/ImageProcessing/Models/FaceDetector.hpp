#pragma once

#include <opencv2/core/types.hpp>
#include <types.hpp>

#include <Core/Window.hpp>
#include <Filtering/OneEuro.hpp>
#include <opencv2/core/mat.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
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
            // 8 points in 2D space: bbox + 6 keypoints.
            std::array<float, face_detector::ANCHORS_COUNT * 16> boxes {};
            std::array<float, face_detector::ANCHORS_COUNT> scores {};
        };

    public:
        FaceDetector();
        ~FaceDetector();

        bool InitModel(litert::Environment* env, const cv::Size2f& origin_frame_size);

        cv::Rect2f FindFace(cv::Mat& frame);

        inline static float IoU(const cv::Rect2f& a, const cv::Rect2f& b);

        inline bool DecodeFaceBox(uint anchor_id, cv::Rect2f& faces_output) const;

    private:
        void PrepareAnchors();

        static float CalculateScale(float min_scale, float max_scale, int stride_index, int num_strides);

        cv::Mat ResizeMat(const cv::Mat& input) const;

        ModelRawResult raw_model_result;

        std::vector<Anchor> canvas_anchors;

        bool face_valid {false};
    };
}
