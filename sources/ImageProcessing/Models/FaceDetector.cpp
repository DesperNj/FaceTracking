#include <ImageProcessing/Models/FaceDetector.hpp>
#include <litert/cc/litert_common.h>
#include <litert/cc/litert_compiled_model.h>
#include <models.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ranges>

using namespace image;

namespace
{
    constexpr float error_threshold = 0.6f;
    float raw_error_threshold = std::log(error_threshold / (1.f - error_threshold));

    constexpr int INPUT_WIDTH = 128;
    constexpr int INPUT_HEIGHT = 128;
}

FaceDetector::FaceDetector()
{
}

FaceDetector::~FaceDetector() = default;

bool FaceDetector::InitModel(litert::Environment* env, const cv::Size2f& origin_frame_size)
{
    auto mod = litert::CompiledModel::Create(*env, resources::kBlazeFaceShortRange, litert::HwAccelerators::kCpu);
    if (!mod)
    {
        return false;
    }

    model = std::make_unique<litert::CompiledModel>(std::move(*mod));
    PrepareAnchors();

    auto input_buffers = model->CreateInputBuffers();
    if (!input_buffers)
    {
        return false;
    }

    auto output_buffers = model->CreateOutputBuffers();
    if (!output_buffers)
    {
        return false;
    }

    transform.original_frame_size = origin_frame_size;
    transform.model_input_size = {INPUT_WIDTH, INPUT_HEIGHT};
    auto scale_x = transform.model_input_size.width / transform.original_frame_size.width;
    auto scale_y = transform.model_input_size.height / transform.original_frame_size.height;
    transform.scale = std::min(scale_x, scale_y);

    auto resized_width = transform.original_frame_size.width * transform.scale;
    auto resized_height = transform.original_frame_size.height * transform.scale;
    transform.pad_x = (transform.model_input_size.width - resized_width) / 2;
    transform.pad_y = (transform.model_input_size.height - resized_height) / 2;

    input = std::move(*input_buffers);
    output = std::move(*output_buffers);
    return true;
}

cv::Rect2f FaceDetector::FindFace(cv::Mat& frame)
{
    face_valid = false;

    if (!model || input.empty() || output.size() < 2)
    {
        return {};
    }
    cv::Mat resized = ResizeMat(frame);
    resized.convertTo(resized, CV_32FC3, 1.0 / 127.5, -1.0);

    if (!resized.isContinuous())
    {
        resized = resized.clone();
    }

    constexpr int kInputSize = 1 * INPUT_WIDTH * INPUT_HEIGHT * 3;
    const float* input_data = resized.ptr<float>();

    input[0].Write<float>(absl::MakeConstSpan(input_data, kInputSize));

    auto run_result = model->Run(input, output);
    if (!run_result)
    {
        return {};
    }

    output[0].Read<float>(absl::MakeSpan(raw_model_result.boxes));
    output[1].Read<float>(absl::MakeSpan(raw_model_result.scores));

    std::vector<uint> possible_faces;
    possible_faces.reserve(raw_model_result.scores.size());

    for (uint i = 0; i < raw_model_result.scores.size(); ++i)
    {
        if (raw_model_result.scores[i] >= raw_error_threshold)
        {
            possible_faces.emplace_back(i);
        }
    }

    std::ranges::sort(
        possible_faces,
        [&](uint right, uint left)
        {
            return raw_model_result.scores[right] > raw_model_result.scores[left];
        }
    );

    if (possible_faces.empty())
    {
        return {};
    }

    cv::Rect2f ret;
    bool has_face = false;
    for (const uint anchor_id : possible_faces)
    {
        has_face |= DecodeFaceBox(anchor_id, ret);
    }

    face_valid = true;
    return ret;
}

float FaceDetector::IoU(const cv::Rect2f& a, const cv::Rect2f& b)
{
    const float inter_area = (a & b).area();

    if (inter_area <= 0.0f)
    {
        return 0.0f;
    }

    const float union_area = a.area() + b.area() - inter_area;

    if (union_area <= 0.0f)
    {
        return 0.0f;
    }

    return inter_area / union_area;
}

bool FaceDetector::DecodeFaceBox(uint face_id, cv::Rect2f& faces_output) const
{
    constexpr float x_scale = 128.0f;
    constexpr float y_scale = 128.0f;
    constexpr float w_scale = 128.0f;
    constexpr float h_scale = 128.0f;

    constexpr int kValuesPerBox = 16;

    if (face_id >= canvas_anchors.size())
    {
        return false;
    }

    const size_t box_base = static_cast<size_t>(face_id) * kValuesPerBox;

    if (box_base + 15 >= raw_model_result.boxes.size())
    {
        return false;
    }

    if (face_id >= raw_model_result.scores.size())
    {
        return false;
    }

    const auto& raw_box = raw_model_result.boxes;
    const auto& anchor = canvas_anchors[face_id];

    const float raw_score = raw_model_result.scores[face_id];
    const float score = 1.0f / (1.0f + std::exp(-raw_score));

    // 1. Decode bbox у normalized model coordinates [0..1]
    const float x_center = raw_box[box_base + 0] / x_scale * anchor.w + anchor.x_center;

    const float y_center = raw_box[box_base + 1] / y_scale * anchor.h + anchor.y_center;

    const float w = raw_box[box_base + 2] / w_scale * anchor.w;

    const float h = raw_box[box_base + 3] / h_scale * anchor.h;

    const float x_min = x_center - w * 0.5f;
    const float y_min = y_center - h * 0.5f;
    const float x_max = x_center + w * 0.5f;
    const float y_max = y_center + h * 0.5f;

    auto modelToOriginal = [this](float x_norm, float y_norm) -> cv::Point2f
    {
        const float model_x = x_norm * static_cast<float>(transform.model_input_size.width);

        const float model_y = y_norm * static_cast<float>(transform.model_input_size.height);

        const float original_x = (model_x - transform.pad_x) / transform.scale;

        const float original_y = (model_y - transform.pad_y) / transform.scale;

        return {original_x, original_y};
    };

    const cv::Point2f p0 = modelToOriginal(x_min, y_min);
    const cv::Point2f p1 = modelToOriginal(x_max, y_max);

    cv::Rect2f box(p0.x, p0.y, p1.x - p0.x, p1.y - p0.y);

    const cv::Rect2f image_rect(
        0.0f, 0.0f, static_cast<float>(transform.original_frame_size.width), static_cast<float>(transform.original_frame_size.height)
    );

    box = box & image_rect;

    if (box.width <= 0.0f || box.height <= 0.0f)
    {
        return false;
    }

    if (IoU(box, faces_output) >= 0.9f)
    {
        return false;
    }

    faces_output = box;
    return true;
}

float FaceDetector::CalculateScale(float min_scale, float max_scale, int stride_index, int num_strides)
{
    if (num_strides == 1)
    {
        return (min_scale + max_scale) * 0.5f;
    }

    return min_scale + (max_scale - min_scale) * static_cast<float>(stride_index) / static_cast<float>(num_strides - 1);
}

cv::Mat FaceDetector::ResizeMat(const cv::Mat& input) const
{
    cv::Mat ret = cv::Mat(transform.model_input_size, CV_8UC3, cv::Scalar(0, 0, 0));
    auto input_size = input.size();
    cv::Size2f scaled = {input_size.width * transform.scale, input_size.height * transform.scale};
    cv::Mat resized_buffer;
    cv::resize(input, resized_buffer, scaled);

    resized_buffer.copyTo(ret(cv::Rect(transform.pad_x, transform.pad_y, scaled.width, scaled.height)));

    return ret;
}

void FaceDetector::PrepareAnchors()
{
    constexpr int num_layers = 4;

    const int strides[num_layers] = {8, 16, 16, 16};

    constexpr float min_scale = 0.1484375f;
    constexpr float max_scale = 0.75f;

    constexpr float anchor_offset_x = 0.5f;
    constexpr float anchor_offset_y = 0.5f;

    constexpr float interpolated_scale_aspect_ratio = 1.0f;
    constexpr bool fixed_anchor_size = true;
    canvas_anchors.clear();
    canvas_anchors.reserve(face_detector::ANCHORS_COUNT);

    int layer_id = 0;

    while (layer_id < num_layers)
    {
        std::vector<float> anchor_heights;
        std::vector<float> anchor_widths;
        std::vector<float> aspect_ratios;
        std::vector<float> scales;

        int last_same_stride_layer = layer_id;

        while (last_same_stride_layer < num_layers && strides[last_same_stride_layer] == strides[layer_id])
        {
            const float scale = CalculateScale(min_scale, max_scale, last_same_stride_layer, num_layers);

            aspect_ratios.push_back(1.0f);
            scales.push_back(scale);

            if (interpolated_scale_aspect_ratio > 0.0f)
            {
                const float scale_next = last_same_stride_layer == num_layers - 1
                                           ? 1.0f
                                           : CalculateScale(min_scale, max_scale, last_same_stride_layer + 1, num_layers);

                scales.push_back(std::sqrt(scale * scale_next));
                aspect_ratios.push_back(interpolated_scale_aspect_ratio);
            }

            ++last_same_stride_layer;
        }

        for (size_t i = 0; i < aspect_ratios.size(); ++i)
        {
            const float ratio_sqrt = std::sqrt(aspect_ratios[i]);

            anchor_heights.push_back(scales[i] / ratio_sqrt);
            anchor_widths.push_back(scales[i] * ratio_sqrt);
        }

        const int stride = strides[layer_id];

        const int feature_map_height = static_cast<int>(std::ceil(1.0f * INPUT_HEIGHT / stride));

        const int feature_map_width = static_cast<int>(std::ceil(1.0f * INPUT_WIDTH / stride));

        for (int y = 0; y < feature_map_height; ++y)
        {
            for (int x = 0; x < feature_map_width; ++x)
            {
                for (size_t anchor_id = 0; anchor_id < anchor_heights.size(); ++anchor_id)
                {
                    Anchor anchor;

                    anchor.x_center = (static_cast<float>(x) + anchor_offset_x) / static_cast<float>(feature_map_width);

                    anchor.y_center = (static_cast<float>(y) + anchor_offset_y) / static_cast<float>(feature_map_height);

                    anchor.w = 1.0f;
                    anchor.h = 1.0f;

                    canvas_anchors.push_back(anchor);
                }
            }
        }

        layer_id = last_same_stride_layer;
    }

    assert(canvas_anchors.size() == face_detector::ANCHORS_COUNT);
}
