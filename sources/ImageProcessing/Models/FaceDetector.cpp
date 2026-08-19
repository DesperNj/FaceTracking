#include <ImageProcessing/Models/FaceDetector.hpp>
#include <litert/cc/litert_common.h>
#include <litert/cc/litert_compiled_model.h>
#include <models.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <ranges>

using namespace image;

namespace
{
    constexpr float error_threshold = 0.6f;
    const float raw_error_threshold = std::log(error_threshold / (1.0f - error_threshold));

    constexpr int INPUT_WIDTH = 128;
    constexpr int INPUT_HEIGHT = 128;
    constexpr float ROI_SCALE = 2.0f;

    cv::Matx23f ToMatx23f(const cv::Mat& matrix)
    {
        cv::Mat matrix32f;
        matrix.convertTo(matrix32f, CV_32F);

        return {
            matrix32f.at<float>(0, 0),
            matrix32f.at<float>(0, 1),
            matrix32f.at<float>(0, 2),
            matrix32f.at<float>(1, 0),
            matrix32f.at<float>(1, 1),
            matrix32f.at<float>(1, 2)
        };
    }
}

FaceDetector::FaceDetector() = default;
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

    const float scale_x = transform.model_input_size.width / transform.original_frame_size.width;
    const float scale_y = transform.model_input_size.height / transform.original_frame_size.height;
    transform.scale = std::min(scale_x, scale_y);

    const float resized_width = transform.original_frame_size.width * transform.scale;
    const float resized_height = transform.original_frame_size.height * transform.scale;

    transform.pad_x = (transform.model_input_size.width - resized_width) * 0.5f;
    transform.pad_y = (transform.model_input_size.height - resized_height) * 0.5f;

    input = std::move(*input_buffers);
    output = std::move(*output_buffers);

    return true;
}

FaceRoi FaceDetector::FindFace(cv::Mat& frame)
{
    face_valid = false;

    if (!model || input.empty() || output.size() < 2 || frame.empty())
    {
        return {};
    }

    cv::Mat resized = ResizeMat(frame);
    resized.convertTo(resized, CV_32FC3, 1.0 / 127.5, -1.0);

    if (!resized.isContinuous())
    {
        resized = resized.clone();
    }

    constexpr int kInputSize = INPUT_WIDTH * INPUT_HEIGHT * 3;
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
        [&](uint left, uint right)
        {
            return raw_model_result.scores[left] > raw_model_result.scores[right];
        }
    );

    cv::Rect2f accepted_box;
    bool has_accepted_box = false;

    for (const uint anchor_id : possible_faces)
    {
        FaceRoi candidate;
        cv::Rect2f candidate_box;

        if (!DecodeFaceRoi(anchor_id, candidate, candidate_box))
        {
            continue;
        }

        if (has_accepted_box && IoU(candidate_box, accepted_box) >= 0.9f)
        {
            continue;
        }

        face_valid = true;
        return candidate;
    }

    return {};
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

bool FaceDetector::DecodeFaceRoi(uint face_id, FaceRoi& output, cv::Rect2f& decoded_box) const
{
    constexpr float x_scale = 128.0f;
    constexpr float y_scale = 128.0f;
    constexpr float w_scale = 128.0f;
    constexpr float h_scale = 128.0f;
    constexpr int kValuesPerBox = 16;

    if (face_id >= canvas_anchors.size() || face_id >= raw_model_result.scores.size())
    {
        return false;
    }

    const size_t box_base = static_cast<size_t>(face_id) * kValuesPerBox;

    if (box_base + kValuesPerBox - 1 >= raw_model_result.boxes.size())
    {
        return false;
    }

    const auto& raw_box = raw_model_result.boxes;
    const auto& anchor = canvas_anchors[face_id];

    const float x_center = raw_box[box_base] / x_scale * anchor.w + anchor.x_center;
    const float y_center = raw_box[box_base + 1] / y_scale * anchor.h + anchor.y_center;
    const float width = raw_box[box_base + 2] / w_scale * anchor.w;
    const float height = raw_box[box_base + 3] / h_scale * anchor.h;

    const cv::Point2f p0 = ModelToOriginal(x_center - width * 0.5f, y_center - height * 0.5f);

    const cv::Point2f p1 = ModelToOriginal(x_center + width * 0.5f, y_center + height * 0.5f);

    decoded_box = {p0.x, p0.y, p1.x - p0.x, p1.y - p0.y};

    if (decoded_box.width <= 0.0f || decoded_box.height <= 0.0f)
    {
        return false;
    }

    const float right_eye_x = raw_box[box_base + 4] / x_scale * anchor.w + anchor.x_center;
    const float right_eye_y = raw_box[box_base + 5] / y_scale * anchor.h + anchor.y_center;
    const float left_eye_x = raw_box[box_base + 6] / x_scale * anchor.w + anchor.x_center;
    const float left_eye_y = raw_box[box_base + 7] / y_scale * anchor.h + anchor.y_center;

    const cv::Point2f right_eye = ModelToOriginal(right_eye_x, right_eye_y);
    const cv::Point2f left_eye = ModelToOriginal(left_eye_x, left_eye_y);

    const cv::Point2f eye_direction = left_eye - right_eye;

    const float rotation = std::atan2(eye_direction.y, eye_direction.x) * 180.0f / static_cast<float>(CV_PI);

    const float side = std::max(decoded_box.width, decoded_box.height) * ROI_SCALE;

    output.center = {decoded_box.x + decoded_box.width * 0.5f, decoded_box.y + decoded_box.height * 0.5f};
    output.size = {side, side};
    output.rotation = rotation;

    return UpdateRoiTransforms(output);
}

cv::Point2f FaceDetector::ModelToOriginal(float x_norm, float y_norm) const
{
    const float model_x = x_norm * static_cast<float>(transform.model_input_size.width);
    const float model_y = y_norm * static_cast<float>(transform.model_input_size.height);

    return {(model_x - transform.pad_x) / transform.scale, (model_y - transform.pad_y) / transform.scale};
}

bool FaceDetector::UpdateRoiTransforms(FaceRoi& roi)
{
    if (roi.size.width <= 0.0f || roi.size.height <= 0.0f)
    {
        return false;
    }

    constexpr float local_width = static_cast<float>(face_processor::MODEL_INPUT_SIZE);
    constexpr float local_height = static_cast<float>(face_processor::MODEL_INPUT_SIZE);

    const float radians = roi.rotation * static_cast<float>(CV_PI) / 180.0f;

    const cv::Point2f x_axis {std::cos(radians), std::sin(radians)};

    const cv::Point2f y_axis {-std::sin(radians), std::cos(radians)};

    const cv::Point2f half_x = x_axis * (roi.size.width * 0.5f);
    const cv::Point2f half_y = y_axis * (roi.size.height * 0.5f);

    const std::array<cv::Point2f, 3> frame_points {
        roi.center - half_x - half_y, roi.center + half_x - half_y, roi.center - half_x + half_y
    };

    const std::array<cv::Point2f, 3> local_points {
        cv::Point2f {0.0f,        0.0f        },
         cv::Point2f {local_width, 0.0f        },
         cv::Point2f {0.0f,        local_height}
    };

    const cv::Mat frame_to_local = cv::getAffineTransform(frame_points.data(), local_points.data());

    cv::Mat local_to_frame;
    cv::invertAffineTransform(frame_to_local, local_to_frame);

    roi.frameToLocal = ToMatx23f(frame_to_local);
    roi.localToFrame = ToMatx23f(local_to_frame);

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

    const cv::Size input_size = input.size();

    const cv::Size2f scaled {input_size.width * transform.scale, input_size.height * transform.scale};

    cv::Mat resized_buffer;
    cv::resize(input, resized_buffer, scaled);

    resized_buffer.copyTo(ret(cv::Rect(
        static_cast<int>(transform.pad_x),
        static_cast<int>(transform.pad_y),
        static_cast<int>(scaled.width),
        static_cast<int>(scaled.height)
    )));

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

        const int feature_map_height = static_cast<int>(std::ceil(static_cast<float>(INPUT_HEIGHT) / stride));

        const int feature_map_width = static_cast<int>(std::ceil(static_cast<float>(INPUT_WIDTH) / stride));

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
