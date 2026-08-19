#include <absl/types/span.h>
#include <ImageProcessing/FaceAggregator.hpp>
#include <ImageProcessing/Models/FaceProcessor.hpp>
#include <litert/cc/litert_common.h>
#include <litert/cc/litert_compiled_model.h>
#include <models.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace
{
    cv::Matx23f ToMatx23f(const cv::Mat& matrix)
    {
        CV_Assert(matrix.rows == 2 && matrix.cols == 3);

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

    cv::Point3f ApplyDeadZone(const cv::Point3f& current, const cv::Point3f& previous, float threshold)
    {
        const cv::Point3f delta = current - previous;
        const float distance = cv::norm(delta);

        if (distance <= threshold)
        {
            return previous;
        }

        const float corrected_distance = distance - threshold;
        return previous + delta * (corrected_distance / distance);
    }
}

image::FaceProcessor::~FaceProcessor() = default;

bool image::FaceProcessor::InitModel(litert::Environment* env, const cv::Size2f& origin_frame_size)
{
    auto mod = litert::CompiledModel::Create(*env, resources::kFaceLandmarksDetectior, litert::HwAccelerators::kCpu);

    if (!mod)
    {
        return false;
    }

    model = std::make_unique<litert::CompiledModel>(std::move(*mod));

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

    /*(void)origin_frame_size;*/

    input = std::move(*input_buffers);
    output = std::move(*output_buffers);

    return true;
}

bool image::FaceProcessor::UpdateRoiTransforms(FaceRoi& roi)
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
        roi.center - half_x - half_y,  // tl
        roi.center + half_x - half_y,  // tr
        roi.center - half_x + half_y   // bl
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

bool image::FaceProcessor::Run(const cv::Mat& origin, const FaceRoi& face_region, face_processor::VertexArray& output_buf, float dt)
{
    if (!model || input.empty() || output.size() < 2 || origin.empty())
    {
        return false;
    }

    if (face_region.size.width <= 0.0f || face_region.size.height <= 0.0f)
    {
        return false;
    }

    cv::Mat model_input;

    cv::warpAffine(
        origin,
        model_input,
        cv::Mat(face_region.frameToLocal),
        cv::Size {face_processor::MODEL_INPUT_SIZE, face_processor::MODEL_INPUT_SIZE},
        cv::INTER_LINEAR,
        cv::BORDER_REPLICATE
    );

    debug_image_input = model_input.clone();

    model_input.convertTo(model_input, CV_32FC3, 1.0 / 255.0);

    if (!model_input.isContinuous())
    {
        model_input = model_input.clone();
    }

    constexpr int kInputSize = 1 * face_processor::MODEL_INPUT_SIZE * face_processor::MODEL_INPUT_SIZE * 3;

    const float* input_data = model_input.ptr<float>();
    input[0].Write<float>(absl::MakeConstSpan(input_data, kInputSize));

    auto run_result = model->Run(input, output);
    if (!run_result)
    {
        return false;
    }

    ReadOutput(output_buf, face_region, dt);
    return true;
}

float image::FaceProcessor::GetModelConfidence() const
{
    return model_confidence;
}

cv::Point2f image::FaceProcessor::TransformPoint(const cv::Point2f& point, const cv::Matx23f& transform)
{
    return {
        transform(0, 0) * point.x + transform(0, 1) * point.y + transform(0, 2),

        transform(1, 0) * point.x + transform(1, 1) * point.y + transform(1, 2)
    };
}

void image::FaceProcessor::ReadOutput(face_processor::VertexArray& targ, const FaceRoi& face_region, float dt)
{
    (void)dt;

    auto memory = output[0].Lock(litert::TensorBuffer::LockMode::kRead);
    if (!memory)
    {
        return;
    }

    auto* output_memory = static_cast<float*>(*memory);

    for (std::size_t i = 0; i < face_processor::VERTEX_COUNT * SPACE_DIMENSIONS; i += 3)
    {
        const std::size_t point_id = i / 3;

        const cv::Point2f local_xy {output_memory[i], output_memory[i + 1]};
        const cv::Point2f frame_xy = TransformPoint(local_xy, face_region.localToFrame);
        const cv::Point3f frame_point {frame_xy.x, frame_xy.y, output_memory[i + 2]};

        targ[point_id] = ApplyDeadZone(frame_point, targ[point_id], 1.5f);
    }

    output[0].Unlock();

    auto out = output[1].Lock(litert::TensorBuffer::LockMode::kRead);
    if (!out)
    {
        return;
    }

    const float raw_score = *static_cast<const float*>(*out);
    model_confidence = 1.0f / (1.0f + std::exp(-raw_score));

    output[1].Unlock();
}
