#include <ImageProcessing/FaceAggregator.hpp>
#include <ImageProcessing/Models/FaceProcessor.hpp>
#include <litert/cc/litert_common.h>
#include <litert/cc/litert_compiled_model.h>
#include <models.h>
#include <opencv2/imgproc.hpp>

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

    transform.original_frame_size = origin_frame_size;
    transform.model_input_size = {face_processor::MODEL_INPUT_SIZE, face_processor::MODEL_INPUT_SIZE};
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

bool image::FaceProcessor::Run(const cv::Mat& origin, const cv::Rect2f& face_region, face_processor::VertexArray& output_buf, float dt)
{
    if (!model || input.empty() || output.size() < 2)
    {
        return false;
    }

    cv::Mat resized;
    cv::resize(origin(face_region), resized, cv::Size {face_processor::MODEL_INPUT_SIZE, face_processor::MODEL_INPUT_SIZE});

    debug_image_input = resized;

    resized.convertTo(resized, CV_32FC3, 1.0 / 255);

    if (!resized.isContinuous())
    {
        resized = resized.clone();
    }

    constexpr int kInputSize = 1 * face_processor::MODEL_INPUT_SIZE * face_processor::MODEL_INPUT_SIZE * 3;

    const float* input_data = resized.ptr<float>();

    input[0].Write<float>(absl::MakeConstSpan(input_data, kInputSize));

    auto run_result = model->Run(input, output);
    if (!run_result)
    {
        return false;
    }
    ReadOutput(output_buf, dt);
    return true;
}

float image::FaceProcessor::GetModelConfidence() const
{
    return model_confidence;
}

cv::Point3f ApplyDeadZone(const cv::Point3f& current, const cv::Point3f& previous, float threshold)
{
    const cv::Point3f delta = current - previous;
    const float distance = cv::norm(delta);

    if (distance <= threshold)
    {
        return previous;
    }

    const float correctedDistance = distance - threshold;

    return previous + delta * (correctedDistance / distance);
}

void image::FaceProcessor::ReadOutput(face_processor::VertexArray& targ, float dt)
{
    auto memory = output[0].Lock(litert::TensorBuffer::LockMode::kRead);

    if (!memory)
    {
        return;
    }

    auto* output_memory = static_cast<float*>(*memory);

    for (std::size_t i = 0; i < face_processor::VERTEX_COUNT * SPACE_DIMENSIONS; i += 3)
    {
        const auto point_id = i / 3;
        const cv::Point3f point {output_memory[i], output_memory[i + 1], output_memory[i + 2]};

        auto px = ApplyDeadZone(point, targ[point_id], 1.5f);
        targ[point_id] = px;
    }

    output[0].Unlock();

    auto out = output[1].Lock(litert::TensorBuffer::LockMode::kRead);

    const float rawScore = *static_cast<const float*>(*out);

    model_confidence = 1.0f / (1.0f + std::exp(-rawScore));

    output[1].Unlock();
}
