#include <ImageProcessing/Models/FaceBlendshape.hpp>
#include <litert/cc/litert_common.h>
#include <litert/cc/litert_compiled_model.h>
#include <models.h>

using namespace image;

FaceBlendshape::FaceBlendshape() {}

bool FaceBlendshape::InitModel(litert::Environment* env)
{
    auto mod = litert::CompiledModel::Create(*env, resources::kFaceBlendshape, litert::HwAccelerators::kCpu);
    if (!mod)
    {
        return false;
    }

    auto input_buffers = mod->CreateInputBuffers();
    if (!input_buffers)
    {
        return false;
    }

    auto output_buffers = mod->CreateOutputBuffers();
    if (!output_buffers)
    {
        return false;
    }

    model = std::make_unique<litert::CompiledModel>(std::move(*mod));
    input = std::move(*input_buffers);
    output = std::move(*output_buffers);
    return true;
}

bool FaceBlendshape::Run(const face_processor::VertexArray& face_processor_results, face_blendshape::BlendshapesArray& output_buf)
{
    if (!model)
    {
        return false;
    }

    FillInputBuffer(face_processor_results);

    auto run_result = model->Run(input, output);
    if (!run_result)
    {
        return false;
    }

    output[0].Read<float>(absl::MakeSpan(output_buf));
    return true;
}

void FaceBlendshape::FillInputBuffer(const face_processor::VertexArray& face_processor_results)
{
    auto memory = input[0].Lock(litert::TensorBuffer::LockMode::kWrite);

    if (!memory)
    {
        return;
    }

    auto* input_memory = static_cast<float*>(*memory);

    std::size_t memory_idx = 0;
    for (auto index : face_landmark_indices)
    {
        input_memory[memory_idx++] = face_processor_results[index].x;
        input_memory[memory_idx++] = face_processor_results[index].y;
    }

    input[0].Unlock();
}
