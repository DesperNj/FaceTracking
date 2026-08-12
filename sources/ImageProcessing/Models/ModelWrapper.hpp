#pragma once
#include <types.hpp>

namespace litert
{
    class CompiledModel;
    class TensorBuffer;
}

namespace ai
{
    class ModelWrapper
    {
    public:
        const cv::Size2f& GetInputSize() const;
    protected:
        std::unique_ptr<litert::CompiledModel> model {nullptr};
        std::vector<litert::TensorBuffer> input;
        std::vector<litert::TensorBuffer> output;

        InputTransform transform;
    };
}
