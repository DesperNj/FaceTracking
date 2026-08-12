#include <ImageProcessing/Models/ModelWrapper.hpp>

const cv::Size2f& ai::ModelWrapper::GetInputSize() const
{
    return transform.model_input_size;
}
