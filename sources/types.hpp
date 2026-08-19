#pragma once
#include <opencv2/core/types.hpp>

#include <opencv2/calib3d.hpp>

#include <array>

#define FACE_BLENDSHAPE_LIST(X) \
    X(browDownLe)               \
    X(browDownRight)            \
    X(browInnerUp)              \
    X(browOuterUpLe)            \
    X(browOuterUpRight)         \
    X(cheekPu)                  \
    X(cheekSquintLe)            \
    X(cheekSquintRight)         \
    X(eyeBlinkLe)               \
    X(eyeBlinkRight)            \
    X(eyeLookDownLe)            \
    X(eyeLookDownRight)         \
    X(eyeLookInLe)              \
    X(eyeLookInRight)           \
    X(eyeLookOutLe)             \
    X(eyeLookOutRight)          \
    X(eyeLookUpLe)              \
    X(eyeLookUpRight)           \
    X(eyeSquintLe)              \
    X(eyeSquintRight)           \
    X(eyeWideLe)                \
    X(eyeWideRight)             \
    X(jawForward)               \
    X(jawLe)                    \
    X(jawOpen)                  \
    X(jawRight)                 \
    X(mouthClose)               \
    X(mouthDimpleLe)            \
    X(mouthDimpleRight)         \
    X(mouthFrownLe)             \
    X(mouthFrownRight)          \
    X(mouthFunnel)              \
    X(mouthLe)                  \
    X(mouthLowerDownLe)         \
    X(mouthLowerDownRight)      \
    X(mouthPressLe)             \
    X(mouthPressRight)          \
    X(mouthPucker)              \
    X(mouthRight)               \
    X(mouthRollLower)           \
    X(mouthRollUpper)           \
    X(mouthShrugLower)          \
    X(mouthShrugUpper)          \
    X(mouthSmileLe)             \
    X(mouthSmileRight)          \
    X(mouthStretchLe)           \
    X(mouthStretchRight)        \
    X(mouthUpperUpLe)           \
    X(mouthUpperUpRight)        \
    X(noseSneerLe)              \
    X(noseSneerRight)           \
    X(tongueOut)

struct Face
{
    cv::Rect2f box;
    std::array<cv::Point2f, 6> keypoints;
    float score = 0.0f;
};

struct InputTransform
{
    cv::Rect2f roi_on_original_frame;

    cv::Size2f original_frame_size;
    cv::Size2f model_input_size;

    float scale = 1.0f;
    float pad_x = 0.0f;
    float pad_y = 0.0f;

    cv::Size2f pad;
};

struct Anchor
{
    float x_center = 0.0f;
    float y_center = 0.0f;
    float w = 1.0f;
    float h = 1.0f;
};

enum class FaceBlendshape_t
{
#define DEFINE_ENUM(name) name,
    FACE_BLENDSHAPE_LIST(DEFINE_ENUM)
#undef DEFINE_ENUM
};

struct FaceRoi
{
    cv::Point2f center;
    cv::Size2f size;
    float rotation;

    cv::Matx23f frameToLocal;
    cv::Matx23f localToFrame;
};

constexpr inline size_t SPACE_DIMENSIONS = 3;

namespace face_detector
{
    constexpr inline size_t ANCHORS_COUNT = 896;
}

namespace face_processor
{
    constexpr inline size_t MODEL_INPUT_SIZE = 256;
    constexpr inline size_t VERTEX_COUNT = 478;
    using VertexArray = std::array<cv::Point3f, VERTEX_COUNT>;

}

// https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Blendshape%20V2.pdf
namespace face_blendshape
{
    constexpr inline size_t INPUT_LANDMARKS_COUNT = 146;
    constexpr inline size_t BLENDSHAPES_COUNT = 52;
    using BlendshapesArray = std::array<float, BLENDSHAPES_COUNT>;

    constexpr std::string ToString(FaceBlendshape_t color)
    {
        switch (color)
        {
#define DEFINE_STRING(name)       \
    case FaceBlendshape_t::name : \
        return #name;
            FACE_BLENDSHAPE_LIST(DEFINE_STRING)
#undef DEFINE_STRING
        default :
            return "";
        }
    }
}
