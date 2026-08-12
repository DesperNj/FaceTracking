#pragma once

#include <types.hpp>

#define COL32(R, G, B, A) (((unsigned)(A) << 24) | ((unsigned)(B) << 16) | ((unsigned)(G) << 8) | ((unsigned)(R) << 0))

namespace face_mapping
{
    enum class FaceRegion : std::uint8_t
    {
        LeftEyeContour,
        RightEyeContour,
        LeftIris,
        RightIris,
        LeftEyebrow,
        RightEyebrow,
        Nose,
        Mouth,
        Jawline,
        Forehead,
        LeftCheek,
        RightCheek,
        Default,
        count,
        invalid = 255
    };

    struct RegionData
    {
        float min_cutoff = 1.f;
        float beta = 0.02f;
        float derivative_cutoff = 1.f;
        unsigned color;
        bool enabled;
    };

    inline constexpr std::array<RegionData, static_cast<std::size_t>(FaceRegion::count)> kRegions {
        // LeftEyeContour
        RegionData {.min_cutoff = 0.7f, .beta = 0.08f, .derivative_cutoff = 1.f, .color = COL32(0,   255, 0,   255), .enabled = true},
        // RightEyeContour
        RegionData {.min_cutoff = 0.7f, .beta = 0.08f, .derivative_cutoff = 1.f, .color = COL32(0,   255, 0,   255), .enabled = true},
        // LeftIris
        RegionData {.min_cutoff = 0.7f, .beta = 0.08f, .derivative_cutoff = 1.f, .color = COL32(255, 0,   0,   255), .enabled = true},
        // RightIris
        RegionData {.min_cutoff = 0.7f, .beta = 0.08f, .derivative_cutoff = 1.f, .color = COL32(255, 0,   0,   255), .enabled = true},
        // LeftEyebrow
        RegionData {.min_cutoff = 0.7f, .beta = 0.08f, .derivative_cutoff = 1.f, .color = COL32(0,   0,   0,   255), .enabled = true},
        // RightEyebrow
        RegionData {.min_cutoff = 0.7f, .beta = 0.08f, .derivative_cutoff = 1.f, .color = COL32(0,   0,   0,   255), .enabled = true},
        // Nose
        RegionData {.min_cutoff = 0.7f, .beta = 0.08f, .derivative_cutoff = 1.f, .color = COL32(255, 0,   0,   255), .enabled = true},
        // Mouth
        RegionData {.min_cutoff = 0.7f, .beta = 0.08f, .derivative_cutoff = 1.f, .color = COL32(255, 0,   255, 255), .enabled = true},
        // Jawline
        RegionData {.min_cutoff = 0.7f, .beta = 0.08f, .derivative_cutoff = 1.f, .color = COL32(0,   0,   255, 255), .enabled = true},
        // Forehead
        RegionData {.min_cutoff = 0.7f, .beta = 0.08f, .derivative_cutoff = 1.f, .color = COL32(255, 0,   255, 255), .enabled = true},
        // LeftCheek
        RegionData {.min_cutoff = 0.7f, .beta = 0.08f, .derivative_cutoff = 1.f, .color = COL32(255, 255, 0,   255), .enabled = true},
        // RightCheek
        RegionData {.min_cutoff = 0.7f, .beta = 0.08f, .derivative_cutoff = 1.f, .color = COL32(255, 255, 0,   255), .enabled = true},
        // Default
        RegionData {.min_cutoff = 0.7f, .beta = 0.08f, .derivative_cutoff = 1.f, .color = COL32(255, 255, 255, 255), .enabled = true},
    };

    constexpr void Assign(std::array<FaceRegion, face_processor::VERTEX_COUNT>& map, FaceRegion region, std::initializer_list<int> indexes)
    {
        for (const int index : indexes)
        {
            if (index < 0 || static_cast<std::size_t>(index) >= map.size())
            {
                throw "Landmark index is out of range";
            }

            auto& current = map[static_cast<std::size_t>(index)];

            if (current != FaceRegion::invalid)
            {
                throw "Landmark belongs to multiple regions";
            }

            current = region;
        }
    }

    enum PopularLandmarks : int
    {
        LeftEyeOuterCorner = 33,
        LeftEyeInnerCorner = 133,
        LeftEyeCenter = 468,

        LeftEyebrowOuter = 70,
        LeftEyebrowInner = 107,
        LeftEyebrowPeak = 52,

        RightEyebrowOuter = 300,
        RightEyebrowInner = 336,
        RightEyebrowPeak = 282,

        RightEyeOuterCorner = 263,
        RightEyeInnerCorner = 362,
        RightEyeCenter = 473,

        MouthLeftCorner = 61,
        MouthRightCorner = 291,
        UpperLipCenter = 13,
        LowerLipCenter = 14,

        NoseTip = 4,
        NoseBridge = 197,
        Chin = 152,

        ForeheadCenter = 10,
        LeftCheek = 234,
        RightCheek = 454,

        LeftTemple = 372,
        RightTemple = 156,

        JawLineLeftUp = 356,
        JawLineLeftDown = 288,
        JawLineRightUp = 127,
        JawLineRightDown = 58,
    };

    constexpr auto BuildRegionMap()
    {
        std::array<FaceRegion, face_processor::VERTEX_COUNT> map {};
        map.fill(FaceRegion::invalid);

        // clang-format off
        Assign(map,FaceRegion::LeftEyeContour, {246, 161, 160, 159, 158, 157, 173, 7, 163, 144, 145, 153, 154, 155, LeftEyeOuterCorner, LeftEyeInnerCorner});
        Assign(map,FaceRegion::RightEyeContour, {466, 388, 387, 386, 385, 384, 398, 249, 390, 373, 374, 380, 381, 382, RightEyeOuterCorner, RightEyeInnerCorner});
        Assign(map,FaceRegion::LeftIris, {LeftEyeCenter, 469, 470, 471, 472});
        Assign(map,FaceRegion::RightIris, {RightEyeCenter, 474, 475, 476, 477});
        Assign(map,FaceRegion::LeftEyebrow, {LeftEyebrowOuter, 63, 105, 66, LeftEyebrowInner, 55, 65, LeftEyebrowPeak, 53, 46});
        Assign(map,FaceRegion::RightEyebrow, {RightEyebrowOuter, 293, 334, 296, RightEyebrowInner, 285, 295, RightEyebrowPeak, 283, 276});
        Assign(map,FaceRegion::Nose, {NoseTip, 6,   197, 195, 5,   168, 1,   102, 49,  48,  115, 331, 279, 278, 344,     129, 198, 217, 209, 131, 358, 429, 437, 420, 360, 2,   326, 97});
        Assign(map,FaceRegion::Mouth, {MouthLeftCorner, 185, 40, 39, 37, 267, 269, 270, 409, MouthRightCorner, 191, 80, 81, 82, UpperLipCenter, 312, 311, 310, 415, 146, 91, 181, 84, 17, 314, 405, 321, 375, 78, 95, 88, 178, 87, LowerLipCenter, 317, 402, 318, 324, 308, 0});
        Assign(map,FaceRegion::Jawline, {93, 132, 58, 172, 136, 150, 149, 176, 148, Chin, 323, 361, 288, 397, 365, 379, 378, 400, 377});
        Assign(map,FaceRegion::Forehead, {ForeheadCenter, 9, 151, 21, 54, 67, 68, 69, 71, 103, 104, 108, 109, 251, 284, 297, 298, 299, 301, 332, 333, 337, 338});
        Assign(map,FaceRegion::LeftCheek, {36, 205, 206, 207, 187, 123, 116, 117, 118, 119, 100, 47, LeftCheek, 127, 162});
        Assign(map,FaceRegion::RightCheek, {266, 425, 426, 427, 411, 352, 345, 346, 347, 348, 329, 277, RightCheek, 356, 389});
        // clang-format on
        return map;
    }

    inline constexpr auto kRegionMap = BuildRegionMap();

    constexpr const RegionData* GetVertexData(std::size_t id) noexcept
    {
        if (id < 0 || id > kRegionMap.size())
        {
            return nullptr;
        }
        const auto region_id = kRegionMap[id];
        // return &kRegions[static_cast<std::size_t>(FaceRegion::Default)];

        if (region_id == FaceRegion::invalid)
        {
            return &kRegions[static_cast<std::size_t>(FaceRegion::Default)];
        }

        return &kRegions[static_cast<std::size_t>(region_id)];
    }

    constexpr inline std::array kStablePoints {
        NoseTip,
        LeftEyeOuterCorner,
        LeftEyeInnerCorner,
        RightTemple,
        NoseBridge,
        RightEyeOuterCorner,
        RightEyeInnerCorner,
        LeftTemple,
        Chin,
    };

    constexpr inline std::array<int, 14> kBorderPoints {
        NoseTip,
        ForeheadCenter,
        Chin,
        RightTemple,
        NoseBridge,
        RightEyeOuterCorner,
        RightEyeInnerCorner,
        LeftTemple,
        JawLineLeftUp,
        JawLineLeftDown,
        JawLineRightUp,
        JawLineRightDown,
        297,
        67
    };
}
