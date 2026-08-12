#pragma once

#include <opencv2/core/types.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>
#include "Models/FaceRegions.hpp"

namespace face
{
    struct PolygonVertex
    {
        std::uint32_t positionIndex = 0;
        std::uint32_t uvIndex = 0;
    };

    struct Polygon
    {
        std::vector<PolygonVertex> vertices;
    };

    struct RenderVertex
    {
        cv::Point3f position;
        cv::Point2f uv;
    };

    struct Bounds
    {
        cv::Point3f min;
        cv::Point3f max;
    };

    class FaceTopology final
    {
    public:
        FaceTopology() = default;

        static FaceTopology LoadFromObj(const std::filesystem::path& path);
        void SaveToObj(const std::filesystem::path& path) const;

        void Clear() noexcept;
        void Validate() const;

        bool Empty() const noexcept;
        std::size_t VertexCount() const noexcept;
        std::size_t UVCount() const noexcept;
        std::size_t PolygonCount() const noexcept;
        std::size_t TriangleCount() const noexcept;

        const std::vector<cv::Point3f>& Vertices() const noexcept;
        std::vector<cv::Point3f>& Vertices() noexcept;

        const std::vector<cv::Point2f>& UVs() const noexcept;
        std::vector<cv::Point2f>& UVs() noexcept;

        const std::vector<Polygon>& Polygons() const noexcept;
        std::vector<Polygon>& Polygons() noexcept;

        const cv::Point3f& Vertex(std::size_t index) const;
        cv::Point3f& Vertex(std::size_t index);
        void SetVertex(std::size_t index, const cv::Point3f& value);
        void SetVertices(std::span<const cv::Point3f> vertices);

        const cv::Point2f& UV(std::size_t index) const;
        cv::Point2f& UV(std::size_t index);
        void SetUV(std::size_t index, const cv::Point2f& value);

        const Polygon& GetPolygon(std::size_t index) const;
        Polygon& GetPolygon(std::size_t index);

        void AddVertex(const cv::Point3f& vertex);
        void AddUV(const cv::Point2f& uv);
        void AddPolygon(Polygon polygon);

        Bounds ComputeBounds() const;

        std::array<cv::Point3f, face_mapping::kStablePoints.size()> GetStablePoints() const;

        const std::vector<cv::Point3f>& GetVertices() const;

        // Converts independent OBJ position/UV indices into a flat render mesh.
        // Every polygon is triangulated as a fan.
        std::vector<RenderVertex> BuildRenderVertices() const;

        // Index buffer for BuildRenderVertices(). Since polygon corners are expanded,
        // the indices are sequential but are useful for APIs that require an index buffer.
        std::vector<std::uint32_t> BuildRenderIndices() const;

        // Returns position indices only. Useful when topology is applied to an external
        // array of 468 face landmarks. UV seams are intentionally ignored here.
        std::vector<std::array<std::uint32_t, 3>> BuildPositionTriangles() const;

    private:
        std::vector<cv::Point3f> m_vertices;
        std::vector<cv::Point2f> m_uvs;
        std::vector<Polygon> m_polygons;

    };
}
