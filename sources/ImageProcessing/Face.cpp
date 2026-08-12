#include <ImageProcessing/Face.hpp>

#include <algorithm>
#include <charconv>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace face
{
    namespace
    {
        [[nodiscard]] std::runtime_error ParseError(const std::filesystem::path& path, std::size_t lineNumber, const std::string& message)
        {
            return std::runtime_error(path.string() + ":" + std::to_string(lineNumber) + ": " + message);
        }

        [[nodiscard]] std::int64_t ParseInteger(
            std::string_view text, const std::filesystem::path& path, std::size_t lineNumber, const char* fieldName
        )
        {
            if (text.empty())
            {
                throw ParseError(path, lineNumber, std::string("missing ") + fieldName);
            }

            std::int64_t value = 0;
            const char* begin = text.data();
            const char* end = text.data() + text.size();
            const auto result = std::from_chars(begin, end, value);

            if (result.ec != std::errc {} || result.ptr != end)
            {
                throw ParseError(path, lineNumber, std::string("invalid ") + fieldName);
            }

            return value;
        }

        [[nodiscard]] std::uint32_t ResolveObjIndex(
            std::int64_t objIndex, std::size_t elementCount, const std::filesystem::path& path, std::size_t lineNumber,
            const char* fieldName
        )
        {
            if (objIndex == 0)
            {
                throw ParseError(path, lineNumber, std::string(fieldName) + " cannot be zero");
            }

            const std::int64_t resolved = objIndex > 0 ? objIndex - 1 : static_cast<std::int64_t>(elementCount) + objIndex;

            if (resolved < 0 || resolved >= static_cast<std::int64_t>(elementCount))
            {
                throw ParseError(path, lineNumber, std::string(fieldName) + " is out of range");
            }

            if (resolved > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max()))
            {
                throw ParseError(path, lineNumber, std::string(fieldName) + " exceeds uint32 range");
            }

            return static_cast<std::uint32_t>(resolved);
        }

        [[nodiscard]] PolygonVertex ParsePolygonVertex(
            std::string_view token, std::size_t vertexCount, std::size_t uvCount, const std::filesystem::path& path, std::size_t lineNumber
        )
        {
            const std::size_t firstSlash = token.find('/');
            if (firstSlash == std::string_view::npos)
            {
                throw ParseError(path, lineNumber, "FaceTopology corner has no UV index");
            }

            const std::size_t secondSlash = token.find('/', firstSlash + 1);
            const std::string_view positionText = token.substr(0, firstSlash);
            const std::string_view uvText = secondSlash == std::string_view::npos
                                              ? token.substr(firstSlash + 1)
                                              : token.substr(firstSlash + 1, secondSlash - firstSlash - 1);

            const std::int64_t positionObjIndex = ParseInteger(positionText, path, lineNumber, "position index");
            const std::int64_t uvObjIndex = ParseInteger(uvText, path, lineNumber, "UV index");

            return {
                ResolveObjIndex(positionObjIndex, vertexCount, path, lineNumber, "position index"),
                ResolveObjIndex(uvObjIndex, uvCount, path, lineNumber, "UV index")
            };
        }

        [[nodiscard]] std::size_t PolygonTriangleCount(const Polygon& polygon) noexcept
        {
            return polygon.vertices.size() >= 3 ? polygon.vertices.size() - 2 : 0;
        }
    }

    FaceTopology FaceTopology::LoadFromObj(const std::filesystem::path& path)
    {
        std::ifstream stream(path);
        if (!stream)
        {
            throw std::runtime_error("Cannot open OBJ file: " + path.string());
        }

        FaceTopology result;
        std::string line;
        std::size_t lineNumber = 0;

        while (std::getline(stream, line))
        {
            ++lineNumber;

            std::istringstream lineStream(line);
            std::string command;
            lineStream >> command;

            if (command.empty() || command.front() == '#')
            {
                continue;
            }

            if (command == "v")
            {
                cv::Point3f vertex;
                if (!(lineStream >> vertex.x >> vertex.y >> vertex.z))
                {
                    throw ParseError(path, lineNumber, "invalid vertex");
                }
                result.m_vertices.push_back(vertex);
            }
            else if (command == "vt")
            {
                cv::Point2f uv;
                if (!(lineStream >> uv.x >> uv.y))
                {
                    throw ParseError(path, lineNumber, "invalid UV coordinate");
                }
                result.m_uvs.push_back(uv);
            }
            else if (command == "f")
            {
                Polygon polygon;
                std::string token;
                while (lineStream >> token)
                {
                    polygon.vertices.push_back(ParsePolygonVertex(token, result.m_vertices.size(), result.m_uvs.size(), path, lineNumber));
                }

                if (polygon.vertices.size() < 3)
                {
                    throw ParseError(path, lineNumber, "polygon must contain at least 3 corners");
                }

                result.m_polygons.push_back(std::move(polygon));
            }
            // Other OBJ commands are intentionally ignored.
        }

        result.Validate();
        return result;
    }

    void FaceTopology::SaveToObj(const std::filesystem::path& path) const
    {
        Validate();

        std::ofstream stream(path);
        if (!stream)
        {
            throw std::runtime_error("Cannot create OBJ file: " + path.string());
        }

        for (const cv::Point3f& vertex : m_vertices)
        {
            stream << "v " << vertex.x << ' ' << vertex.y << ' ' << vertex.z << '\n';
        }

        for (const cv::Point2f& uv : m_uvs)
        {
            stream << "vt " << uv.x << ' ' << uv.y << '\n';
        }

        for (const Polygon& polygon : m_polygons)
        {
            stream << 'f';
            for (const PolygonVertex& corner : polygon.vertices)
            {
                stream << ' ' << (corner.positionIndex + 1) << '/' << (corner.uvIndex + 1);
            }
            stream << '\n';
        }

        if (!stream)
        {
            throw std::runtime_error("Failed while writing OBJ file: " + path.string());
        }
    }

    void FaceTopology::Clear() noexcept
    {
        m_vertices.clear();
        m_uvs.clear();
        m_polygons.clear();
    }

    void FaceTopology::Validate() const
    {
        for (std::size_t polygonIndex = 0; polygonIndex < m_polygons.size(); ++polygonIndex)
        {
            const Polygon& polygon = m_polygons[polygonIndex];
            if (polygon.vertices.size() < 3)
            {
                throw std::runtime_error("Polygon " + std::to_string(polygonIndex) + " has fewer than 3 corners");
            }

            for (std::size_t cornerIndex = 0; cornerIndex < polygon.vertices.size(); ++cornerIndex)
            {
                const PolygonVertex& corner = polygon.vertices[cornerIndex];
                if (corner.positionIndex >= m_vertices.size())
                {
                    throw std::out_of_range(
                        "Polygon " + std::to_string(polygonIndex) + ", corner " + std::to_string(cornerIndex)
                        + ": position index is out of range"
                    );
                }
                if (corner.uvIndex >= m_uvs.size())
                {
                    throw std::out_of_range(
                        "Polygon " + std::to_string(polygonIndex) + ", corner " + std::to_string(cornerIndex) + ": UV index is out of range"
                    );
                }
            }
        }
    }

    bool FaceTopology::Empty() const noexcept
    {
        return m_vertices.empty() && m_uvs.empty() && m_polygons.empty();
    }

    std::size_t FaceTopology::VertexCount() const noexcept
    {
        return m_vertices.size();
    }

    std::size_t FaceTopology::UVCount() const noexcept
    {
        return m_uvs.size();
    }

    std::size_t FaceTopology::PolygonCount() const noexcept
    {
        return m_polygons.size();
    }

    std::size_t FaceTopology::TriangleCount() const noexcept
    {
        std::size_t count = 0;
        for (const Polygon& polygon : m_polygons)
        {
            count += PolygonTriangleCount(polygon);
        }
        return count;
    }

    const std::vector<cv::Point3f>& FaceTopology::Vertices() const noexcept
    {
        return m_vertices;
    }

    std::vector<cv::Point3f>& FaceTopology::Vertices() noexcept
    {
        return m_vertices;
    }

    const std::vector<cv::Point2f>& FaceTopology::UVs() const noexcept
    {
        return m_uvs;
    }

    std::vector<cv::Point2f>& FaceTopology::UVs() noexcept
    {
        return m_uvs;
    }

    const std::vector<Polygon>& FaceTopology::Polygons() const noexcept
    {
        return m_polygons;
    }

    std::vector<Polygon>& FaceTopology::Polygons() noexcept
    {
        return m_polygons;
    }

    const cv::Point3f& FaceTopology::Vertex(std::size_t index) const
    {
        return m_vertices.at(index);
    }

    cv::Point3f& FaceTopology::Vertex(std::size_t index)
    {
        return m_vertices.at(index);
    }

    void FaceTopology::SetVertex(std::size_t index, const cv::Point3f& value)
    {
        m_vertices.at(index) = value;
    }

    void FaceTopology::SetVertices(std::span<const cv::Point3f> vertices)
    {
        if (vertices.size() != m_vertices.size())
        {
            throw std::invalid_argument("SetVertices requires exactly " + std::to_string(m_vertices.size()) + " vertices");
        }
        std::copy(vertices.begin(), vertices.end(), m_vertices.begin());
    }

    const cv::Point2f& FaceTopology::UV(std::size_t index) const
    {
        return m_uvs.at(index);
    }

    cv::Point2f& FaceTopology::UV(std::size_t index)
    {
        return m_uvs.at(index);
    }

    void FaceTopology::SetUV(std::size_t index, const cv::Point2f& value)
    {
        m_uvs.at(index) = value;
    }

    const Polygon& FaceTopology::GetPolygon(std::size_t index) const
    {
        return m_polygons.at(index);
    }

    Polygon& FaceTopology::GetPolygon(std::size_t index)
    {
        return m_polygons.at(index);
    }

    void FaceTopology::AddVertex(const cv::Point3f& vertex)
    {
        m_vertices.push_back(vertex);
    }

    void FaceTopology::AddUV(const cv::Point2f& uv)
    {
        m_uvs.push_back(uv);
    }

    void FaceTopology::AddPolygon(Polygon polygon)
    {
        if (polygon.vertices.size() < 3)
        {
            throw std::invalid_argument("A polygon must contain at least 3 corners");
        }

        for (const PolygonVertex& corner : polygon.vertices)
        {
            if (corner.positionIndex >= m_vertices.size())
            {
                throw std::out_of_range("Polygon position index is out of range");
            }
            if (corner.uvIndex >= m_uvs.size())
            {
                throw std::out_of_range("Polygon UV index is out of range");
            }
        }

        m_polygons.push_back(std::move(polygon));
    }

    Bounds FaceTopology::ComputeBounds() const
    {
        if (m_vertices.empty())
        {
            throw std::runtime_error("Cannot compute bounds of an empty model");
        }

        Bounds bounds {m_vertices.front(), m_vertices.front()};
        for (const cv::Point3f& vertex : m_vertices)
        {
            bounds.min.x = std::min(bounds.min.x, vertex.x);
            bounds.min.y = std::min(bounds.min.y, vertex.y);
            bounds.min.z = std::min(bounds.min.z, vertex.z);
            bounds.max.x = std::max(bounds.max.x, vertex.x);
            bounds.max.y = std::max(bounds.max.y, vertex.y);
            bounds.max.z = std::max(bounds.max.z, vertex.z);
        }
        return bounds;
    }

    std::vector<RenderVertex> FaceTopology::BuildRenderVertices() const
    {
        Validate();

        std::vector<RenderVertex> result;
        result.reserve(TriangleCount() * 3);

        for (const Polygon& polygon : m_polygons)
        {
            const PolygonVertex& first = polygon.vertices[0];
            for (std::size_t i = 1; i + 1 < polygon.vertices.size(); ++i)
            {
                const std::array<PolygonVertex, 3> triangle {first, polygon.vertices[i], polygon.vertices[i + 1]};

                for (const PolygonVertex& corner : triangle)
                {
                    result.push_back({m_vertices[corner.positionIndex], m_uvs[corner.uvIndex]});
                }
            }
        }

        return result;
    }

    std::vector<std::uint32_t> FaceTopology::BuildRenderIndices() const
    {
        const std::size_t indexCount = TriangleCount() * 3;
        if (indexCount > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()))
        {
            throw std::overflow_error("Render index count exceeds uint32 range");
        }

        std::vector<std::uint32_t> result(indexCount);
        for (std::size_t i = 0; i < result.size(); ++i)
        {
            result[i] = static_cast<std::uint32_t>(i);
        }
        return result;
    }

    std::vector<std::array<std::uint32_t, 3>> FaceTopology::BuildPositionTriangles() const
    {
        Validate();

        std::vector<std::array<std::uint32_t, 3>> result;
        result.reserve(TriangleCount());

        for (const Polygon& polygon : m_polygons)
        {
            const std::uint32_t first = polygon.vertices[0].positionIndex;
            for (std::size_t i = 1; i + 1 < polygon.vertices.size(); ++i)
            {
                result.push_back({first, polygon.vertices[i].positionIndex, polygon.vertices[i + 1].positionIndex});
            }
        }

        return result;
    }
}

std::array<cv::Point3f, face_mapping::kStablePoints.size()> face::FaceTopology::GetStablePoints() const
{
    std::array<cv::Point3f, face_mapping::kStablePoints.size()> ret;


    for (int i = 0; i < face_mapping::kStablePoints.size(); ++i)
    {
        ret[i] = m_vertices[face_mapping::kStablePoints[i]];
    }

    return ret;
}

const std::vector<cv::Point3f>& face::FaceTopology::GetVertices() const
{
    return m_vertices;
}
