#pragma once
#include <opencv2/calib3d.hpp>
#include <opencv2/core/matx.hpp>

struct Quaternion
{
    double w = 1.0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

inline double Dot(const Quaternion& a, const Quaternion& b)
{
    return a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Quaternion Normalize(const Quaternion& q)
{
    const double length = std::sqrt(Dot(q, q));

    if (length <= 1e-12)
    {
        return {};
    }

    return {q.w / length, q.x / length, q.y / length, q.z / length};
}

inline Quaternion RotationMatrixToQuaternion(const cv::Matx33d& m)
{
    Quaternion q;

    const double trace = m(0, 0) + m(1, 1) + m(2, 2);

    if (trace > 0.0)
    {
        const double s = std::sqrt(trace + 1.0) * 2.0;

        q.w = 0.25 * s;
        q.x = (m(2, 1) - m(1, 2)) / s;
        q.y = (m(0, 2) - m(2, 0)) / s;
        q.z = (m(1, 0) - m(0, 1)) / s;
    }
    else if (m(0, 0) > m(1, 1) && m(0, 0) > m(2, 2))
    {
        const double s = std::sqrt(1.0 + m(0, 0) - m(1, 1) - m(2, 2)) * 2.0;

        q.w = (m(2, 1) - m(1, 2)) / s;
        q.x = 0.25 * s;
        q.y = (m(0, 1) + m(1, 0)) / s;
        q.z = (m(0, 2) + m(2, 0)) / s;
    }
    else if (m(1, 1) > m(2, 2))
    {
        const double s = std::sqrt(1.0 + m(1, 1) - m(0, 0) - m(2, 2)) * 2.0;

        q.w = (m(0, 2) - m(2, 0)) / s;
        q.x = (m(0, 1) + m(1, 0)) / s;
        q.y = 0.25 * s;
        q.z = (m(1, 2) + m(2, 1)) / s;
    }
    else
    {
        const double s = std::sqrt(1.0 + m(2, 2) - m(0, 0) - m(1, 1)) * 2.0;

        q.w = (m(1, 0) - m(0, 1)) / s;
        q.x = (m(0, 2) + m(2, 0)) / s;
        q.y = (m(1, 2) + m(2, 1)) / s;
        q.z = 0.25 * s;
    }

    return Normalize(q);
}

inline Quaternion RvecToQuaternion(const cv::Vec3d& rvec)
{
    cv::Matx33d matrix;
    cv::Rodrigues(rvec, matrix);

    return RotationMatrixToQuaternion(matrix);
}

inline Quaternion Slerp(const Quaternion& from, Quaternion to, double alpha)
{
    double dot = Dot(from, to);

    if (dot < 0.0)
    {
        to.w = -to.w;
        to.x = -to.x;
        to.y = -to.y;
        to.z = -to.z;

        dot = -dot;
    }

    dot = std::clamp(dot, -1.0, 1.0);

    if (dot > 0.9995)
    {
        Quaternion result {
            from.w + alpha * (to.w - from.w),
            from.x + alpha * (to.x - from.x),
            from.y + alpha * (to.y - from.y),
            from.z + alpha * (to.z - from.z)
        };

        return Normalize(result);
    }

    const double angle = std::acos(dot);
    const double sinAngle = std::sin(angle);

    const double fromWeight = std::sin((1.0 - alpha) * angle) / sinAngle;

    const double toWeight = std::sin(alpha * angle) / sinAngle;

    return Normalize(
        {.w = from.w * fromWeight + to.w * toWeight,
         .x = from.x * fromWeight + to.x * toWeight,
         .y = from.y * fromWeight + to.y * toWeight,
         .z = from.z * fromWeight + to.z * toWeight}
    );
}

inline cv::Matx33d QuaternionToRotationMatrix(const Quaternion& input)
{
    const Quaternion q = Normalize(input);

    const double xx = q.x * q.x;
    const double yy = q.y * q.y;
    const double zz = q.z * q.z;

    const double xy = q.x * q.y;
    const double xz = q.x * q.z;
    const double yz = q.y * q.z;

    const double wx = q.w * q.x;
    const double wy = q.w * q.y;
    const double wz = q.w * q.z;

    return {
        1.0 - 2.0 * (yy + zz),
        2.0 * (xy - wz),
        2.0 * (xz + wy),

        2.0 * (xy + wz),
        1.0 - 2.0 * (xx + zz),
        2.0 * (yz - wx),

        2.0 * (xz - wy),
        2.0 * (yz + wx),
        1.0 - 2.0 * (xx + yy)
    };
}

inline cv::Vec3d QuaternionToRvec(const Quaternion& quaternion)
{
    const cv::Matx33d matrix = QuaternionToRotationMatrix(quaternion);

    cv::Vec3d rvec;
    cv::Rodrigues(matrix, rvec);

    return rvec;
}
