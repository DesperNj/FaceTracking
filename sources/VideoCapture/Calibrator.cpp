#include <models.h>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <VideoCapture/Calibrator.hpp>

#include <iostream>

namespace
{

    constexpr auto calibrations_path = "C:/Users/m.kashevsky/Desktop/project/resources/calibrations/";
}

using namespace video;

Calibrator::Calibrator(const cv::Size2i& inner_corners, float square_mm_size)
    : inner_corners(inner_corners)
    , square_size(square_mm_size)
{
}

void Calibrator::Init(const cv::Size2f& size)
{
    const auto max_points_size = static_cast<std::size_t>(inner_corners.width) * static_cast<std::size_t>(inner_corners.height);
    board_points.reserve(max_points_size);
    allImagePoints.reserve(10);
    allObjectPoints.reserve(10);

    for (int y = 0; y < inner_corners.height; ++y)
    {
        for (int x = 0; x < inner_corners.width; ++x)
        {
            board_points.emplace_back(static_cast<float>(x) * square_size, static_cast<float>(y) * square_size, 0.0f);
        }
    }

    LoadCalibration();

    if (!IsCalibrationValid())
    {
        InitApproximateMatrix(size);
    }
}

bool Calibrator::CalibrateCameraFromFrame(const cv::Mat& frame)
{
    if (frame.empty())
    {
        // std::cerr << "Cannot read frame" << '\n';
        return false;
    }
    is_busy = true;

    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);

    std::vector<cv::Point2f> corners;

    const bool found = cv::findChessboardCornersSB(gray, inner_corners, corners, cv::CALIB_CB_NORMALIZE_IMAGE);

    if (!found)
    {
        return false;
    }

    if (corners.size() != board_points.size() || !IsSampleDifferent(corners))
    {
        return false;
    }

    allImagePoints.push_back(corners);
    allObjectPoints.push_back(board_points);

    if (allObjectPoints.size() % 10 == 0)
    {
        PerformCalibration(frame);
        allImagePoints.clear();
        allObjectPoints.clear();
        return true;
    }

    return false;
}

int Calibrator::GetSamplesCount() const
{
    return static_cast<int>(allObjectPoints.size());
}

int Calibrator::GetMaxSamples() const
{
    return static_cast<int>(allObjectPoints.capacity());
}

void Calibrator::SaveCalibration() const
{
    if (cameraMatrix.empty() || distortionCoefficients.empty())
    {
        std::cerr << "Calibration matrices are empty\n";
        return;
    }

    if (cameraMatrix.rows != 3 || cameraMatrix.cols != 3)
    {
        std::cerr << "Camera matrix must be 3x3\n";
        return;
    }

    if (!cv::checkRange(cameraMatrix) || !cv::checkRange(distortionCoefficients) || !std::isfinite(rmsError))
    {
        std::cerr << "Calibration contains invalid values\n";
        return;
    }
    cv::FileStorage storage(resources::kLocalCalibration, cv::FileStorage::WRITE);

    if (!storage.isOpened())
    {
        std::cerr << "Failed to open calibration file for writing: " << resources::kLocalCalibration << '\n';

        return;
    }

    storage << "camera_matrix" << cameraMatrix;

    storage << "distortion_coefficients" << distortionCoefficients;

    storage << "rms_error" << rmsError;
}

bool Calibrator::LoadCalibration()
{
    cv::FileStorage storage(resources::kLocalCalibration, cv::FileStorage::READ);

    if (!storage.isOpened())
    {
        std::cerr << "Failed to open calibration file: " << resources::kLocalCalibration << '\n';

        return false;
    }

    cv::Mat loadedCameraMatrix;
    cv::Mat loadedDistortionCoefficients;

    float loadedRmsError = 0.0;

    storage["camera_matrix"] >> loadedCameraMatrix;

    storage["distortion_coefficients"] >> loadedDistortionCoefficients;

    storage["rms_error"] >> loadedRmsError;

    if (loadedCameraMatrix.empty() || loadedDistortionCoefficients.empty())
    {
        std::cerr << "Calibration file does not contain required matrices\n";

        return false;
    }

    if (loadedCameraMatrix.rows != 3 || loadedCameraMatrix.cols != 3)
    {
        std::cerr << "Loaded camera matrix is not 3x3\n";
        return false;
    }

    if (!cv::checkRange(loadedCameraMatrix) || !cv::checkRange(loadedDistortionCoefficients) || !std::isfinite(loadedRmsError))
    {
        std::cerr << "Loaded calibration contains invalid values\n";
        return false;
    }

    cameraMatrix = loadedCameraMatrix.clone();

    distortionCoefficients = loadedDistortionCoefficients.clone();

    rmsError = loadedRmsError;

    return true;
}

void Calibrator::InitApproximateMatrix(const cv::Size2f& frame)
{
    cameraMatrix = (cv::Mat_<double>(3, 3) << frame.width, 0.0, frame.width * 0.5, 0.0, frame.width, frame.height * 0.5, 0.0, 0.0, 1.0);

    distortionCoefficients = cv::Mat::zeros(5, 1, CV_64F);
}

bool Calibrator::IsCalibrationValid() const
{
    return rmsError < 2.f;
}

const cv::Mat& Calibrator::GetCameraMatrix() const
{
    return cameraMatrix;
}

const cv::Mat& Calibrator::GetCameraDistortion() const
{
    return distortionCoefficients;
}

bool Calibrator::IsBusy() const
{
    return is_busy;
}

void Calibrator::BeginCalibration()
{
    is_busy = true;
}

bool Calibrator::IsSampleDifferent(const std::vector<cv::Point2f>& corners) const
{
    if (allImagePoints.empty())
    {
        return true;
    }

    const auto& previous = allImagePoints.back();

    double totalDistance = 0.0;

    for (std::size_t i = 0; i < corners.size(); ++i)
    {
        totalDistance += cv::norm(corners[i] - previous[i]);
    }

    const double averageDistance = totalDistance / static_cast<double>(corners.size());

    return averageDistance >= 50.f;
}

void Calibrator::PerformCalibration(const cv::Mat& frame)
{
    cameraMatrix = cv::Mat::eye(3, 3, CV_64F);
    distortionCoefficients = cv::Mat::zeros(8, 1, CV_64F);

    constexpr int calibrationFlags = 0;

    rmsError = cv::calibrateCamera(
        allObjectPoints,
        allImagePoints,
        {frame.cols, frame.rows},
        cameraMatrix,
        distortionCoefficients,
        rotationVectors,
        translationVectors,
        calibrationFlags,
        cv::TermCriteria(cv::TermCriteria::EPS | cv::TermCriteria::MAX_ITER, 100, 1e-9)
    );

    is_busy = false;

    // TODO: add saving that relies on unique camera id
    SaveCalibration();
}
