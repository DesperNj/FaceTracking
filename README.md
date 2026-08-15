# Real-Time Face Tracking in C++

A real-time face tracking system written in C++.

The project combines neural-network inference, 2D/3D facial landmark processing, head pose estimation, facial expression estimation and temporal filtering into a low-latency processing pipeline.

The main goal of this project is to explore how a Computer Vision pipeline can be implemented and integrated into a real-time C++ application.

---

## Features

- Real-time face detection
- Facial landmark detection
- 3D face landmark reconstruction
- Head pose estimation using Perspective-n-Point (PnP)
- Facial blendshape estimation
- Temporal filtering of tracking data
- Quaternion-based rotation filtering
- Asynchronous camera frame acquisition
- Bounded ring buffer for low-latency frame processing
- OpenCV-based image processing
- CMake-based build system
- C++ implementation of the complete inference pipeline

---

## Pipeline

```text
                         Camera
                           │
                           ▼
                 ┌───────────────────┐
                 │ AsyncVideoSource  │
                 │                   │
                 │ Camera acquisition│
                 └─────────┬─────────┘
                           │
                           ▼
                    ┌─────────────┐
                    │ Ring Buffer │
                    │             │
                    │ Latest frame│
                    └──────┬──────┘
                           │
                           ▼
                 ┌──────────────────┐
                 │  Face Detector   │
                 │                  │
                 │ Bounding boxes   │
                 │ IoU suppression  │
                 └────────┬─────────┘
                          │
                          │ Face ROI
                          ▼
                 ┌──────────────────┐
                 │ Face Processor   │
                 │                  │
                 │ Preprocessing    │
                 │ Landmark model   │
                 └────────┬─────────┘
                          │
                ┌─────────┴──────────┐
                │                    │
                ▼                    ▼
        ┌──────────────┐     ┌───────────────┐
        │  Face Model  │     │  Blendshape   │
        │              │     │    Model      │
        │ 3D landmarks │     │               │
        │ Camera model │     │ Expressions   │
        └──────┬───────┘     └───────┬───────┘
               │                     │
               ▼                     │
        ┌──────────────┐             │
        │     PnP      │             │
        │              │             │
        │ rvec / tvec  │             │
        └──────┬───────┘             │
               │                     │
               ▼                     │
        ┌──────────────┐             │
        │   Filtering  │◄────────────┘
        │              │
        │ Position     │
        │ Rotation     │
        │ Blendshapes  │
        └──────┬───────┘
               │
               ▼
         Tracking output
```

The pipeline is designed around **low latency rather than processing every captured frame**. If the camera produces frames faster than the inference pipeline can process them, old frames are discarded and the newest available frame is processed.

This prevents latency from continuously accumulating.

---

## Computer Vision

### Face Detection

The first stage detects the face and produces a bounding box.

The detector performs model preprocessing and output decoding before mapping the detection back into the original image coordinate system.

Post-processing includes overlap suppression based on IoU.

Conceptually:

```text
Model output
     │
     ▼
Decode bounding boxes
     │
     ▼
Confidence filtering
     │
     ▼
IoU-based suppression
     │
     ▼
Face ROI
```

---

### Facial Landmarks

The detected face region is passed to a landmark model.

The preprocessing stage performs the necessary image transformations before writing the image into the model input tensor.

The output landmarks are converted back into image-space coordinates and used by subsequent stages of the pipeline.

---

### 3D Face Model

The project uses a canonical 3D face representation to establish correspondences between:

```text
2D image landmarks
        │
        │ correspondence
        ▼
3D canonical landmarks
```

These correspondences are used for head pose estimation.

---

## Head Pose Estimation

Head pose is estimated using the Perspective-n-Point problem.

Given:

- known 3D facial landmarks;
- corresponding 2D image landmarks;
- camera intrinsic parameters;
- distortion coefficients;

the system estimates the camera/object pose.

The OpenCV `solvePnP` implementation provides:

```text
rvec
tvec
```

where:

- `rvec` represents rotation;
- `tvec` represents translation.

The resulting pose is used to estimate the orientation and position of the tracked face.

---

## Rotation Representation

Rotation is converted between Rodrigues representation and quaternions where appropriate.

Quaternion interpolation is used for temporal smoothing of rotational motion.

This avoids independently filtering Euler angles and helps prevent issues such as discontinuities and gimbal-lock-like behavior.

Conceptually:

```text
rvec
  │
  ▼
Quaternion
  │
  ▼
Temporal filtering
  │
  ▼
SLERP
  │
  ▼
Quaternion
  │
  ▼
rvec
```

---

## Temporal Filtering

Raw neural-network predictions contain temporal noise and jitter.

The project uses temporal filtering to make the tracking output more stable while attempting to preserve responsiveness during fast movement.

### One Euro Filter

A One Euro Filter is used for adaptive smoothing.

The basic idea is:

```text
Slow movement
      │
      ▼
More smoothing
      │
      ▼
Stable output
```

while:

```text
Fast movement
      │
      ▼
Less smoothing
      │
      ▼
Lower perceived latency
```

This is particularly useful for facial tracking where excessive low-pass filtering can make the output feel delayed.

### Rotation Filtering

Rotational data is filtered separately from positional data.

Quaternion interpolation is used instead of treating the three rotation components as independent scalar signals.

---

## Real-Time Frame Processing

Camera capture and inference run asynchronously.

A bounded ring buffer is used between the camera acquisition and processing stages.

```text
Camera thread
      │
      ▼
┌───────────────┐
│ Ring Buffer   │
│               │
│ frame 1       │
│ frame 2       │
│ frame 3       │
│ frame 4       │
└───────┬───────┘
        │
        ▼
Inference thread
```

The buffer is intentionally bounded.

If inference cannot keep up with the camera:

```text
Camera:     60 FPS
Inference:  25 FPS

Instead of:

frame 1 → frame 2 → frame 3 → ... → frame 60

the consumer processes:

latest available frame
```

This keeps the system responsive and prevents an ever-growing processing queue.

The frame exchange uses atomic state/sequence information rather than a traditional unbounded mutex-protected queue.

---

## Threading Model

The current architecture separates camera acquisition from processing.

The main goals are:

- avoid blocking camera capture on inference;
- avoid unnecessary frame backlog;
- keep the newest frame available;
- minimize synchronization overhead;
- make the pipeline suitable for real-time applications.

This architecture is intentionally designed around **latency-sensitive processing**.

---

## Model Inference

Neural-network inference is performed directly from C++.

The project uses a lightweight runtime for executing the provided models and explicitly manages model input/output buffers.

The inference pipeline is roughly:

```text
cv::Mat
   │
   ▼
Resize / preprocessing
   │
   ▼
Tensor conversion
   │
   ▼
Model inference
   │
   ▼
Output tensor
   │
   ▼
Post-processing
```

This keeps the complete CV pipeline inside the C++ application instead of relying on an external Python process.

---

## Project Structure

```text
FaceTracking/
│
├── cmake/
│
├── libs/
│
├── resources/
│   └── models/
│
├── sources/
│   │
│   ├── Core/
│   │
│   ├── Filtering/
│   │   ├── OneEuroFilter
│   │   ├── RotationFilter
│   │   └── TranslationFilter
│   │
│   ├── ImageProcessing/
│   │   ├── FaceAggregator
│   │   ├── FaceDetector
│   │   ├── FaceProcessor
│   │   ├── FaceModel
│   │   └── models/
│   │
│   ├── VideoCapture/
│   │   └── AsyncVideoSource
│   │
│   └── types/
│
├── CMakeLists.txt
├── .clang-format
├── .gitignore
└── regenerate.bat
```

---

## Technologies

### Languages

- C++17+

### Computer Vision

- OpenCV
- Facial landmark detection
- 2D/3D coordinate transformations
- Perspective-n-Point (PnP)
- Camera calibration
- IoU-based detection post-processing

### Machine Learning

- Neural-network inference
- Face detection
- Facial landmark estimation
- Facial expression / blendshape estimation

### Systems Programming

- Multithreading
- Atomics
- Bounded ring buffers
- Real-time data processing
- Memory management
- CMake

---

## Build

### Requirements

- C++17 compatible compiler
- CMake
- OpenCV
- Required inference runtime/dependencies
- Camera device

### Configure

```bash
cmake -S . -B build
```
OR regenerate.bat
### Build

```bash
cmake --build build --config Release
```

The exact dependency setup may depend on the platform and compiler configuration.

---

## Design Goals

This project was created primarily as a **Computer Vision / C++ engineering project**.

The main goals are:

1. Explore real-time facial tracking.
2. Implement a complete CV inference pipeline in C++.
3. Understand the interaction between ML inference and classical Computer Vision.
4. Experiment with 2D → 3D geometry and camera pose estimation.
5. Explore temporal filtering of noisy ML predictions.
6. Experiment with low-latency multithreaded frame processing.
7. Keep the system simple enough to understand and modify.

This is a personal project and is **not intended to be a production-ready face tracking SDK**.

---

## Key Concepts Demonstrated

The project brings together several areas of Computer Vision and systems programming:

```text
Machine Learning
      │
      ├── Face Detection
      ├── Landmark Estimation
      └── Blendshape Estimation
      │
      ▼
Classical Computer Vision
      │
      ├── IoU
      ├── Coordinate Transforms
      ├── Camera Calibration
      └── PnP
      │
      ▼
3D Geometry
      │
      ├── Rotation
      ├── Translation
      ├── Quaternions
      └── Pose Estimation
      │
      ▼
Signal Processing
      │
      ├── Temporal Filtering
      └── One Euro Filter
      │
      ▼
C++ Systems Programming
      │
      ├── Multithreading
      ├── Atomics
      ├── Ring Buffer
      └── Low-Latency Processing
```

---

## Future Improvements

Possible areas for further experimentation:

- [ ] Add a complete performance benchmark
- [ ] Measure per-stage latency and frame processing time
- [ ] Compare different temporal filters
- [ ] Add Kalman filtering as an alternative to One Euro filtering
- [ ] Add SIMD optimizations for preprocessing/post-processing
- [ ] Experiment with FP16 / INT8 inference
- [ ] Add GPU inference backend
- [ ] Improve multi-face support
- [ ] Add automated tests for geometry and filtering components
- [ ] Add visualization/debugging tools for tracking quality
- [ ] Add tracking quality metrics

---

## Disclaimer

This project is intended for educational and portfolio purposes.

The focus is on demonstrating Computer Vision concepts, C++ implementation, real-time processing and integration of neural-network inference into a native application.

---

## Author

**DesperNj**

C++ / Computer Vision / Real-Time Systems
