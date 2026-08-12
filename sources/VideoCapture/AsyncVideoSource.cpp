#include <opencv2/opencv.hpp>
#include <VideoCapture/AsyncVideoSource.hpp>

namespace video
{
    class AsyncVideoSource::Impl
    {
    public:
        static constexpr size_t Capacity = 4;

        void Push(const cv::Mat& frame)
        {
            if (frame.empty())
            {
                return;
            }

            const uint64_t frameId = nextFrameId.fetch_add(1, std::memory_order_relaxed) + 1;

            const size_t index = (frameId - 1) & (Capacity - 1);

            Slot& slot = slots[index];

            slot.sequence.store(frameId * 2 + 1, std::memory_order_release);

            frame.copyTo(slot.frame);

            slot.sequence.store(frameId * 2, std::memory_order_release);

            latestFrameId.store(frameId, std::memory_order_release);
        }

        bool TryGetLatest(cv::Mat& out)
        {
            const uint64_t frameId = latestFrameId.load(std::memory_order_acquire);

            if (frameId == 0 || frameId == lastConsumedFrameId)
            {
                return false;
            }

            const size_t index = (frameId - 1) & (Capacity - 1);

            const Slot& slot = slots[index];

            const uint64_t expectedStableSeq = frameId * 2;

            const uint64_t seqBefore = slot.sequence.load(std::memory_order_acquire);

            if (seqBefore != expectedStableSeq)
            {
                return false;
            }

            slot.frame.copyTo(out);

            const uint64_t seqAfter = slot.sequence.load(std::memory_order_acquire);

            if (seqAfter != seqBefore)
            {
                return false;
            }

            lastConsumedFrameId = frameId;
            return true;
        }

    private:
        struct Slot
        {
            cv::Mat frame;
            std::atomic<uint64_t> sequence {0};
        };

        std::array<Slot, Capacity> slots;

        std::atomic<uint64_t> nextFrameId {0};
        std::atomic<uint64_t> latestFrameId {0};

        uint64_t lastConsumedFrameId = 0;
    };

    AsyncVideoSource::AsyncVideoSource()
        : ring_impl(std::make_unique<Impl>())
    {
    }

    AsyncVideoSource::~AsyncVideoSource()
    {
        Stop();
    }

    bool AsyncVideoSource::Start(int cameraIndex)
    {
        Stop();

        running.store(true, std::memory_order_release);

        worker = std::thread(
            [this, cameraIndex]()
            {
                CaptureLoop(cameraIndex);
            }
        );

        return true;
    }

    bool AsyncVideoSource::Start(const std::string& path)
    {
        Stop();

        running.store(true, std::memory_order_release);

        worker = std::thread(
            [this, path]()
            {
                CaptureLoop(path);
            }
        );

        return true;
    }

    void AsyncVideoSource::Stop()
    {
        running.store(false, std::memory_order_release);

        if (worker.joinable())
        {
            worker.join();
        }
    }

    bool AsyncVideoSource::IsRunning() const
    {
        return running.load(std::memory_order_acquire);
    }

    bool AsyncVideoSource::TryGetLatest(cv::Mat& out)
    {
        return ring_impl->TryGetLatest(out);
    }

    const cv::Size2f& AsyncVideoSource::GetFrameSize() const
    {
        return frame_size;
    }

    void AsyncVideoSource::CaptureLoop(int cameraIndex)
    {
        cv::VideoCapture cap(cameraIndex);
        frame_size = {static_cast<float>(cap.get(cv::CAP_PROP_FRAME_WIDTH)), static_cast<float>(cap.get(cv::CAP_PROP_FRAME_HEIGHT))};
        if (!cap.isOpened())
        {
            running.store(false, std::memory_order_release);
            return;
        }

        ReadLoop(cap);
    }

    void AsyncVideoSource::CaptureLoop(const std::string& path)
    {
        cv::VideoCapture cap(path);

        if (!cap.isOpened())
        {
            running.store(false, std::memory_order_release);
            return;
        }

        ReadLoop(cap);
    }

    void AsyncVideoSource::ReadLoop(cv::VideoCapture& cap)
    {
        cv::Mat frame;

        while (running.load(std::memory_order_acquire))
        {
            if (!cap.read(frame) || frame.empty())
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }

            ring_impl->Push(frame);
        }
    }
}
