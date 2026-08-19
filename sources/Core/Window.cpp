#include <Core/Window.hpp>
// clang-format off
#include <glad/glad.h>
#include <imgui/backend/imgui_impl_glfw.h>
#include <imgui/backend/imgui_impl_opengl3.h>
#include <imgui/backend/libs/glfw/include/GLFW/glfw3.h>
// clang-format on

#include <ImageProcessing/FaceAggregator.hpp>
#include <ImageProcessing/Models/FaceRegions.hpp>
#include <imgui/imgui.h>
#include <opencv2/core/mat.hpp>
#include <opencv2/imgproc.hpp>

using namespace core;

Window::Window() {}

Window::~Window()
{
    if (current_tex.id != 0)
    {
        glDeleteTextures(1, &current_tex.id);
        current_tex.id = 0;
    }
}

bool Window::Init()
{
    if (!glfwInit())
    {
        return false;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);

    window = glfwCreateWindow((int)(1280), (int)(800), "OpenCV playground", nullptr, nullptr);
    if (window == nullptr)
    {
        return false;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress))
    {
        return false;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    (void)io;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;

    ImGui::StyleColorsDark();

    ImGuiStyle& style = ImGui::GetStyle();
    style.ScaleAllSizes(1);
    style.FontScaleDpi = 1;
    ImGui_ImplGlfw_InitForOpenGL(window, true);

    ImGui_ImplOpenGL3_Init("#version 130");
    return true;
}

void Window::Draw(image::FaceAggregator* processor)
{
    glfwPollEvents();

    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    auto dl = ImGui::GetBackgroundDrawList();

    UpdateMat(processor->output_image);
    if (current_tex.id != 0)
    {
        ImGui::GetBackgroundDrawList()->AddImage(
            (ImTextureID)(intptr_t)current_tex.id, ImVec2(0, 0), ImVec2((float)current_tex.width * 2, (float)current_tex.height * 2)
        );
    }

    static bool show_roi_rect = false;

    if (show_roi_rect)
    {
        auto& face = processor->face_roi;
        ImVec2 p0 = {(face.center.x - face.size.width / 2) * 2, (face.center.y - face.size.height / 2) * 2};
        ImVec2 p1 = {(p0.x + face.size.width * 2), (p0.y + face.size.height * 2)};
        dl->AddRect(p0, p1, IM_COL32(255, 0, 0, 255));
    }
    if (!processor->face_vertex.empty() && !show_roi_rect)
    {
        for (size_t i = 0; i < face_processor::VERTEX_COUNT; ++i)
        {
            const auto& vert_data = face_mapping::GetVertexData(i);
            auto& p = processor->face_model.GetFacePoints()[i];

            if (vert_data->enabled)
            {
                dl->AddCircleFilled({p.x * 2, p.y * 2}, 2, vert_data->color);
            }
        }
    }

    static bool show_blendshapes = false;

    ImGui::Begin("Tools");

    ImGui::Checkbox("Show blendshapes", &show_blendshapes);
    // ImGui::Checkbox("Enable filtering", &processor->face_model.);
    ImGui::Checkbox("Enable bbox", &show_roi_rect);

    ImGui::Text("Confidence: %d", processor->face_processor->GetModelConfidence());

    if (ImGui::Button("Calibrate"))
    {
        processor->camera_calibrator.BeginCalibration();
    }
    if (processor->camera_calibrator.IsBusy())
    {
        auto samp_count = processor->camera_calibrator.GetSamplesCount();
        auto max_samp = processor->camera_calibrator.GetMaxSamples();
        float prog = static_cast<float>(samp_count) / static_cast<float>(max_samp);

        ImGui::ProgressBar(prog);
    }

    ImGui::End();

    if (show_blendshapes)  //-----------------------------------------------------------------------
    {
        ImGui::Begin("Face Blendshapes");

        for (int i = 1; i < processor->face_blendshapes.size(); ++i)
        {
            auto coef = processor->face_blendshapes[i];

            ImGui::Text(face_blendshape::ToString(static_cast<FaceBlendshape_t>(i - 1)).c_str());
            ImGui::SameLine();
            ImGui::ProgressBar(coef);
        }

        ImGui::End();
    }  //-----------------------------------------------------------------------

    ImGui::Render();

    int display_w, display_h;
    glfwGetFramebufferSize(window, &display_w, &display_h);

    glViewport(0, 0, display_w, display_h);
    glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

    glfwSwapBuffers(window);
}

void Window::UpdateMat(const cv::Mat& mat)
{
    if (mat.empty())
    {
        return;
    }

    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    if (current_tex.id == 0 || current_tex.width != mat.cols || current_tex.height != mat.rows || current_tex.channels != mat.channels())
    {
        if (current_tex.id != 0)
        {
            glDeleteTextures(1, &current_tex.id);
        }

        switch (mat.channels())
        {
        case 1 :
            current_tex.internalFormat = GL_LUMINANCE;
            current_tex.uploadFormat = GL_LUMINANCE;
            break;
        case 3 :
            current_tex.internalFormat = GL_RGB;
            current_tex.uploadFormat = GL_BGR;
            break;

        case 4 :
            current_tex.internalFormat = GL_RGBA;
            current_tex.uploadFormat = GL_BGRA;
            break;
        }

        current_tex.width = mat.cols;
        current_tex.height = mat.rows;
        current_tex.channels = mat.channels();

        glGenTextures(1, &current_tex.id);
        glBindTexture(GL_TEXTURE_2D, current_tex.id);

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, 0x812F);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, 0x812F);

        glTexImage2D(
            GL_TEXTURE_2D, 0, current_tex.internalFormat, mat.cols, mat.rows, 0, current_tex.uploadFormat, GL_UNSIGNED_BYTE, mat.data
        );
    }
    else
    {
        glBindTexture(GL_TEXTURE_2D, current_tex.id);

        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, mat.cols, mat.rows, current_tex.uploadFormat, GL_UNSIGNED_BYTE, mat.data);
    }

    glBindTexture(GL_TEXTURE_2D, 0);
}

void Window::ResizeWindow(int x, int y)
{
    glfwSetWindowSize(window, x, y);
}
