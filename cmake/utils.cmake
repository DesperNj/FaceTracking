function(GENERATE_MODELS_PATHS)
    file(GLOB MODEL_FILES
        CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/resources/models/*.tflite"
        "${CMAKE_CURRENT_SOURCE_DIR}/resources/topology/*.obj"
        "${CMAKE_CURRENT_SOURCE_DIR}/resources/calibrations/*.yaml"
    )

    set(MODEL_ENTRIES "")

    foreach(model IN LISTS MODEL_FILES)
        get_filename_component(name "${model}" NAME_WE)

        string(APPEND MODEL_ENTRIES
            "    inline constexpr const char* k${name} = \"${model}\";\n"
        )
    endforeach()

    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/models.h.in"
        "${CMAKE_CURRENT_BINARY_DIR}/generated/models.h"
        @ONLY
    )
endfunction()
