# Finding OpenMP
find_package(OpenMP REQUIRED)

option(GGML_RKNPU2_LLM_TZ "ggml-rknpu2: enable LLM-TZ OP-TEE protected matmul bridge" OFF)

# Adding backend files
ggml_add_backend_library(ggml-rknpu2
    ggml-rknpu2.cpp
    rknpu2-quantization.cpp
    rknpu2-calibration.cpp
    rknpu2-configuration.cpp
)

if(GGML_RKNPU2_LLM_TZ)
    target_sources(ggml-rknpu2 PRIVATE
        llm-tz/matmul_client.c
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../llm-tz/common/hmac_sha256.c
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../examples/gguf-hash/deps/sha256/sha256.c
    )
    target_compile_definitions(ggml-rknpu2 PRIVATE GGML_RKNPU2_LLM_TZ=1)

    set(TEEC_INCLUDE_DIR "" CACHE PATH "Directory containing tee_client_api.h")
    set(TEEC_LIB_DIR "" CACHE PATH "Directory containing libteec")

    find_path(TEEC_INCLUDE_PATH tee_client_api.h
        HINTS ${TEEC_INCLUDE_DIR}
    )
    find_library(TEEC_LIBRARY teec
        HINTS ${TEEC_LIB_DIR}
    )
    if(NOT TEEC_LIBRARY)
        find_file(TEEC_LIBRARY_VERSIONED
            NAMES libteec.so.1 libteec.so.1.0 libteec.so.1.0.0
            HINTS ${TEEC_LIB_DIR}
        )
        if(TEEC_LIBRARY_VERSIONED)
            set(TEEC_LIBRARY ${TEEC_LIBRARY_VERSIONED})
        endif()
    endif()

    if(NOT TEEC_INCLUDE_PATH)
        message(FATAL_ERROR "GGML_RKNPU2_LLM_TZ=ON requires tee_client_api.h; set TEEC_INCLUDE_DIR")
    endif()
    if(NOT TEEC_LIBRARY)
        message(FATAL_ERROR "GGML_RKNPU2_LLM_TZ=ON requires libteec; set TEEC_LIB_DIR")
    endif()

    target_include_directories(ggml-rknpu2 PRIVATE
        ${TEEC_INCLUDE_PATH}
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../llm-tz/ta/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../llm-tz/common
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../examples/gguf-hash/deps
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../examples/gguf-hash/deps/sha256
    )
    target_link_libraries(ggml-rknpu2 PRIVATE ${TEEC_LIBRARY})
endif()

# Linking rknpu2 header files
target_include_directories(ggml-rknpu2
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/libs/include
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

# Linking rknpu2 library
target_link_libraries(ggml-rknpu2 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/libs/librknnrt.so
)

target_link_options(ggml-rknpu2 PUBLIC
    "-Wl,-rpath-link,${CMAKE_CURRENT_SOURCE_DIR}/libs"
)

# Adding OpenMP in build
if(OpenMP_FOUND)
    add_definitions(-DHAVE_OPENMP=1)
    target_compile_options(ggml-rknpu2 PRIVATE ${OpenMP_CXX_FLAGS})
    target_link_libraries(ggml-rknpu2 PRIVATE ${OpenMP_CXX_FLAGS})
endif()
