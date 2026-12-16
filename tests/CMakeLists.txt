function(brosoundml_add_test name)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE brosoundml)
    if(MSVC)
        target_compile_options(${name} PRIVATE /W4)
    else()
        target_compile_options(${name} PRIVATE -Wall -Wextra)
    endif()
    add_test(NAME ${name} COMMAND ${name})
endfunction()

brosoundml_add_test(brosoundml_test_smoke    test_smoke.cpp)
brosoundml_add_test(brosoundml_test_adversarial test_adversarial.cpp)
brosoundml_add_test(brosoundml_test_audio    test_audio.cpp)
brosoundml_add_test(brosoundml_test_modules  test_modules.cpp)
brosoundml_add_test(brosoundml_test_kokoro   test_kokoro.cpp)
brosoundml_add_test(brosoundml_test_qwen_tts test_qwen_tts.cpp)
brosoundml_add_test(brosoundml_test_higgs_codec test_higgs_codec.cpp)
target_compile_definitions(brosoundml_test_higgs_codec PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
target_include_directories(brosoundml_test_higgs_codec PRIVATE
    "${CMAKE_SOURCE_DIR}/src")
brosoundml_add_test(brosoundml_test_omnivoice test_omnivoice.cpp)
target_compile_definitions(brosoundml_test_omnivoice PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
target_include_directories(brosoundml_test_omnivoice PRIVATE
    "${CMAKE_SOURCE_DIR}/src")
brosoundml_add_test(brosoundml_test_qwen_asr test_qwen_asr.cpp)
brosoundml_add_test(brosoundml_test_clap test_clap.cpp)
target_compile_definitions(brosoundml_test_clap PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
brosoundml_add_test(brosoundml_test_rave     test_rave.cpp)
brosoundml_add_test(brosoundml_test_yue2_vae test_yue2_vae.cpp)
target_compile_definitions(brosoundml_test_yue2_vae PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
brosoundml_add_test(brosoundml_test_beat test_beat.cpp)
brosoundml_add_test(brosoundml_test_htdemucs test_htdemucs.cpp)
target_compile_definitions(brosoundml_test_htdemucs PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
foreach(t yue2_protocol yue2_model yue2_e2e yue2_quant yue2_spec yue2_stream yue2_stream_preview yue2_stream_continue yue2_edit yue2_endless)
    brosoundml_add_test(brosoundml_test_${t} test_${t}.cpp)
    target_compile_definitions(brosoundml_test_${t} PRIVATE
        BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
    target_include_directories(brosoundml_test_${t} PRIVATE
        "${CMAKE_SOURCE_DIR}/src")
endforeach()
brosoundml_add_test(brosoundml_test_supertonic test_supertonic.cpp)
target_compile_definitions(brosoundml_test_supertonic PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
brosoundml_add_test(brosoundml_test_speaker_encoder test_speaker_encoder.cpp)
target_compile_definitions(brosoundml_test_speaker_encoder PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
brosoundml_add_test(brosoundml_test_kokoro_modules test_kokoro_modules.cpp)
brosoundml_add_test(brosoundml_test_decoder_lora test_decoder_lora.cpp)
brosoundml_add_test(brosoundml_test_kokoro_decoder_backward test_kokoro_decoder_backward.cpp)
target_include_directories(brosoundml_test_kokoro_decoder_backward PRIVATE
    "${CMAKE_SOURCE_DIR}/src")
brosoundml_add_test(brosoundml_test_wake     test_wake.cpp)
brosoundml_add_test(brosoundml_test_wake_data test_wake_data.cpp)
brosoundml_add_test(brosoundml_test_phoneme_data test_phoneme_data.cpp)
brosoundml_add_test(brosoundml_test_wake_inspect test_wake_inspect.cpp)
brosoundml_add_test(brosoundml_test_bc_resnet2d test_bc_resnet2d.cpp)
brosoundml_add_test(brosoundml_test_bc_resnet2d_train test_bc_resnet2d_train.cpp)
if(TARGET brosoundml_impact_reader_lib)
    brosoundml_add_test(brosoundml_test_impact_reader test_impact_reader.cpp)
    target_link_libraries(brosoundml_test_impact_reader PRIVATE brosoundml_impact_reader_lib)
    target_include_directories(brosoundml_test_impact_reader PRIVATE "${CMAKE_SOURCE_DIR}/tools")
endif()
brosoundml_add_test(brosoundml_test_voice_agent test_voice_agent.cpp)
target_compile_definitions(brosoundml_test_voice_agent PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
brosoundml_add_test(brosoundml_test_phoneme_model test_phoneme_model.cpp)
brosoundml_add_test(brosoundml_test_phoneme_spotter test_phoneme_spotter.cpp)
brosoundml_add_test(brosoundml_test_phoneme_spotter_e2e test_phoneme_spotter_e2e.cpp)
target_compile_definitions(brosoundml_test_phoneme_spotter_e2e PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
brosoundml_add_test(brosoundml_test_mel      test_mel.cpp)
brosoundml_add_test(brosoundml_test_sensor_hub test_sensor_hub.cpp)
brosoundml_add_test(brosoundml_test_gesture_spotter test_gesture_spotter.cpp)
brosoundml_add_test(brosoundml_test_listen_bus test_listen_bus.cpp)
brosoundml_add_test(brosoundml_test_whisper  test_whisper.cpp)
brosoundml_add_test(brosoundml_test_whisper_modules test_whisper_modules.cpp)
brosoundml_add_test(brosoundml_test_whisper_decoder test_whisper_decoder.cpp)
brosoundml_add_test(brosoundml_test_whisper_e2e test_whisper_e2e.cpp)
brosoundml_add_test(brosoundml_test_parakeet test_parakeet.cpp)
target_compile_definitions(brosoundml_test_parakeet PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
brosoundml_add_test(brosoundml_test_sortformer test_sortformer.cpp)
target_compile_definitions(brosoundml_test_sortformer PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
brosoundml_add_test(brosoundml_test_pos_tagger test_pos_tagger.cpp)
target_compile_definitions(brosoundml_test_pos_tagger PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
target_include_directories(brosoundml_test_pos_tagger PRIVATE
    "${CMAKE_SOURCE_DIR}/src")
brosoundml_add_test(brosoundml_test_lexicon test_lexicon.cpp)
target_compile_definitions(brosoundml_test_lexicon PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
brosoundml_add_test(brosoundml_test_morphology test_morphology.cpp)
target_compile_definitions(brosoundml_test_morphology PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
brosoundml_add_test(brosoundml_test_special_cases test_special_cases.cpp)
target_compile_definitions(brosoundml_test_special_cases PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
brosoundml_add_test(brosoundml_test_normalizer test_normalizer.cpp)
brosoundml_add_test(brosoundml_test_phoneme_adapter test_phoneme_adapter.cpp)
target_compile_definitions(brosoundml_test_phoneme_adapter PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
brosoundml_add_test(brosoundml_test_phonemizer test_phonemizer.cpp)
target_compile_definitions(brosoundml_test_phonemizer PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
# Surface the repo root to the tests' optional real-weights smoke paths.
# Training driver — built but NOT registered as a ctest (manual tool).
add_executable(train_pos_tagger train_pos_tagger.cpp)
target_link_libraries(train_pos_tagger PRIVATE brosoundml)
target_include_directories(train_pos_tagger PRIVATE
    "${CMAKE_SOURCE_DIR}/src")
if(MSVC)
    target_compile_options(train_pos_tagger PRIVATE /W4)
else()
    target_compile_options(train_pos_tagger PRIVATE -Wall -Wextra)
endif()

# Confusion-matrix analyser — built but NOT a ctest (manual tool).
add_executable(eval_pos_confusion eval_pos_confusion.cpp)
target_link_libraries(eval_pos_confusion PRIVATE brosoundml)
if(MSVC)
    target_compile_options(eval_pos_confusion PRIVATE /W4)
else()
    target_compile_options(eval_pos_confusion PRIVATE -Wall -Wextra)
endif()

target_compile_definitions(brosoundml_test_kokoro PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
target_compile_definitions(brosoundml_test_qwen_tts PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
target_include_directories(brosoundml_test_qwen_tts PRIVATE
    "${CMAKE_SOURCE_DIR}/src")
target_compile_definitions(brosoundml_test_qwen_asr PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
target_include_directories(brosoundml_test_qwen_asr PRIVATE
    "${CMAKE_SOURCE_DIR}/src")
target_compile_definitions(brosoundml_test_kokoro_modules PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
target_compile_definitions(brosoundml_test_whisper PRIVATE
    BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")

# Bronze standalone JavaScript API test (weights-free: mounts, TypeErrors)
if(BROSOUNDML_ENABLE_API)
    # test_soundml_api_gate.cpp: the loaders under a refusing access gate
    # (embed/embed_access.h), run from test_soundml_api.cpp's main.
    add_executable(brosoundml_test_api test_soundml_api.cpp test_soundml_api_gate.cpp)
    target_include_directories(brosoundml_test_api PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/api
    )
    target_link_libraries(brosoundml_test_api PRIVATE
        brosoundml_api
        bronze_runtime_shared
    )
    if(MSVC)
        target_compile_options(brosoundml_test_api PRIVATE /W4)
    else()
        target_compile_options(brosoundml_test_api PRIVATE -Wall -Wextra)
    endif()
    # bronze's shared runtime is built into BRONZE_SHARED_RUNTIME_DIR, not
    # beside this executable, and the PE loader only looks beside the .exe
    # (0xc0000135 + a modal "dll was not found" otherwise). Stage it next to
    # the test as a post-build step and put both dirs on ctest's PATH.
    if(WIN32)
        add_custom_command(TARGET brosoundml_test_api POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:brosoundml_test_api>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:brosoundml_test_api>
        )
    endif()
    # It runs JavaScript, which brass compiles to machine code for the target;
    # on one brass has no code generator for (BRASS_HOST_BACKEND, decided in
    # brass's CMakeLists; x86_64 and AArch64 have one) that code cannot run. The
    # executable still builds there, which is the check that the embed links;
    # the test is not registered rather than registered to bus-error.
    if(NOT BRASS_HOST_BACKEND)
        message(STATUS "brosoundml: brosoundml_test_api not registered (brass has no code generator for this target)")
    else()
        add_test(NAME brosoundml_test_api COMMAND brosoundml_test_api)
        # The same binding test under bronze's GC stress oracle: a collection
        # on every allocation, from-space poisoned afterwards, so a Value held
        # across an allocating embed call crashes or reads garbage here
        # instead of passing by luck. `ctest -LE gcstress` skips it.
        add_test(NAME brosoundml_test_api_gcstress COMMAND brosoundml_test_api)
        set_tests_properties(brosoundml_test_api_gcstress PROPERTIES LABELS gcstress)
        if(WIN32)
            set_tests_properties(brosoundml_test_api PROPERTIES
                ENVIRONMENT "PATH=$<TARGET_FILE_DIR:bronze_runtime_shared>;$<TARGET_FILE_DIR:brosoundml_test_api>;$ENV{PATH}")
            set_tests_properties(brosoundml_test_api_gcstress PROPERTIES
                ENVIRONMENT "BRONZE_GC_STRESS=1;BRONZE_GC_POISON=1;PATH=$<TARGET_FILE_DIR:bronze_runtime_shared>;$<TARGET_FILE_DIR:brosoundml_test_api>;$ENV{PATH}")
        else()
            set_tests_properties(brosoundml_test_api_gcstress PROPERTIES
                ENVIRONMENT "BRONZE_GC_STRESS=1;BRONZE_GC_POISON=1")
        endif()
    endif()

    add_executable(test_voice_agent_api test_voice_agent_api.cpp)
    target_include_directories(test_voice_agent_api PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/api
    )
    target_link_libraries(test_voice_agent_api PRIVATE
        brosoundml_api
        bronze_runtime_shared
    )
    if(MSVC)
        target_compile_options(test_voice_agent_api PRIVATE /W4)
    else()
        target_compile_options(test_voice_agent_api PRIVATE -Wall -Wextra)
    endif()
    if(WIN32)
        add_custom_command(TARGET test_voice_agent_api POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:test_voice_agent_api>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:test_voice_agent_api>
        )
    endif()
    if(NOT BRASS_HOST_BACKEND)
        message(STATUS "brosoundml: test_voice_agent_api not registered (brass has no code generator for this target)")
    else()
        add_test(NAME test_voice_agent_api COMMAND test_voice_agent_api)
        add_test(NAME test_voice_agent_api_gcstress COMMAND test_voice_agent_api)
        set_tests_properties(test_voice_agent_api_gcstress PROPERTIES LABELS gcstress)
        if(WIN32)
            set_tests_properties(test_voice_agent_api PROPERTIES
                ENVIRONMENT "PATH=$<TARGET_FILE_DIR:bronze_runtime_shared>;$<TARGET_FILE_DIR:test_voice_agent_api>;$ENV{PATH}")
            set_tests_properties(test_voice_agent_api_gcstress PROPERTIES
                ENVIRONMENT "BRONZE_GC_STRESS=1;BRONZE_GC_POISON=1;PATH=$<TARGET_FILE_DIR:bronze_runtime_shared>;$<TARGET_FILE_DIR:test_voice_agent_api>;$ENV{PATH}")
        else()
            set_tests_properties(test_voice_agent_api_gcstress PROPERTIES
                ENVIRONMENT "BRONZE_GC_STRESS=1;BRONZE_GC_POISON=1")
        endif()
    endif()

    # Real model loads + the async (onReady / onDone) paths from JavaScript.
    # Each section skips when its weights are absent under <repo>/weights.
    add_executable(brosoundml_test_api_weights test_soundml_api_weights.cpp)
    target_include_directories(brosoundml_test_api_weights PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/api
    )
    target_link_libraries(brosoundml_test_api_weights PRIVATE
        brosoundml_api
        bronze_runtime_shared
    )
    target_compile_definitions(brosoundml_test_api_weights PRIVATE
        BROSOUNDML_REPO_DIR="${CMAKE_SOURCE_DIR}")
    if(MSVC)
        target_compile_options(brosoundml_test_api_weights PRIVATE /W4)
    else()
        target_compile_options(brosoundml_test_api_weights PRIVATE -Wall -Wextra)
    endif()
    if(WIN32)
        add_custom_command(TARGET brosoundml_test_api_weights POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:brosoundml_test_api_weights>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:brosoundml_test_api_weights>
        )
    endif()
    if(BRASS_HOST_BACKEND)
        add_test(NAME brosoundml_test_api_weights COMMAND brosoundml_test_api_weights)
        add_test(NAME brosoundml_test_api_weights_gcstress COMMAND brosoundml_test_api_weights)
        set_tests_properties(brosoundml_test_api_weights_gcstress PROPERTIES LABELS gcstress)
        if(WIN32)
            set_tests_properties(brosoundml_test_api_weights PROPERTIES
                ENVIRONMENT "PATH=$<TARGET_FILE_DIR:bronze_runtime_shared>;$<TARGET_FILE_DIR:brosoundml_test_api_weights>;$ENV{PATH}")
            set_tests_properties(brosoundml_test_api_weights_gcstress PROPERTIES
                ENVIRONMENT "BRONZE_GC_STRESS=1;BRONZE_GC_POISON=1;PATH=$<TARGET_FILE_DIR:bronze_runtime_shared>;$<TARGET_FILE_DIR:brosoundml_test_api_weights>;$ENV{PATH}")
        else()
            set_tests_properties(brosoundml_test_api_weights_gcstress PROPERTIES
                ENVIRONMENT "BRONZE_GC_STRESS=1;BRONZE_GC_POISON=1")
        endif()
    endif()
endif()
