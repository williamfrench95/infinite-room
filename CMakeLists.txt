cmake_minimum_required(VERSION 3.22)

# macOS: must be set before project(). APPLE is not defined yet here, CMAKE_HOST_APPLE is.
# An explicit -DCMAKE_OSX_DEPLOYMENT_TARGET or MACOSX_DEPLOYMENT_TARGET in the environment wins.
if(CMAKE_HOST_APPLE AND NOT CMAKE_OSX_DEPLOYMENT_TARGET AND NOT DEFINED ENV{MACOSX_DEPLOYMENT_TARGET})
    set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "Minimum macOS version")
endif()

project(InfiniteRoom VERSION 2.1.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(INFINITE_ROOM_BUILD_TOOLS "Build the InfiniteRoomRender offline render / test tool" ON)

# ─── JUCE ────────────────────────────────────────────────────────────────────
add_subdirectory(ThirdParty/JUCE)

# ─── ONNX Runtime ────────────────────────────────────────────────────────────
# Layouts accepted:
#   * NuGet Microsoft.ML.OnnxRuntime.DirectML (what build_windows.ps1 downloads):
#       ORT_DIR = .../runtimes/win-x64/native   (onnxruntime.dll + .lib here)
#       ORT_INCLUDE_DIR = .../build/native/include
#   * GitHub release archive onnxruntime-<platform>-<ver> (lib/, include/):
#       Windows onnxruntime-win-x64-1.18.1            lib/onnxruntime.dll
#       macOS   onnxruntime-osx-universal2-1.18.1     lib/libonnxruntime.1.18.1.dylib (+ symlink)
#       Linux   onnxruntime-linux-x64-1.18.1          lib/libonnxruntime.so.1.18.1 (+ symlink)
if(NOT ORT_DIR)
    if(WIN32)
        set(ORT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ThirdParty/onnxruntime/onnxruntime-win-x64-1.18.1")
    elseif(APPLE)
        set(ORT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ThirdParty/onnxruntime/onnxruntime-osx-universal2-1.18.1")
    else()
        set(ORT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ThirdParty/onnxruntime/onnxruntime-linux-x64-1.18.1")
    endif()
endif()
if(EXISTS "${ORT_DIR}/lib/onnxruntime.lib"
   OR EXISTS "${ORT_DIR}/lib/libonnxruntime.dylib" OR EXISTS "${ORT_DIR}/lib/libonnxruntime.1.18.1.dylib"
   OR EXISTS "${ORT_DIR}/lib/libonnxruntime.so"    OR EXISTS "${ORT_DIR}/lib/libonnxruntime.so.1.18.1")
    set(ORT_LIB_DIR "${ORT_DIR}/lib")
else()
    set(ORT_LIB_DIR "${ORT_DIR}")
endif()
if(NOT ORT_INCLUDE_DIR)
    set(ORT_INCLUDE_DIR "${ORT_DIR}/include")
endif()
message(STATUS "ONNX Runtime lib dir : ${ORT_LIB_DIR}")
message(STATUS "ONNX Runtime include : ${ORT_INCLUDE_DIR}")

# Headers only, on every platform. The runtime is loaded at run time by absolute path from the
# binary's own folder or its bundle's Contents/Resources (ONNXEngine::ensureRuntimeLoaded):
# Windows 11 ships an older onnxruntime.dll in System32, and a plugin's implicit imports resolve
# through the HOST's search order, which reaches System32 before the plugin folder. An
# import-library link therefore binds hosted plugins to the wrong runtime and crashes on the
# first API call (seen in Ableton Live 12.4). macOS and Linux use dlopen the same way, so
# no rpath or install-name fixups are needed.
add_library(onnxruntime INTERFACE)
target_include_directories(onnxruntime INTERFACE "${ORT_INCLUDE_DIR}")
target_link_libraries(onnxruntime INTERFACE ${CMAKE_DL_LIBS})   # dlopen (empty on Windows/macOS)

# Runtime files shipped with every binary:
#   Windows: onnxruntime.dll, onnxruntime_providers_shared.dll and (DirectML package) DirectML.dll
#   macOS/Linux: the real library files; symlinks are skipped (copying one duplicates its target,
#   and the loader asks for the versioned name first).
if(WIN32)
    file(GLOB ORT_RUNTIME_LIBS "${ORT_LIB_DIR}/*.dll")
else()
    if(APPLE)
        file(GLOB _ort_candidates "${ORT_LIB_DIR}/*.dylib")
    else()
        file(GLOB _ort_candidates "${ORT_LIB_DIR}/*.so*")
    endif()
    set(ORT_RUNTIME_LIBS "")
    foreach(_lib IN LISTS _ort_candidates)
        if(NOT IS_SYMLINK "${_lib}")
            list(APPEND ORT_RUNTIME_LIBS "${_lib}")
        endif()
    endforeach()
endif()
if(NOT ORT_RUNTIME_LIBS)
    message(WARNING "No ONNX Runtime library found in ${ORT_LIB_DIR} — binaries will run the fallback reverb")
endif()

# ─── Model file ──────────────────────────────────────────────────────────────
# Not tracked in git (139 MB). Put it at Resources/reverb_model_v7.onnx; the build copies it
# next to every binary that needs it. Without it the plugin runs its fallback reverb.
set(INFINITE_ROOM_MODEL_FILE "${CMAKE_CURRENT_SOURCE_DIR}/Resources/reverb_model_v7.onnx")
if(NOT EXISTS "${INFINITE_ROOM_MODEL_FILE}")
    message(WARNING "Model not found at ${INFINITE_ROOM_MODEL_FILE} — binaries will be built without it")
endif()

# ─── Bundled fonts (OFL; Resources/fonts) ────────────────────────────────────
juce_add_binary_data(InfiniteRoomFonts
    HEADER_NAME InfiniteRoomFonts.h
    NAMESPACE   irfonts
    SOURCES
        Resources/fonts/Archivo-Variable.ttf
        Resources/fonts/FamiljenGrotesk-Variable.ttf
        Resources/fonts/JetBrainsMono-Variable.ttf
)
set_target_properties(InfiniteRoomFonts PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ─── Shared source list / definitions ────────────────────────────────────────
set(INFINITE_ROOM_SOURCES
    Source/PluginProcessor.cpp
    Source/PluginEditor.cpp
    Source/Parameters.cpp
    Source/PresetControl.cpp
    Source/FilePlayer.cpp
    Source/Exporter.cpp
    Source/OfflineRenderer.cpp
    Source/dsp/ConvolverRoom.cpp
    Source/dsp/PartitionedSection.cpp
    Source/dsp/RoomConvolver.cpp
    Source/dsp/TailConvolver.cpp
    Source/model/IRAnalysis.cpp
    Source/model/IRConditioner.cpp
    Source/model/IRResampler.cpp
    Source/model/InferenceEngine.cpp
    Source/model/ModelFile.cpp
    Source/model/OrtRuntime.cpp
    Source/model/RoomGenerator.cpp
    Source/model/SyntheticTail.cpp
    Source/ui/InfiniteRoomLookAndFeel.cpp
    Source/ui/Knob.cpp
    Source/ui/FilePlayerBar.cpp
    Source/ui/DecayView.cpp
    Source/ui/MorphPadView.cpp
    Source/ui/RoomStage.cpp
    Source/ui/RoomMotion.cpp
    Source/ui/RoomGLResources.cpp
    Source/ui/RoomGLRenderer.cpp
    Source/ui/RoomSoftwareRenderer.cpp
)
set(INFINITE_ROOM_DEFINITIONS
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0
    JUCE_DISPLAY_SPLASH_SCREEN=0
    JUCE_MODAL_LOOPS_PERMITTED=0
    NOMINMAX=1
    ORT_API_MANUAL_INIT=1
    INFINITE_ROOM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    INFINITE_ROOM_VERSION="${PROJECT_VERSION}"
)
if(APPLE)
    list(APPEND INFINITE_ROOM_DEFINITIONS GL_SILENCE_DEPRECATION=1)
endif()

function(infinite_room_apply_compile_options target)
    if(MSVC)
        # /Zi: release builds carry symbols so a host crash dump can be read (PDB next to the binary)
        target_compile_options(${target} PRIVATE /O2 /Zi /MP /W3 /EHsc /utf-8 /wd4244 /wd4267 /wd4305)
    else()
        # -fno-finite-math-only: keep isfinite/isnan meaningful (the render tool's JSON uses them)
        target_compile_options(${target} PRIVATE -O2 -ffast-math -fno-finite-math-only -funroll-loops)
        # -msse4.1 only for a single-architecture x86_64 build: a universal (arm64;x86_64) macOS
        # build compiles every file for arm64 too, where the flag is an error.
        if(NOT CMAKE_OSX_ARCHITECTURES)
            target_compile_options(${target} PRIVATE
                $<$<STREQUAL:${CMAKE_SYSTEM_PROCESSOR},x86_64>:-msse4.1>)
        elseif(CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
            target_compile_options(${target} PRIVATE -msse4.1)
        endif()
    endif()
endfunction()

# Copies the ORT runtime libraries and the model into a directory (generator expression allowed):
# next to the binary on Windows/Linux, the bundle's Contents/Resources on macOS.
function(infinite_room_copy_runtime target dest_dir)
    if(NOT WIN32 AND ORT_RUNTIME_LIBS)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "${dest_dir}")
    endif()
    foreach(lib ${ORT_RUNTIME_LIBS})
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${lib}" "${dest_dir}/")
    endforeach()
    if(EXISTS "${INFINITE_ROOM_MODEL_FILE}")
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "${dest_dir}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${INFINITE_ROOM_MODEL_FILE}" "${dest_dir}/reverb_model_v7.onnx")
    endif()
endfunction()

# ─── Plugin ──────────────────────────────────────────────────────────────────
if(APPLE)
    set(INFINITE_ROOM_FORMATS VST3 AU Standalone)
    # The standalone opens the audio input; without a usage string macOS refuses (or kills) it.
    set(INFINITE_ROOM_APPLE_PLUGIN_ARGS
        MICROPHONE_PERMISSION_ENABLED TRUE
        MICROPHONE_PERMISSION_TEXT    "Infinite Room processes the audio input in the standalone app.")
else()
    set(INFINITE_ROOM_FORMATS VST3 Standalone)
    set(INFINITE_ROOM_APPLE_PLUGIN_ARGS "")
endif()

juce_add_plugin(InfiniteRoom
    COMPANY_NAME               "Spatial Morph"
    BUNDLE_ID                  "com.infiniteroom.plugin"
    PLUGIN_MANUFACTURER_CODE   "INRM"
    PLUGIN_CODE                "IRvb"
    FORMATS                    ${INFINITE_ROOM_FORMATS}
    PRODUCT_NAME               "Infinite Room"
    VERSION                    ${PROJECT_VERSION}
    DESCRIPTION                "Neural room reverb"
    IS_SYNTH                   FALSE
    NEEDS_MIDI_INPUT           FALSE
    NEEDS_MIDI_OUTPUT          FALSE
    IS_MIDI_EFFECT             FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    COPY_PLUGIN_AFTER_BUILD    FALSE
    VST3_CATEGORIES            "Fx" "Reverb"
    AU_MAIN_TYPE               kAudioUnitType_Effect
    ${INFINITE_ROOM_APPLE_PLUGIN_ARGS}
)

target_sources(InfiniteRoom PRIVATE ${INFINITE_ROOM_SOURCES})
target_include_directories(InfiniteRoom PRIVATE Source Source/ui ThirdParty/r8brain)
target_compile_definitions(InfiniteRoom PUBLIC
    ${INFINITE_ROOM_DEFINITIONS}
    JUCE_APPLICATION_NAME_STRING="$<TARGET_PROPERTY:InfiniteRoom,JUCE_PRODUCT_NAME>"
    JUCE_APPLICATION_VERSION_STRING="$<TARGET_PROPERTY:InfiniteRoom,JUCE_VERSION>"
)
infinite_room_apply_compile_options(InfiniteRoom)
juce_generate_juce_header(InfiniteRoom)
target_link_libraries(InfiniteRoom PRIVATE
    juce::juce_audio_utils
    juce::juce_dsp
    juce::juce_gui_extra
    juce::juce_opengl
    InfiniteRoomFonts
    onnxruntime
)

if(MSVC)
    foreach(t InfiniteRoom_VST3 InfiniteRoom_Standalone)
        target_link_options(${t} PRIVATE /DEBUG /OPT:REF /OPT:ICF)
    endforeach()
endif()

if(APPLE)
    # macOS: runtime + model in each bundle's Contents/Resources (TARGET_FILE_DIR is
    # Contents/MacOS), where ONNXEngine and InfiniteRoomProcessor::findModelFile() look.
    foreach(t InfiniteRoom_VST3 InfiniteRoom_AU InfiniteRoom_Standalone)
        infinite_room_copy_runtime(${t} "$<TARGET_BUNDLE_CONTENT_DIR:${t}>/Resources")
    endforeach()

    # Last step for each bundle: copying into a signed bundle breaks its seal, and Apple silicon
    # refuses to load unsigned code. JUCE's own ad-hoc signing step (VST3) is added inside
    # juce_add_plugin, so it runs before the copies above; this re-signs after them. The runtime
    # dylibs are signed first because codesign rejects unsigned Mach-O files inside a bundle.
    foreach(t InfiniteRoom_VST3 InfiniteRoom_AU InfiniteRoom_Standalone)
        set(_sign_libs "")
        foreach(lib ${ORT_RUNTIME_LIBS})
            get_filename_component(_lib_name "${lib}" NAME)
            list(APPEND _sign_libs
                COMMAND codesign --force --sign - "$<TARGET_BUNDLE_CONTENT_DIR:${t}>/Resources/${_lib_name}")
        endforeach()
        add_custom_command(TARGET ${t} POST_BUILD
            ${_sign_libs}
            COMMAND codesign --force --deep --sign - "$<TARGET_BUNDLE_DIR:${t}>"
            VERBATIM)
    endforeach()
else()
    # Standalone: model + runtime next to the exe.
    infinite_room_copy_runtime(InfiniteRoom_Standalone "$<TARGET_FILE_DIR:InfiniteRoom_Standalone>")

    # VST3: runtime next to the plugin binary (Contents/x86_64-win), model in Contents/Resources,
    # which is where InfiniteRoomProcessor::findModelFile() looks.
    foreach(lib ${ORT_RUNTIME_LIBS})
        add_custom_command(TARGET InfiniteRoom_VST3 POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${lib}" "$<TARGET_FILE_DIR:InfiniteRoom_VST3>/")
    endforeach()
    if(EXISTS "${INFINITE_ROOM_MODEL_FILE}")
        add_custom_command(TARGET InfiniteRoom_VST3 POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:InfiniteRoom_VST3>/../Resources"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${INFINITE_ROOM_MODEL_FILE}"
                    "$<TARGET_FILE_DIR:InfiniteRoom_VST3>/../Resources/reverb_model_v7.onnx")
    endif()
endif()

# ─── Tests ───────────────────────────────────────────────────────────────────
# The signal processing and the room maths. Needs neither the model nor ONNX Runtime.
option(INFINITE_ROOM_BUILD_TESTS "Build the unit tests" ON)
if(INFINITE_ROOM_BUILD_TESTS)
    enable_testing()
    juce_add_console_app(InfiniteRoomTests PRODUCT_NAME "InfiniteRoomTests")
    target_sources(InfiniteRoomTests PRIVATE
        tests/Main.cpp
        tests/ConvolverTests.cpp
        tests/EffectTests.cpp
        tests/RoomTests.cpp
        Source/dsp/ConvolverRoom.cpp
        Source/dsp/PartitionedSection.cpp
        Source/dsp/RoomConvolver.cpp
        Source/dsp/TailConvolver.cpp
        Source/model/IRAnalysis.cpp
        Source/model/IRConditioner.cpp
        Source/model/IRResampler.cpp
        Source/model/SyntheticTail.cpp)
    target_include_directories(InfiniteRoomTests PRIVATE Source ThirdParty/r8brain)
    target_compile_definitions(InfiniteRoomTests PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 NOMINMAX=1)
    infinite_room_apply_compile_options(InfiniteRoomTests)
    juce_generate_juce_header(InfiniteRoomTests)
    target_link_libraries(InfiniteRoomTests PRIVATE juce::juce_dsp)
    foreach(category Convolver Effects Rooms)
        add_test(NAME ${category} COMMAND InfiniteRoomTests ${category})
    endforeach()
endif()

# ─── Offline render / test tool ──────────────────────────────────────────────
if(INFINITE_ROOM_BUILD_TOOLS)
    juce_add_console_app(InfiniteRoomRender PRODUCT_NAME "InfiniteRoomRender")
    target_sources(InfiniteRoomRender PRIVATE
        tools/render_harness/RenderMain.cpp
        ${INFINITE_ROOM_SOURCES}
    )
    target_include_directories(InfiniteRoomRender PRIVATE Source Source/ui ThirdParty/r8brain)
    # The tool pumps the message queue with runDispatchLoopUntil(), which needs modal loops on.
    set(INFINITE_ROOM_TOOL_DEFINITIONS ${INFINITE_ROOM_DEFINITIONS})
    list(FILTER INFINITE_ROOM_TOOL_DEFINITIONS EXCLUDE REGEX "^JUCE_MODAL_LOOPS_PERMITTED=")
    target_compile_definitions(InfiniteRoomRender PRIVATE
        ${INFINITE_ROOM_TOOL_DEFINITIONS}
        JUCE_MODAL_LOOPS_PERMITTED=1
        JucePlugin_Name="Infinite Room"
        JUCE_APPLICATION_NAME_STRING="InfiniteRoomRender"
        JUCE_APPLICATION_VERSION_STRING="${PROJECT_VERSION}"
        INFINITE_ROOM_RENDER_TOOL=1
    )
    infinite_room_apply_compile_options(InfiniteRoomRender)
    juce_generate_juce_header(InfiniteRoomRender)
    target_link_libraries(InfiniteRoomRender PRIVATE
        juce::juce_audio_utils
        juce::juce_dsp
        juce::juce_gui_extra
        juce::juce_opengl
        InfiniteRoomFonts
        onnxruntime
    )
    infinite_room_copy_runtime(InfiniteRoomRender "$<TARGET_FILE_DIR:InfiniteRoomRender>")

    # Loads the built VST3 the way a DAW does (foreign process, no runtime DLL next to the exe),
    # processes audio, opens the editor and reports which engine the plugin reached.
    juce_add_console_app(InfiniteRoomHostTest PRODUCT_NAME "InfiniteRoomHostTest")
    target_sources(InfiniteRoomHostTest PRIVATE tools/host_test/HostTestMain.cpp)
    target_compile_definitions(InfiniteRoomHostTest PRIVATE
        JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_PLUGINHOST_VST3=1 JUCE_MODAL_LOOPS_PERMITTED=1 NOMINMAX=1
        JUCE_APPLICATION_NAME_STRING="InfiniteRoomHostTest"
        JUCE_APPLICATION_VERSION_STRING="${PROJECT_VERSION}")
    if(MSVC)
        target_compile_options(InfiniteRoomHostTest PRIVATE /O2 /EHsc /utf-8)
    endif()
    juce_generate_juce_header(InfiniteRoomHostTest)
    target_link_libraries(InfiniteRoomHostTest PRIVATE juce::juce_audio_utils juce::juce_gui_extra)
endif()

message(STATUS "Infinite Room ${PROJECT_VERSION} configured")
message(STATUS "  Platform : ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}")
message(STATUS "  JUCE     : ${CMAKE_CURRENT_SOURCE_DIR}/ThirdParty/JUCE")
message(STATUS "  Tools    : ${INFINITE_ROOM_BUILD_TOOLS}")
