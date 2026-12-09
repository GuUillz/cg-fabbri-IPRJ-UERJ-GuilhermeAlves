add_executable(hello hello-headless.cpp)
target_link_libraries(hello Vulkan::Vulkan)
# target_link_libraries(hello0 basics)

# hello-triangle: janela com GLFW (Fedora: sudo dnf install glfw-devel)
find_package(glfw3 QUIET)
if (glfw3_FOUND)
  add_executable(hello-triangle hello-triangle.cpp)
  target_compile_features(hello-triangle PRIVATE cxx_std_17)
  target_link_libraries(hello-triangle Vulkan::Vulkan glfw)
else()
  message(STATUS "GLFW não encontrado: hello-triangle não será compilado")
endif()

# hello-nurbs: letras G e V como curvas NURBS com tesselação adaptativa
if (glfw3_FOUND)
  add_executable(hello-nurbs hello-nurbs.cpp)
  target_compile_features(hello-nurbs PRIVATE cxx_std_17)
  target_link_libraries(hello-nurbs Vulkan::Vulkan glfw)
endif()

# hello-occlusion1: teste de oclusão analítico (sem Z-buffer) do vértice A do V
if (glfw3_FOUND)
  add_executable(hello-occlusion1 hello-occlusion1.cpp)
  target_compile_features(hello-occlusion1 PRIVATE cxx_std_17)
  target_link_libraries(hello-occlusion1 Vulkan::Vulkan glfw)
endif()

# hello-occlusion2: mesmo teste do vértice A, agora usando Z-buffer
if (glfw3_FOUND)
  add_executable(hello-occlusion2 hello-occlusion2.cpp)
  target_compile_features(hello-occlusion2 PRIVATE cxx_std_17)
  target_link_libraries(hello-occlusion2 Vulkan::Vulkan glfw)
endif()
