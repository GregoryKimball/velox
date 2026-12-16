# Copyright (c) Facebook, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
include_guard(GLOBAL)

# Use the same cuCollections revision as the pinned cuDF release.
include("${CMAKE_CURRENT_LIST_DIR}/rapids-cmake-source.cmake")
FetchContent_MakeAvailable(rapids-cmake)
FetchContent_GetProperties(rapids-cmake SOURCE_DIR VELOX_RAPIDS_CMAKE_SOURCE_DIR)
block()
  file(READ "${VELOX_RAPIDS_CMAKE_SOURCE_DIR}/rapids-cmake/cpm/versions.json" versions)
  string(JSON VELOX_cuco_SOURCE_URL GET "${versions}" packages cuco url)
  string(JSON checksum GET "${versions}" packages cuco url_hash)
  string(REPLACE "SHA256=" "" VELOX_cuco_BUILD_SHA256_CHECKSUM "${checksum}")
  velox_resolve_dependency_url(cuco)

  # Otherwise cuco downloads RAPIDS.cmake from the main branch.
  file(
    WRITE
    "${FETCHCONTENT_BASE_DIR}/cuco-build/CUCO_RAPIDS.cmake"
    "include(\"${VELOX_RAPIDS_CMAKE_SOURCE_DIR}/RAPIDS.cmake\")\n"
  )
  set(BUILD_TESTS OFF)
  set(BUILD_BENCHMARKS OFF)
  set(BUILD_EXAMPLES OFF)
  set(INSTALL_CUCO OFF)
  FetchContent_Declare(
    cuco
    URL ${VELOX_cuco_SOURCE_URL}
    URL_HASH ${VELOX_cuco_BUILD_SHA256_CHECKSUM}
    UPDATE_DISCONNECTED 1
  )
  FetchContent_MakeAvailable(cuco)
endblock()
