# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
include(ExternalProject)

if(USE_MRVL)
  IF (CMAKE_BUILD_TYPE MATCHES "Debug")
    add_definitions(-DMRVL_INTERNAL_DEBUG_CODE_ONLY=1)
  ENDIF ()

  # Mrvl Module
  message(STATUS "Build with Mrvl support")
  add_definitions(-DTVM_USE_MRVL=1)
  # FIXME: find_livrary(MRVL_LIB Mrvl)
  file(GLOB RUNTIME_MRVL_SRCS
    src/runtime/contrib/mrvl/mrvl_runtime.cc
    src/runtime/contrib/mrvl/mrvl_sw_runtime_lib.cc
    src/runtime/contrib/mrvl/mrvl_sw_runtime_lib.h
    src/runtime/contrib/mrvl/mrvl_hw_runtime.cc
  )
  list(APPEND RUNTIME_SRCS ${RUNTIME_MRVL_SRCS})

  file(GLOB COMPILER_MRVL_SRCS
    src/relay/backend/contrib/mrvl/codegen.cc
    src/relay/backend/contrib/mrvl/compiler_attr.cc
    src/relay/backend/contrib/mrvl/mrvl_ir_json_utils.cc  # Marvell Internal ONLY
    src/relay/backend/contrib/mrvl/mrvl_regions.cc
    src/relay/backend/contrib/mrvl/sim_quantize_identity.cc
    src/relay/backend/contrib/mrvl/simplify_reshape_multiply.cc
    src/relay/backend/contrib/mrvl/simplify_transpose_reshape.cc
    src/relay/backend/contrib/mrvl/simplify_transpose_simulated_quantize.cc
    src/relay/backend/contrib/mrvl/simplify_consecutive_simulated_quantize.cc
    src/relay/backend/contrib/mrvl/simplify_batchnorm.cc
  )
  list(APPEND COMPILER_SRCS ${COMPILER_MRVL_SRCS})

endif(USE_MRVL)
