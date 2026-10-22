# Copyright 2026 Stanford University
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

ifndef LG_RT_DIR
$(error LG_RT_DIR variable is not defined, aborting build)
endif

DEBUG           ?= 1
OUTPUT_LEVEL    ?= LEVEL_INFO
USE_CUDA        ?= 0
USE_GASNET      ?= 0
USE_HDF         ?= 0
ALT_MAPPERS     ?= 0

OUTFILE         ?= indirect_copy
GEN_SRC         ?= indirect_copy.cc
GEN_GPU_SRC     ?=

include $(LG_RT_DIR)/runtime.mk
