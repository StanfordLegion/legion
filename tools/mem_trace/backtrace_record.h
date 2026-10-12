/* Copyright 2026 Stanford University, NVIDIA Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef __BACKTRACE_RECORD_H__
#define __BACKTRACE_RECORD_H__

#include <stdint.h>

#define BT_MAX_FRAMES 62

/* Fixed 512-byte record for atomic pwrite */
typedef struct BacktraceRecord {
    uintptr_t hash;          /* 8 bytes */
    uint32_t  depth;         /* 4 bytes */
    uint32_t  _pad;          /* 4 bytes padding */
    uintptr_t pcs[BT_MAX_FRAMES]; /* 62 * 8 = 496 bytes */
                             /* total: 512 bytes */
} BacktraceRecord;

#endif /* __BACKTRACE_RECORD_H__ */
