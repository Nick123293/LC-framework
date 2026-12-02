/*
This file is part of the LC framework for synthesizing high-speed parallel lossless and error-bounded lossy data compression and decompression algorithms for CPUs and GPUs.

BSD 3-Clause License

Copyright (c) 2021-2025, Noushin Azami, Alex Fallin, Brandon Burtchell, Andrew Rodriguez, Benila Jerald, Yiqian Liu, Anju Mongandampulath Akathoott, and Martin Burtscher
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

URL: The latest version of this code is available at https://github.com/burtscher/LC-framework.

Sponsor: This code is based upon work supported by the U.S. Department of Energy, Office of Science, Office of Advanced Scientific Research (ASCR), under contract DE-SC0022223.
*/

#ifndef LC_CHUNK_TOPK_H
#define LC_CHUNK_TOPK_H

#include <cstddef>

// Collective: all TPB threads must call with identical arguments. Each block
// exclusively owns its chunk's sorted (size, chain ID) results during this call.
static __device__ __forceinline__ void d_insert_chunk_topk(const long long chunk_id, const unsigned short candidate_size, const unsigned long long candidate_chain,
const unsigned int topk, unsigned short* const __restrict__ chunk_topks, unsigned long long* const __restrict__ chain_ids)
{
  if (topk == 0) return;
  const int tid = threadIdx.x;
  const std::size_t base = static_cast<std::size_t>(chunk_id) * static_cast<std::size_t>(topk);
  bool improves = false;
  if (tid == 0) {
    const size_t worst = base + topk - 1;
    const unsigned short worst_size = chunk_topks[worst];
    improves = candidate_size < worst_size ||
      (candidate_size == worst_size && candidate_chain < chain_ids[worst]);
  }
  // Broadcast the rejection decision so every thread takes the same barriers.
  if (!__syncthreads_or(improves)) return;

  // Count the entries preceding the candidate, one coalesced tile at a time.
  // Equal pairs precede it, matching the original strict insertion comparison.
  unsigned int insertion_rank = 0;
  for (unsigned int tile = 0; tile < topk; tile += TPB) {
    const unsigned int rank = tile + tid;
    bool precedes = false;
    if (rank < topk) {
      const unsigned short existing_size = chunk_topks[base + rank];
      precedes = existing_size < candidate_size ||
        (existing_size == candidate_size && chain_ids[base + rank] <= candidate_chain);
    }
    const unsigned int preceding = __syncthreads_count(precedes);
    insertion_rank += preceding;
    if (preceding < TPB) break;
  }

  // Shift from the tail in tiles. Each thread stages its source in registers
  // before any thread writes, avoiding races between overlapping source and
  // destination ranges. The second barrier protects the next tile's reads.
  for (long long end = static_cast<long long>(topk) - 1; end > insertion_rank; end -= TPB) {
    const long long rank = end - tid;
    unsigned short moved_size = 0;
    unsigned long long moved_chain = 0;
    if (rank > insertion_rank) {
      moved_size = chunk_topks[base + rank - 1];
      moved_chain = chain_ids[base + rank - 1];
    }
    __syncthreads();
    if (rank > insertion_rank) {
      chunk_topks[base + rank] = moved_size;
      chain_ids[base + rank] = moved_chain;
    }
    __syncthreads();
  }
  if (tid == 0) {
    chunk_topks[base + insertion_rank] = candidate_size;
    chain_ids[base + insertion_rank] = candidate_chain;
  }
  __syncthreads();  // Finish this insertion before the block reuses its buffers.
}

#endif

