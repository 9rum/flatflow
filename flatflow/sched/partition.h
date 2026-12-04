// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <iterator>

#include "absl/base/optimization.h"
#include "absl/log/check.h"

namespace flatflow {

namespace detail {

// Partitions the elements in the given range [`first`, `last`) into `k` subsets
// using the balanced largest differencing method (BLDM) from the paper "The
// Differencing Algorithm LDM for Partitioning: A Proof of a Conjecture of
// Karmarkar and Karp", a variant of LDM for balanced number partitioning with
// larger cardinalities.
// See https://www.jstor.org/stable/3690207.
//
// NOTE: Description of the algorithm and the proof of performance ratios are
// provided by Michiels, Aarts, Korst, van Leeuwen and Spieksma from the paper
// "Computer-assisted proof of performance ratios for the Differencing Method".
// See https://www.sciencedirect.com/science/article/pii/S1572528611000508.
template <typename RandomAccessIterator, typename Proj>
constexpr void bldm(RandomAccessIterator first, RandomAccessIterator last,
                    std::iter_difference_t<RandomAccessIterator> k,
                    Proj proj) noexcept {
  // TODO: implement BLDM
}

// Partitions the elements in the given range [`first`, `last`) into `k` subsets
// using the Meld algorithm from the paper "Heuristic Algorithms for Balanced
// Multi-Way Number Partitioning", which is designed for skewed data where BLDM
// falls short.
// See https://ijcai.org/proceedings/2011/0122.pdf.
template <typename RandomAccessIterator, typename Proj>
constexpr void meld(RandomAccessIterator first, RandomAccessIterator last,
                    std::iter_difference_t<RandomAccessIterator> k,
                    Proj proj) noexcept {
  // TODO: implement Meld
}

}  // namespace detail

// An option to select approximation algorithm to use for balanced multi-way
// number partitioning.
enum class Heuristic : uint8_t {
  kBldm,
  kMeld,
};

// Reorders the elements in the given range [`first`, `last`) into `k` subsets
// of equal cardinality. The objective is to minimize the spread between the
// maximum and minimum subset sum with respect to the projection `proj`. The
// resulting subsets are placed one after another in ascending order of their
// subset sums.
//
// The current implementation adopts Meld by default, a heuristic algorithm
// tailored for skewed distributions. The balanced largest differencing method
// (BLDM) can be used instead by setting `heuristic` to `Heuristic::kBldm`.
//
// There is another heuristic algorithm for balanced multi-way number
// partitioning; LRM by Zhang, Mouratidis and Pang from the paper "Heuristic
// Algorithms for Balanced Multi-Way Number Partitioning" is designed for
// uniform distributions with odd cardinality.
// See https://ijcai.org/proceedings/2011/0122.pdf.
//
// CAVEATS
//
//  - The elements must be sorted in ascending order with respect to the
//    projection `proj`.
//  - `k` must be positive and divide the number of elements unless the given
//    range is empty.
template <typename RandomAccessIterator, typename Proj = std::identity>
constexpr void partition(RandomAccessIterator first, RandomAccessIterator last,
                         std::iter_difference_t<RandomAccessIterator> k,
                         Proj proj = {},
                         Heuristic heuristic = Heuristic::kMeld) noexcept {
  if (first == last) {
    return;
  }

  CHECK_GT(k, 0);
  CHECK_EQ((last - first) % k, 0);

  switch (heuristic) {
    case Heuristic::kBldm:
      detail::bldm(first, last, k, proj);
      return;
    case Heuristic::kMeld:
      detail::meld(first, last, k, proj);
      return;
  }

  ABSL_UNREACHABLE();
}

}  // namespace flatflow
