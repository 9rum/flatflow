// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <compare>  // IWYU pragma: keep
#include <cstdint>
#include <functional>
#include <iterator>
#include <numeric>
#include <utility>
#include <vector>

#include "absl/base/optimization.h"
#include "absl/log/check.h"
#include "hwy/base.h"
#include "hwy/contrib/sort/order.h"
#include "hwy/contrib/sort/vqsort.h"

namespace flatflow {

namespace detail {

// Preallocated storage for the subsets of k-tuples where each subset is a
// circular forward list identified by its tail.
template <typename ForwardIterator, typename Proj>
class Arena {
 public:
  constexpr Arena(ForwardIterator first, ForwardIterator last,
                  std::iter_difference_t<ForwardIterator> k, Proj proj) noexcept
      : keys_(k),
        sums_(std::ranges::distance(first, last)),
        links_(sums_.size()) {
    std::ranges::transform(first, last, sums_.begin(), proj);
    std::iota(links_.begin(), links_.end(),
              std::iter_difference_t<ForwardIterator>());
    tails_ = links_;
  }

 private:
  template <typename, typename>
  friend class Tuple;

  std::vector<hwy::uint128_t> keys_;
  std::vector<std::iter_value_t<std::projected<ForwardIterator, Proj>>> sums_;
  std::vector<std::iter_difference_t<ForwardIterator>> links_;
  std::vector<std::iter_difference_t<ForwardIterator>> tails_;
};

// Auxiliary structure for the balanced largest differencing method and its
// variants.
template <typename ForwardIterator, typename Proj>
class Tuple {
 public:
  constexpr Tuple(std::iter_difference_t<ForwardIterator> offset,
                  std::iter_difference_t<ForwardIterator> k,
                  const Arena<ForwardIterator, Proj> &arena) noexcept
      : spread_(arena.sums_[arena.tails_[offset + k - 1]] -
                arena.sums_[arena.tails_[offset]]),
        offset_(offset) {}

  // Differences `*this` and `other` by joining the subset with the smallest sum
  // in `*this` with the subset with the largest sum in `other`, the subset with
  // the second smallest sum in `*this` with the subset with the second largest
  // sum in `other`, and so on.
  void fold(Tuple other, std::iter_difference_t<ForwardIterator> k,
            Arena<ForwardIterator, Proj> &arena) noexcept {
    for (std::iter_difference_t<ForwardIterator> index = 0; index < k;
         ++index) {
      const auto lhs = arena.tails_[offset_ + index];
      const auto rhs = arena.tails_[other.offset_ + k - 1 - index];
      std::swap(arena.links_[lhs], arena.links_[rhs]);
      arena.sums_[lhs] += arena.sums_[rhs];
      arena.keys_[index] = hwy::uint128_t(lhs, arena.sums_[lhs] ^ INT64_MIN);
    }

    hwy::VQSort(arena.keys_.data(), k, hwy::SortAscending());
    std::ranges::transform(arena.keys_, arena.tails_.begin() + offset_,
                           &hwy::uint128_t::lo);

    spread_ = arena.sums_[arena.tails_[offset_ + k - 1]] -
              arena.sums_[arena.tails_[offset_]];
  }

  // Permutes the elements in the given range [`first`, `last`) such that the
  // subsets of `*this` are placed one after another in ascending order of their
  // subset sums.
  void permute(ForwardIterator first, ForwardIterator last,
               std::iter_difference_t<ForwardIterator> k,
               const Arena<ForwardIterator, Proj> &arena) const noexcept {
    auto buffer =
        std::vector(std::move_iterator(first), std::move_iterator(last));

    for (std::iter_difference_t<ForwardIterator> index = 0; index < k;
         ++index, ++first) {
      const auto tail = arena.tails_[offset_ + index];
      for (auto head = arena.links_[tail]; head != tail;
           head = arena.links_[head], ++first) {
        *first = std::move(buffer[head]);
      }
      *first = std::move(buffer[tail]);
    }
  }

  friend constexpr auto operator<=>(const Tuple &,
                                    const Tuple &) noexcept = default;

 private:
  std::iter_value_t<std::projected<ForwardIterator, Proj>> spread_;
  std::iter_difference_t<ForwardIterator> offset_;
};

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
template <typename ForwardIterator, typename Proj>
void bldm(ForwardIterator first, ForwardIterator last,
          std::iter_difference_t<ForwardIterator> k, Proj proj) noexcept {
  const auto n = std::ranges::distance(first, last);

  auto arena = Arena(first, last, k, proj);

  auto heap = std::vector<Tuple<ForwardIterator, Proj>>();
  heap.reserve(n / k);

  // BLDM starts with a sequence of k-tuples, each of which is obtained from the
  // `k` smallest remaining items.
  for (std::iter_difference_t<ForwardIterator> offset = 0; offset < n;
       offset += k) {
    heap.emplace_back(offset, k, arena);
  }
  std::make_heap(heap.begin(), heap.end());

  // Next, the algorithm selects two k-tuples from the sequence, for which the
  // difference between the maximum and minimum subset sum is largest. These two
  // k-tuples are combined into a new k-tuple by joining the subset with the
  // smallest sum in one k-tuple with the subset with the largest sum in another
  // k-tuple, the subset with the second smallest sum in one k-tuple with the
  // subset with the second largest sum in another k-tuple, and so on. This
  // process is called differencing the k-tuples. The combined k-tuple replaces
  // the two k-tuples in the sequence and we iterate this differencing operation
  // until only one k-tuple in the sequence remains, which is the final tuple
  // produced by BLDM.
  while (1 < heap.size()) {
    std::pop_heap(heap.begin(), heap.end());
    auto tuple = heap.back();
    heap.pop_back();
    std::pop_heap(heap.begin(), heap.end());
    tuple.fold(heap.back(), k, arena);
    heap.back() = tuple;
    std::push_heap(heap.begin(), heap.end());
  }

  heap.front().permute(first, last, k, arena);
}

// Partitions the elements in the given range [`first`, `last`) into `k` subsets
// using the Meld algorithm from the paper "Heuristic Algorithms for Balanced
// Multi-Way Number Partitioning", which is designed for skewed data where BLDM
// falls short.
// See https://ijcai.org/proceedings/2011/0122.pdf.
template <typename ForwardIterator, typename Proj>
void meld(ForwardIterator first, ForwardIterator last,
          std::iter_difference_t<ForwardIterator> k, Proj proj) noexcept {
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
template <typename ForwardIterator, typename Proj = std::identity>
void partition(ForwardIterator first, ForwardIterator last,
               std::iter_difference_t<ForwardIterator> k, Proj proj = {},
               Heuristic heuristic = Heuristic::kMeld) noexcept {
  if (first == last || k == 1) {
    return;
  }

  CHECK_GT(k, 0);
  CHECK_EQ(std::ranges::distance(first, last) % k, 0);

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
