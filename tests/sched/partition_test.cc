// SPDX-License-Identifier: Apache-2.0

#include "flatflow/sched/partition.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"

namespace flatflow {
namespace {

constexpr auto kMu = 595.2844634189998;
constexpr auto kSigma = 952.6487919361658;

// Tests whether the underlying bytes of a k-tuple can be copied by
// `std::memcpy` or `std::memmove`.
static_assert(std::is_trivially_copyable_v<
              detail::Tuple<std::vector<int64_t>::iterator, std::identity>>);

// Tests whether BLDM partitions numbers under a uniform distribution into
// balanced subsets sorted in ascending order of their subset sums.
TEST(PartitionTest, BldmWithUniformDistribution) {
  auto numbers = std::vector<int64_t>();
  numbers.reserve(65536);
  for (int64_t number = 1; number < 8193; ++number) {
    numbers.insert(numbers.end(), 8, number);
  }

  // Differencing two k-tuples yields a spread no larger than the larger of
  // theirs, so the final spread never exceeds that of the initial k-tuples.
  auto bound = int64_t();
  for (auto first = numbers.begin(); first != numbers.end(); first += 1024) {
    bound = std::max(bound, first[1023] - first[0]);
  }

  partition(numbers.begin(), numbers.end(), 1024, {}, Heuristic::kBldm);

  auto sums = std::vector<int64_t>();
  sums.reserve(1024);
  for (auto first = numbers.begin(); first != numbers.end(); first += 64) {
    sums.emplace_back(std::reduce(first, first + 64));
  }

  ASSERT_TRUE(std::ranges::is_sorted(sums));
  ASSERT_LE(sums.back() - sums.front(), bound);
}

// Tests whether BLDM partitions numbers under a log-normal distribution into
// balanced subsets sorted in ascending order of their subset sums.
TEST(PartitionTest, BldmWithLognormalDistribution) {
  auto rng = std::mt19937();
  auto dist = std::lognormal_distribution(kMu, kSigma);

  auto numbers = std::vector<int64_t>();
  numbers.reserve(65536);
  while (numbers.size() < 65536) {
    const auto number = dist(rng);
    if (0.5 <= number && number < 8192.5) {
      numbers.emplace_back(std::llround(number));
    }
  }
  std::ranges::sort(numbers);

  auto bound = int64_t();
  for (auto first = numbers.begin(); first != numbers.end(); first += 1024) {
    bound = std::max(bound, first[1023] - first[0]);
  }

  partition(numbers.begin(), numbers.end(), 1024, {}, Heuristic::kBldm);

  auto sums = std::vector<int64_t>();
  sums.reserve(1024);
  for (auto first = numbers.begin(); first != numbers.end(); first += 64) {
    sums.emplace_back(std::reduce(first, first + 64));
  }

  ASSERT_TRUE(std::ranges::is_sorted(sums));
  ASSERT_LE(sums.back() - sums.front(), bound);
}

}  // namespace
}  // namespace flatflow
