// Seven-vertex coefficient oracle. The on-disk event code selects a Gram entry.
// Its bitwise complement marks an outside edge for a four-root perturbation.
#include <algorithm>
#include <array>
#include <cstdint>
#include <immintrin.h>
#include <vector>

struct Projection {
  uint64_t mask = 0;
  std::array<std::array<uint32_t, 256>, 3> table{};
  Projection(const int *positions, int count) {
    for (int j = 0; j < count; ++j)
      mask |= uint64_t(1) << positions[j];
    for (int j = 0; j < count; ++j) {
      int rank =
          __builtin_popcountll(mask & ((uint64_t(1) << positions[j]) - 1));
      for (int v = 0; v < 256; ++v)
        if ((v >> (rank % 8)) & 1)
          table[rank / 8][v] |= uint32_t(1) << j;
    }
  }
  uint32_t operator()(uint64_t h) const {
    uint32_t x = _pext_u64(h, mask);
    return table[0][x & 255] | table[1][(x >> 8) & 255] | table[2][x >> 16];
  }
};

extern "C" int encode(int n, const uint64_t *hosts, int np, int bits,
                      const int *positions, const int *lookup,
                      const int *offset, const int *dim, int events,
                      const int *pairs, const uint64_t *outside, int *out) {
  std::vector<Projection> maps;
  for (int k = 0; k < np; ++k)
    maps.emplace_back(positions + k * bits, bits);
  int bad = 0;
#pragma omp parallel reduction(+ : bad)
  {
    std::vector<int> flags(np);
#pragma omp for schedule(static)
    for (int i = 0; i < n; ++i) {
      for (int k = 0; k < np; ++k)
        flags[k] = lookup[maps[k](hosts[i])];
      for (int j = 0; j < events; ++j) {
        int x = flags[pairs[2 * j]], y = flags[pairs[2 * j + 1]];
        if (x < 0 || y < 0 || (x >> 12) != (y >> 12)) {
          ++bad;
          continue;
        }
        int block = x >> 12;
        int code = offset[block] + (x & 4095) * dim[block] + (y & 4095);
        out[size_t(i) * events + j] = (hosts[i] & outside[j]) ? ~code : code;
      }
    }
  }
  return bad != 0;
}

extern "C" void evaluate(int n, int events, const int *codes,
                         const double *gram, double u, int second,
                         double *score) {
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; ++i) {
    const int *row = codes + size_t(i) * events;
    double value = 0;
    if (second) {
      for (int j = 0; j < events; ++j) {
        int k = row[j];
        value += k < 0 ? (u - 1) * gram[~k] : u * gram[k];
      }
    } else {
      for (int j = 0; j < events; ++j) {
        int k = row[j];
        value += gram[k < 0 ? ~k : k];
      }
    }
    score[i] += value;
  }
}
