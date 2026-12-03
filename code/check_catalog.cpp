// Check each stored orbit entry using direct byte projections of a host mask.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <vector>

namespace {
struct FlagProjection {
  std::array<std::array<int, 256>, 5> bytes{};
  FlagProjection(const int *positions, int length) {
    for (int i = 0; i < length; ++i) {
      const int source = positions[i];
      for (int value = 0; value < 256; ++value)
        if ((value >> (source % 8)) & 1)
          bytes[source / 8][value] |= 1 << i;
    }
  }

  int read(uint64_t mask) const {
    int value = 0;
    for (const auto &part : bytes) {
      value |= part[mask & 255];
      mask >>= 8;
    }
    return value;
  }
};
} // namespace

extern "C" int64_t check_events(int count, const uint64_t *hosts,
                                int patterns, int bits, const int *positions,
                                const int *lookup, const int *offsets,
                                const int *dimensions, const int *orbits,
                                int events, const int *pairs,
                                const uint64_t *outside, const int *stored) {
  std::vector<FlagProjection> projections;
  projections.reserve(patterns);
  for (int i = 0; i < patterns; ++i)
    projections.emplace_back(positions + i * bits, bits);
  int64_t errors = 0;
#pragma omp parallel reduction(+ : errors)
  {
    std::vector<int> flags(patterns);
#pragma omp for schedule(static)
    for (int row = 0; row < count; ++row) {
      const auto host = hosts[row];
      for (int i = 0; i < patterns; ++i)
        flags[i] = lookup[projections[i].read(host)];
      for (int j = 0; j < events; ++j) {
        const int left = flags[pairs[2*j]], right = flags[pairs[2*j+1]];
        if (left < 0 || right < 0 || (left >> 12) != (right >> 12)) {
          ++errors;
          continue;
        }
        const int block = left >> 12;
        const int entry = orbits[offsets[block] + (left & 4095) * dimensions[block] +
                                 (right & 4095)];
        const int expected = (host & outside[j]) ? ~entry : entry;
        if (stored[static_cast<int64_t>(row) * events + j] != expected)
          ++errors;
      }
    }
  }
  return errors;
}

// An independent canonical form uses degrees and sorted pair codegrees. The
// number of vertex orders attaining the minimum is the automorphism order.
namespace {
using Order = std::array<int, 7>;
using Relabeling = std::array<std::array<uint64_t, 256>, 5>;
}

extern "C" int64_t check_classes(int count, const uint64_t *hosts,
                                 uint64_t *canonical, int *automorphisms) {
  int position[7][7][7]{};
  std::vector<std::array<int,3>> edges;
  for (int a=0; a<7; ++a)
    for (int b=a+1; b<7; ++b)
      for (int c=b+1; c<7; ++c) {
        std::array<int,3> x{a,b,c};
        const int j=edges.size();
        edges.push_back(x);
        do { position[x[0]][x[1]][x[2]]=j; }
        while (std::next_permutation(x.begin(),x.end()));
      }
  std::vector<uint64_t> forbidden;
  for (int a=0; a<7; ++a)
    for (int b=a+1; b<7; ++b)
      for (int c=b+1; c<7; ++c)
        for (int d=c+1; d<7; ++d)
          forbidden.push_back((uint64_t{1}<<position[a][b][c]) |
                              (uint64_t{1}<<position[a][b][d]) |
                              (uint64_t{1}<<position[a][c][d]) |
                              (uint64_t{1}<<position[b][c][d]));
  std::vector<int> index(823543);
  std::vector<Relabeling> moves;
  moves.reserve(5040);
  Order permutation{0,1,2,3,4,5,6};
  do {
    int code=0;
    for (auto v:permutation) code=7*code+v;
    index[code]=moves.size();
    auto &lut=moves.emplace_back();
    std::array<uint64_t,40> bits{};
    for (int j=0; j<35; ++j) {
      auto [a,b,c]=edges[j];
      bits[position[permutation[a]][permutation[b]][permutation[c]]]=uint64_t{1}<<j;
    }
    for (int i=0; i<5; ++i)
      for (unsigned x=1; x<256; ++x)
        lut[i][x]=lut[i][x&(x-1)]|bits[8*i+std::countr_zero(x)];
  } while (std::next_permutation(permutation.begin(),permutation.end()));

  int64_t errors=0;
#pragma omp parallel for reduction(+:errors) schedule(static)
  for (int row=0; row<count; ++row) {
    const auto host=hosts[row];
    if (host>>35 || std::any_of(forbidden.begin(),forbidden.end(),
        [host](uint64_t f){ return (host&f)==f; })) { ++errors; continue; }
    int pairs[7][7]{};
    for (uint64_t mask=host; mask; mask &= mask-1) {
      auto [a,b,c]=edges[std::countr_zero(mask)];
      ++pairs[a][b]; ++pairs[b][a]; ++pairs[a][c];
      ++pairs[c][a]; ++pairs[b][c]; ++pairs[c][b];
    }
    Order signatures{};
    for (int v=0; v<7; ++v) {
      std::sort(pairs[v],pairs[v]+7);
      // One entry is the unused diagonal. The remaining sorted codegrees
      // also determine the degree, since each incident triple counts twice.
      for (int degree:pairs[v]) signatures[v]=8*signatures[v]+degree;
    }
    auto ordered=signatures;
    std::sort(ordered.begin(),ordered.end());
    uint64_t best=~uint64_t{0};
    int multiplicity=0;
    auto visit=[&](auto &&self,int depth,int used,int code)->void {
      if (depth==7) {
        const auto &lut=moves[index[code]];
        uint64_t image=0;
        for (int part=0; part<5; ++part)
          image |= lut[part][(host>>(8*part))&255];
        if (image<best) { best=image; multiplicity=1; }
        else if (image==best) ++multiplicity;
        return;
      }
      for (int v=0; v<7; ++v)
        if (!(used&(1<<v)) && signatures[v]==ordered[depth])
          self(self,depth+1,used|(1<<v),7*code+v);
    };
    visit(visit,0,0,0);
    canonical[row]=best;
    automorphisms[row]=multiplicity;
  }
  return errors;
}
