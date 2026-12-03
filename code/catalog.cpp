// Enumerate tetrahedron-free seven-vertex hosts without any input data.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <unordered_set>
#include <vector>
using Mask = uint64_t;
using Edge = std::array<int, 3>;

std::vector<Edge> triples(int n) {
  std::vector<Edge> t;
  for (int i = 0; i < n; i++)
    for (int j = i + 1; j < n; j++)
      for (int k = j + 1; k < n; k++)
        t.push_back({i, j, k});
  return t;
}
int position(const std::vector<Edge> &t, Edge e) {
  std::sort(e.begin(), e.end());
  return std::lower_bound(t.begin(), t.end(), e) - t.begin();
}
template <size_t N>
Mask relabel(Mask h, const std::array<int, N> &p, const std::vector<Edge> &t) {
  Mask out = 0;
  for (size_t j = 0; j < t.size(); ++j) {
    auto [x, y, z] = t[j];
    out |= ((h >> position(t, {p[x], p[y], p[z]})) & 1) << j;
  }
  return out;
}
std::vector<Mask> forbidden(const std::vector<Edge> &t, int n) {
  std::vector<Mask> out;
  for (int i = 0; i < n; i++)
    for (int j = i + 1; j < n; j++)
      for (int k = j + 1; k < n; k++)
        for (int l = k + 1; l < n; l++)
          out.push_back((Mask(1) << position(t, {i, j, k})) |
                        (Mask(1) << position(t, {i, j, l})) |
                        (Mask(1) << position(t, {i, k, l})) |
                        (Mask(1) << position(t, {j, k, l})));
  return out;
}
int main(int argc, char **argv) {
  if (argc != 2)
    throw std::runtime_error("Expected binary output path");
  auto t6 = triples(6), t7 = triples(7);
  std::array<int, 6> p6{0, 1, 2, 3, 4, 5};
  std::vector<std::array<int, 6>> permutations;
  do {
    permutations.push_back(p6);
  } while (std::next_permutation(p6.begin(), p6.end()));
  std::vector<int> canon(1 << 20, -1);
  std::vector<Mask> legal;
  std::vector<std::vector<std::array<int, 6>>> stabilizer;
  auto bad6 = forbidden(t6, 6);
  for (int h = 0; h < (1 << 20); h++) {
    if (canon[h] >= 0)
      continue;
    std::vector<std::array<int, 6>> aut;
    for (auto p : permutations) {
      auto v = relabel(h, p, t6);
      canon[v] = h;
      if (v == Mask(h))
        aut.push_back(p);
    }
    if (std::none_of(bad6.begin(), bad6.end(),
                     [&](Mask f) { return (h & f) == f; })) {
      legal.push_back(h);
      stabilizer.push_back(aut);
    }
  }
  if (legal.size() != 964)
    throw std::runtime_error("Six-vertex orbit count mismatch");
  std::array<Mask, 7> card{};
  for (int v = 0; v < 7; v++)
    for (size_t j = 0; j < t7.size(); j++)
      if (std::find(t7[j].begin(), t7[j].end(), v) == t7[j].end())
        card[v] |= Mask(1) << j;
  const Mask linkmask = ((Mask(1) << 35) - 1) ^ card[6];
  std::vector<Mask> triangles;
  for (auto [i, j, k] : t6)
    triangles.push_back(_pext_u64((Mask(1) << position(t7, {i, j, 6})) |
                                      (Mask(1) << position(t7, {i, k, 6})) |
                                      (Mask(1) << position(t7, {j, k, 6})),
                                  linkmask));
  // Order vertices by their deletion card. Minimize within ties.
  std::array<int, 7> p7{0, 1, 2, 3, 4, 5, 6};
  std::vector<unsigned> pid(823543);
  using Table = std::array<std::array<Mask, 128>, 5>;
  std::vector<Table> tables;
  auto perm_id = [](auto p) {
    unsigned id = 0;
    for (int x : p)
      id = 7 * id + x;
    return id;
  };
  do {
    pid[perm_id(p7)] = tables.size();
    tables.emplace_back();
    auto &lut = tables.back();
    for (size_t j = 0; j < t7.size(); j++) {
      auto [x, y, z] = t7[j];
      int q = position(t7, {p7[x], p7[y], p7[z]});
      for (int v = 0; v < 128; v++)
        if ((v >> (q % 7)) & 1)
          lut[q / 7][v] |= Mask(1) << j;
    }
  } while (std::next_permutation(p7.begin(), p7.end()));
  std::unordered_set<Mask> hosts;
  size_t extensions = 0;
  for (size_t row = 0; row < legal.size(); row++) {
    Mask h = legal[row], base = _pdep_u64(h, card[6]);
    std::vector<unsigned char> ok(1 << 15, 1);
    for (size_t j = 0; j < t6.size(); j++)
      if (h & (Mask(1) << j)) {
        int f = triangles[j], remaining = 32767 ^ f, sub = remaining;
        do {
          ok[sub | f] = 0;
          sub = (sub - 1) & remaining;
        } while (sub != remaining);
      }
    extensions += std::count(ok.begin(), ok.end(), 1);
    std::vector<std::array<int, 15>> aut;
    for (auto p : stabilizer[row]) {
      std::array<int, 15> m{};
      int q = 0;
      for (int i = 0; i < 6; i++)
        for (int j = i + 1; j < 6; j++, q++)
          m[q] = __builtin_ctzll(
              _pext_u64(Mask(1) << position(t7, {p[i], p[j], 6}), linkmask));
      aut.push_back(m);
    }
    for (int link = 0; link < 32768; link++)
      if (ok[link]) {
        for (size_t j = 1; j < aut.size(); j++) {
          int image = 0;
          for (int k = 0; k < 15; k++)
            image |= ((link >> aut[j][k]) & 1) << k;
          ok[image] = 0;
        }
        const Mask host = base | _pdep_u64(link, linkmask);
        std::array<int, 7> deck{};
        for (int v = 0; v < 7; v++)
          deck[v] = canon[_pext_u64(host, card[v])];
        if (*std::min_element(deck.begin(), deck.end()) != int(h))
          continue;
        std::array<int, 7> order{0, 1, 2, 3, 4, 5, 6};
        std::stable_sort(order.begin(), order.end(),
                         [&](int x, int y) { return deck[x] < deck[y]; });
        Mask best = ~Mask(0);
        auto visit = [&](auto &&self, int first) -> void {
          if (first == 7) {
            auto &lut = tables[pid[perm_id(order)]];
            Mask v = 0;
            for (int k = 0; k < 5; k++)
              v |= lut[k][(host >> (7 * k)) & 127];
            best = std::min(best, v);
            return;
          }
          int last = first + 1;
          while (last < 7 && deck[order[first]] == deck[order[last]])
            ++last;
          do {
            self(self, last);
          } while (std::next_permutation(order.begin() + first,
                                         order.begin() + last));
        };
        visit(visit, 0);
        hosts.insert(best);
      }
  }
  if (extensions != 13051375 || hosts.size() != 1295600)
    throw std::runtime_error("Seven-vertex count mismatch");
  std::vector<Mask> sorted(hosts.begin(), hosts.end());
  std::sort(sorted.begin(), sorted.end());
  std::ofstream out(argv[1], std::ios::binary);
  out.write(reinterpret_cast<const char *>(sorted.data()),
            sorted.size() * sizeof(Mask));
  out.close();
  if (!out)
    throw std::runtime_error("Catalog write failed");
  std::cout << "Six-vertex types " << legal.size() << ", legal extensions "
            << extensions << ", seven-vertex types " << sorted.size() << "\n";
}
