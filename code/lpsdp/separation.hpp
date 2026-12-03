// Smallest eigenpairs for the SDPA reader and the native host formulation.
// LAPACK returns ascending eigenvalues and column-major eigenvectors.
#pragma once
#include <algorithm>
#include <vector>

extern "C" void dsyevr_(char *, char *, char *, int *, double *, int *,
                        double *, double *, int *, int *, double *, int *,
                        double *, double *, int *, int *, double *, int *,
                        int *, int *, int *);

inline int lowest_eigenpairs(int n, double *a, int count, double *values,
                             double *vectors) {
  char job = 'V', range = 'I', triangle = 'U';
  int first = 1, last = count, found = 0, info = 0;
  int lwork = std::max(1, 26 * n), liwork = std::max(1, 10 * n);
  double lo = 0, hi = 0, tolerance = 0;
  std::vector<int> support(2 * n), iwork(liwork);
  std::vector<double> work(lwork), eigenvalues(n);
  dsyevr_(&job, &range, &triangle, &n, a, &n, &lo, &hi, &first, &last,
          &tolerance, &found, eigenvalues.data(), vectors, &n, support.data(),
          work.data(), &lwork, iwork.data(), &liwork, &info);
  if (info || found != count)
    return info ? info : -1;
  std::copy_n(eigenvalues.begin(), count, values);
  return 0;
}
