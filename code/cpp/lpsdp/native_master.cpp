// C interface for the restricted host master and the shared lpsdp separator.
// A distribution over active hosts has unit mass, zero stationarity moment,
// and a nonnegative moment for each square cut.
#include "mosek.h"
#include "separation.hpp"
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>

namespace {
struct Task {
  MSKenv_t env = nullptr;
  MSKtask_t task = nullptr;
  ~Task() {
    if (task)
      MSK_deletetask(&task);
    if (env)
      MSK_deleteenv(&env);
  }
};
void check(MSKrescodee code) {
  if (code == MSK_RES_OK)
    return;
  char name[MSK_MAX_STR_LEN], description[MSK_MAX_STR_LEN];
  MSK_getcodedesc(code, name, description);
  throw std::runtime_error(std::string(name) + " " + description);
}
thread_local std::string error;
} // namespace

extern "C" int separate_native(int n, double *a, int count, double *v,
                               double *directions) {
  return lowest_eigenpairs(n, a, count, v, directions);
}

extern "C" const char *master_native(int n, int m, const MSKint64t *ptr,
                                     const int *index, const double *value,
                                     const double *objective, double *mass,
                                     double *dual, int strategy,
                                     MSKstakeye *host_status,
                                     MSKstakeye *cut_status) {
  try {
    Task holder;
    check(MSK_makeenv(&holder.env, nullptr));
    check(MSK_maketask(holder.env, m, n, &holder.task));
    auto t = holder.task;
    bool interior = strategy >= 2;
    auto sol = interior ? MSK_SOL_ITR : MSK_SOL_BAS;
    check(MSK_putintparam(t, MSK_IPAR_NUM_THREADS, interior ? 12 : 32));
    check(MSK_putintparam(t, MSK_IPAR_OPTIMIZER,
                          interior ? MSK_OPTIMIZER_INTPNT
                                   : MSK_OPTIMIZER_DUAL_SIMPLEX));
    if (interior) {
      if (strategy == 3 || strategy == 4)
        check(MSK_putintparam(t, MSK_IPAR_INTPNT_SOLVE_FORM,
                              strategy == 3 ? MSK_SOLVE_PRIMAL : MSK_SOLVE_DUAL));
      check(MSK_putintparam(t, MSK_IPAR_INTPNT_BASIS, MSK_BI_NEVER));
      check(MSK_putdouparam(t, MSK_DPAR_INTPNT_TOL_REL_GAP, 1e-8));
      check(MSK_putdouparam(t, MSK_DPAR_INTPNT_TOL_PFEAS, 1e-8));
      check(MSK_putdouparam(t, MSK_DPAR_INTPNT_TOL_DFEAS, 1e-8));
    }
    check(MSK_putdouparam(t, MSK_DPAR_BASIS_TOL_X, 1e-9));
    check(MSK_putdouparam(t, MSK_DPAR_BASIS_TOL_S, 1e-9));
    check(MSK_appendvars(t, n));
    check(MSK_appendcons(t, m));
    check(MSK_putvarboundsliceconst(t, 0, n, MSK_BK_LO, 0., 0.));
    check(MSK_putcslice(t, 0, n, objective));
    check(MSK_putconbound(t, 0, MSK_BK_FX, 1., 1.));
    check(MSK_putconbound(t, 1, MSK_BK_FX, 0., 0.));
    check(MSK_putconboundsliceconst(t, 2, m, MSK_BK_LO, 0., 0.));
    check(MSK_putacolslice64(t, 0, n, ptr, ptr + 1, index, value));
    if (strategy == 1) {
      check(MSK_putskx(t, MSK_SOL_BAS, host_status));
      check(MSK_putskc(t, MSK_SOL_BAS, cut_status));
    }
    check(MSK_optimizetrm(t, nullptr));
    MSKsolstae status;
    check(MSK_getsolsta(t, sol, &status));
    bool intermediate = interior && status == MSK_SOL_STA_UNKNOWN;
    if (status != MSK_SOL_STA_OPTIMAL && !intermediate)
      throw std::runtime_error("LP status " + std::to_string(status));
    check(MSK_getxx(t, sol, mass));
    check(MSK_gety(t, sol, dual));
    if (!interior) {
      check(MSK_getskx(t, sol, host_status));
      check(MSK_getskc(t, sol, cut_status));
    }
    return intermediate ? "check intermediate LP residuals" : nullptr;
  } catch (const std::exception &e) {
    error = e.what();
    return error.c_str();
  }
}
