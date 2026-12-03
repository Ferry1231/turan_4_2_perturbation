"""Compare trace-capped working optima after adjoining certified flag directions."""

import argparse
import json
import sys
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "code"))
from append_certified_ray import prepare
from check_dual_rounding import check
from check_root_jensen_budget import five_orbits
from export_working_dual import expand
from independent_verify import projection, triples


def compare(primary, original, separated, *, root_witness=None, gram_study=None):
    old_witness = original / "finite-optimum"
    witness = root_witness or old_witness
    enclosure = json.loads((old_witness / "enclosure.json").read_bytes())
    hosts = (original / "declared-hosts.json").read_bytes()
    new_hosts = (separated / "declared-hosts.json").read_bytes()
    if sha256(hosts).hexdigest() != enclosure["declared_sha256"]:
        raise ValueError("The original finite host set differs from the enclosure")
    if hosts != new_hosts and not (
        root_witness and set(json.loads(hosts)).issubset(json.loads(new_hosts))
    ):
        raise ValueError("Host pricing omitted an original constraint")
    if json.loads((witness / "enclosure.json").read_bytes()) != enclosure:
        raise ValueError("The separating witness refers to a different enclosure")
    with TemporaryDirectory() as directory:
        state = Path(directory) / "extended"
        prepare(
            primary,
            original,
            witness,
            state,
            add_root=root_witness is not None,
            include_scores=False,
            gram_study=gram_study,
        )
        capture = json.loads((state / "capture.json").read_bytes())
        if capture != json.loads((separated / "capture.json").read_bytes()):
            raise ValueError(
                "The priced checkpoint differs from the verified extension"
            )
        candidate = expand(state, separated / "recipe.json")
    digest = sha256(
        (json.dumps(candidate, separators=(",", ":")) + "\n").encode()
    ).hexdigest()
    trace_by_scale = defaultdict(Fraction)
    jensen = defaultdict(Fraction)
    if root_witness:
        classes, sizes = five_orbits()
        # Include positive unrounded terms even if their weights round to zero.
        project = projection([triples(5).index(e) for e in triples(4)])
        flags = {
            root: sorted(f for f in classes if project(f) == root)
            for root in (0, 1, 3, 7)
        }
    for key, v, w in candidate["terms"]:
        scale = max(map(abs, v)) ** 2
        trace_by_scale[scale] += Fraction(w) * sum(t * t for t in v)
        if root_witness and key[-1]:
            for f, x in zip(flags[key[2]], v, strict=True):
                t = classes[f]
                jensen[t] += Fraction(w) * x * x / (scale * sizes[t])
    trace = sum(v / k for k, v in trace_by_scale.items())
    del candidate
    rounded = check(separated, bind_distribution=False)
    if digest != rounded["candidate_sha256"]:
        raise ValueError(
            "The rounded certificate does not come from the expanded recipe"
        )
    recipe = json.loads((separated / "recipe.json").read_bytes(), parse_float=Fraction)
    indices = recipe["selected_indices"]
    weights = dict(zip(indices, map(Fraction, recipe["weights"][1:]), strict=True))
    added_indices = (
        capture["added_perturbation_indices"]
        if gram_study
        else [capture["added_index"]]
    )
    added_weights = [weights.get(i, Fraction(0)) for i in added_indices]
    cap = Fraction(enclosure["trace_cap"])
    if trace > cap or max(added_weights) <= 0:
        raise ValueError("The trace-feasible dual must use an added direction")
    if root_witness and max(jensen.values(), default=0) >= 1:
        raise ValueError("The unrounded extension fails the five-vertex Jensen bound")
    lower = Fraction(enclosure["finite_optimum_lower"])
    upper = Fraction(rounded["unrounded_maximum_upper"])
    if root_witness and upper >= Fraction(9, 16):
        raise ValueError("The unrounded host upper bound fails the auxiliary bootstrap")
    return {
        "original_state_sha256": enclosure["state_sha256"],
        "extended_state_sha256": capture["state_sha256"],
        "declared_sha256": enclosure["declared_sha256"],
        **(
            {"gram_sha256": capture["gram_sha256"]}
            if gram_study
            else {"ray_sha256": capture["ray_sha256"]}
        ),
        "original_certificate_sha256": enclosure["certificate_sha256"],
        "new_certificate_sha256": rounded["certificate_sha256"],
        "new_candidate_sha256": digest,
        **(
            {
                "added_column_indices": added_indices,
                "added_column_weights": list(map(str, added_weights)),
            }
            if gram_study
            else {
                "added_column_index": added_indices[0],
                "added_column_weight": str(added_weights[0]),
            }
        ),
        "trace_cap": str(cap),
        "unrounded_trace": str(trace),
        "old_optimum_lower": str(lower),
        "new_optimum_upper": str(upper),
        "uniform_rounding_error": rounded["uniform_score_change_bound"],
        "optimum_reduction_lower": str(lower - upper),
        "strictly_improves_finite_optimum": upper < lower,
        **(
            {
                "unrounded_maximum_jensen": str(max(jensen.values())),
                "added_four_root_squares": len(added_indices),
                "priced_host_sha256": sha256(new_hosts).hexdigest(),
                "original_hosts": len(json.loads(hosts)),
                "priced_hosts": len(json.loads(new_hosts)),
            }
            if root_witness
            else {}
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("primary", "original", "separated"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--root-witness",
        type=Path,
        help="Verified four-root direction separated from the ordinary source law.",
    )
    parser.add_argument(
        "--exchange",
        type=Path,
        help="Restore the original working checkpoint from its primary state and its own exchange.",
    )
    parser.add_argument(
        "--gram-study",
        type=Path,
        help="Rebuild the entire set of Jensen directions on the supplied root witness.",
    )
    a = parser.parse_args()
    if a.gram_study and not a.root_witness:
        parser.error("--gram-study also requires --root-witness")
    with TemporaryDirectory() as directory:
        primary = a.primary
        if a.exchange:
            from check_working_optimum import restore_exchange

            primary = Path(directory)
            restore_exchange(a.primary, a.original, a.exchange, primary)
        result = compare(
            primary,
            a.original,
            a.separated,
            root_witness=a.root_witness,
            gram_study=a.gram_study,
        )
    print(json.dumps(result, indent=2))
