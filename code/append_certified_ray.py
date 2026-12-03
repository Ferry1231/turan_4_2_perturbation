"""Append certified flag directions to an immutable cold working model."""

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))
from check_rayleigh import check


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            result.update(data)
    return result.hexdigest()


def separated_inputs(witness, enclosure, add_root, gram_study):
    if gram_study is not None:
        from check_root_jensen_budget import attained_deficit, five_orbits
        from check_root_spectrum import moment_matrices

        if not add_root:
            raise ValueError("A four-root Gram study requires a four-root extension")
        report = json.loads((gram_study / "bracket.json").read_bytes())
        grams = gram_study / "grams.json"
        matrices, flags, divisor, law = moment_matrices(
            witness / "distribution.json", Fraction(9, 16)
        )
        if (
            law != enclosure["distribution_sha256"]
            or law != report["distribution_sha256"]
            or report["ordinary_state_sha256"] != enclosure["state_sha256"]
            or report["ordinary_certificate_sha256"] != enclosure["certificate_sha256"]
            or Fraction(enclosure["degree_moment"])
        ):
            raise ValueError(
                "The Jensen directions and the enclosed stationary law disagree"
            )
        checked = attained_deficit(
            grams,
            law,
            matrices,
            flags,
            divisor,
            *five_orbits(),
            Fraction(report["maximum_four_root_expectation_deficit"]),
        )
        if (
            checked != report["attainment"]
            or Fraction(checked["attained_deficit"]) <= 0
        ):
            raise ValueError(
                "The four-root directions fail their signed expectation check"
            )
        terms = json.loads(grams.read_bytes())["terms"]
        items = [([4, 5, root, True], vector) for root, _, vector in terms]
        return (
            items,
            [9, 16],
            {"gram_sha256": checked["gram_sha256"], "distribution_sha256": law},
        )

    ray_path = witness / "ray.json"
    audit = check(witness / "distribution.json", ray_path)
    if (
        audit != json.loads((witness / "exact-rayleigh.json").read_bytes())
        or audit["distribution_sha256"] != enclosure["distribution_sha256"]
        or Fraction(audit["rayleigh_quotient"])
        >= (0 if add_root else -Fraction(1, 10**7))
        or Fraction(audit["mass"]) != 1
        or Fraction(audit["minimum_mass"]) < 0
        or Fraction(audit["stationarity"]) != 0
    ):
        raise ValueError(
            "The source law must have an independently verified spectral violation"
        )
    ray = json.loads(ray_path.read_bytes())
    key = [ray[name] for name in ("s", "l", "root", "second")]
    return (
        [(key, ray["vector"])],
        ray["aux"],
        {
            "ray_sha256": audit["ray_sha256"],
            "distribution_sha256": audit["distribution_sha256"],
        },
    )


def prepare(
    primary,
    proof,
    witness,
    output,
    *,
    add_root=False,
    include_scores=True,
    gram_study=None,
):
    capture = json.loads((primary / "capture.json").read_bytes())
    if capture != json.loads((proof / "capture.json").read_bytes()):
        raise ValueError("The priced proof has a different working checkpoint")
    enclosure = json.loads((witness / "enclosure.json").read_bytes())
    items, auxiliary, source_hashes = separated_inputs(
        witness, enclosure, add_root, gram_study
    )
    source = primary / "state.json"
    slot = capture["slot"]
    incumbent = primary / f".incumbent-{slot}.json"
    if (
        digest(source) != capture["state_sha256"]
        or capture["state_sha256"] != enclosure["state_sha256"]
        or digest(incumbent) != capture["incumbent_sha256"]
        or digest(proof / "certificate.json") != enclosure["certificate_sha256"]
    ):
        raise ValueError("The enclosed working model does not match the stored inputs")
    state = json.loads(source.read_bytes())
    origin = json.loads((primary / "origin.json").read_bytes())
    if (
        state["origin"] != origin
        or origin["initial_host_masks"] != [0]
        or origin["initial_directions"] != 0
        or state["iteration"] != capture["round"]
        or state["incumbent_checkpoint"]["slot"] != slot
    ):
        raise ValueError("Invalid primary checkpoint")
    if auxiliary != origin["aux"]:
        raise ValueError("The new directions have a different auxiliary")
    position = len(state["directions"])
    indices = list(range(position, position + len(items)))
    extension = {}
    if add_root:
        if (
            origin["perturb"]
            or any(not key[-1] for key, _ in items)
            or not origin.get("stationarity", True)
        ):
            raise ValueError(
                "The root control adds perturbation squares to a stationary ordinary model"
            )
        if any(key[-1] for key, _ in state["directions"]):
            raise ValueError(
                "The ordinary dictionary already contains a perturbation column"
            )
        old_terms = json.loads(incumbent.read_bytes())["terms"]
        if any(key[-1] for key, _, _ in old_terms):
            raise ValueError("The original aggregate contains a perturbation square")
        del old_terms
        if gram_study is None:
            extension = {"added_perturbation_index": position}
        else:
            extension = {"added_perturbation_indices": indices}
        state.update(extension)
    for key, vector in items:
        item = [key, vector]
        if item in state["directions"] or (
            key[-1] and not (origin["perturb"] or add_root)
        ):
            raise ValueError("Square already present or not allowed in this arm")
        state["directions"].append(item)
    with TemporaryDirectory(dir=output.parent) as work:
        temp = Path(work) / "checkpoint"
        temp.mkdir()
        with (temp / "state.json").open("w") as stream:
            json.dump(state, stream, separators=(",", ":"))
        files = [primary / "origin.json", incumbent]
        if include_scores:
            files.append(primary / f".scores-{slot}.npy")
        for path in files:
            (temp / path.name).symlink_to(path.resolve(strict=True))
        updated = {
            **capture,
            "state_sha256": digest(temp / "state.json"),
            "source_state_sha256": capture["state_sha256"],
            **({"added_index": position} if gram_study is None else {}),
            **source_hashes,
            "source_certificate_sha256": enclosure["certificate_sha256"],
            **extension,
        }
        (temp / "capture.json").write_text(json.dumps(updated, indent=2) + "\n")
        temp.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("primary", "proof", "witness", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--add-root",
        action="store_true",
        help="Open just the verified four-root direction in an otherwise ordinary working model.",
    )
    parser.add_argument(
        "--gram-study",
        type=Path,
        help="Use all directions from a certified four-root Jensen calculation.",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prepare(
        args.primary,
        args.proof,
        args.witness,
        args.output,
        add_root=args.add_root,
        gram_study=args.gram_study,
    )
