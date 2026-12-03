"""Recover a physical primal law for a verified projected SDP from its own cold trajectory."""

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from audit_working_master import sha
from compare import read_proof
from mix_priced_witnesses import certificate_pairings
from primal_atom_solver import feasible_weights, grouped_laws, search_atoms
from refine_priced_witness import read_mass
from search import Seven, atomic

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))
from check_projected_exchange import compare


def source_laws(run, exchange, projected, donor):
    checked = compare(run, exchange, projected, "psd")
    if checked != json.loads((projected / "comparison.json").read_bytes()):
        raise ValueError("The projected proof differs from its recorded comparison")
    report = json.loads((donor / "residuals.json").read_bytes())
    capture = json.loads((donor.parent / "capture.json").read_bytes())
    source = donor / "distribution.json"
    donor_proof = read_proof(donor.parent)
    config = json.loads((projected / "inputs.json").read_bytes())
    if (
        sha(source) != report["distribution_sha256"]
        or donor_proof["sha256"] != report["certificate_sha256"]
        or bool(donor_proof["perturbation_squares"]) != config["perturbation"]
        or capture["exchange_lineage"]["origin_sha256"] != sha(run / "origin.json")
    ):
        raise ValueError(
            "The donor law and the projected proof must share a cold origin"
        )
    rounds = config["primary_round"]
    paths = [
        source,
        projected / "distribution.json",
        exchange / "witness/distribution.json",
    ]
    paths.extend(
        run / "witnesses" / f"round-{n}.json"
        for n in range(max(50, rounds - 250), rounds + 1, 50)
    )
    return checked, paths


def recover(
    cache,
    run,
    exchange,
    projected,
    donor,
    out,
    rounds,
    rank,
    partitions,
    price_atoms=False,
    restart=None,
):
    proof, paths = source_laws(run, exchange, projected, donor)
    data = json.loads((projected / "certificate.json").read_bytes())
    model = Seven(cache, bool(proof["perturbation_squares"]))
    masks = np.array(
        sorted({h for p in paths for h, _ in json.loads(p.read_bytes())}),
        dtype=np.uint64,
    )
    ids = np.searchsorted(model.hosts, masks)
    if np.any(ids >= len(model.hosts)) or not np.array_equal(model.hosts[ids], masks):
        raise ValueError("The source laws contain an unknown host")
    operators = model.operators(ids)
    pair = certificate_pairings(model, operators, data)
    degree, edge = model.station[ids], model.edge[ids]
    target, maximum = (float(Fraction(proof[k])) for k in ("target", "exact_maximum"))
    slack = (
        target - edge - (data["stationarity"] / data["den"]) * degree - pair.sum(axis=0)
    )
    if slack.min() < -1e-11:
        raise ArithmeticError("Host pairing contradicts the verified maximum")
    del data
    laws = grouped_laws(paths, masks, partitions)
    previous = {}
    initial = 0
    if restart is not None:
        binding = json.loads((restart / "inputs.json").read_bytes())
        expected = [{"name": str(p), "sha256": sha(p)} for p in paths]
        if (
            binding["certificate_sha256"] != proof["certificate_sha256"]
            or binding["sources"] != expected
            or binding["origin_sha256"] != sha(run / "origin.json")
        ):
            raise ValueError(
                "The restart law has a different certificate or cold trajectory"
            )
        resumed = feasible_weights(
            read_mass(restart / "distribution.json", masks), degree
        )
        initial = laws.shape[1]
        laws = np.column_stack((laws, resumed))
        previous = {
            "restart_inputs_sha256": sha(restart / "inputs.json"),
            "restart_law_sha256": sha(restart / "distribution.json"),
        }
    out.mkdir(parents=True)
    atomic(
        out / "inputs.json",
        {
            "certificate_sha256": proof["certificate_sha256"],
            "origin_sha256": sha(run / "origin.json"),
            "sources": [{"name": str(p), "sha256": sha(p)} for p in paths],
            "hosts": len(ids),
            "atoms": laws.shape[1],
            "rank": rank,
            "partitions": partitions,
            "price_atoms": price_atoms,
            **previous,
        },
    )
    values = np.vstack((edge - target, edge - maximum))
    search_atoms(
        model,
        ids,
        operators,
        laws,
        initial,
        degree,
        pair,
        values,
        slack,
        np.empty((0, len(ids))),
        out,
        rounds,
        rank,
        price_atoms,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "run", "exchange", "projected", "donor", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--partitions", type=int, default=4)
    parser.add_argument(
        "--restart",
        type=Path,
        help="Use the saved law of a previous search on these same inputs as an additional atom.",
    )
    parser.add_argument(
        "--price-atoms",
        action="store_true",
        help="Split the current law along its density, pairing and most violated spectral directions.",
    )
    a = parser.parse_args()
    if a.output.exists() or min(a.rounds, a.partitions) < 1 or not 2 <= a.rank <= 10:
        parser.error(
            "Use a fresh output directory, positive budgets and rank 2 through 10"
        )
    recover(
        a.model,
        a.run,
        a.exchange,
        a.projected,
        a.donor,
        a.output,
        a.rounds,
        a.rank,
        a.partitions,
        a.price_atoms,
        a.restart,
    )
