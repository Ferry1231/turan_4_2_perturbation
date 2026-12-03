"""Price new catalogue hosts from a local minimax residual LP at a cold-run witness."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import mosek
import numpy as np

from audit_working_master import sha
from compare import read_proof
from refine_priced_witness import append_rows, eigenmodes, read_mass
from search import Directions, Incumbent, Seven, atomic, weighted_gram


def price_box(center, moments, tests, blocks):
    # Perturb probabilities inside a box, preserving total mass, degree and density.
    # The loss is the largest test expectation or the sum of absolute block means.
    radius = .25 * (1e-6 + .025 * center)
    lower = np.minimum(center, radius)
    q = max(1e-7, np.max(tests @ center), np.abs(blocks @ center).sum())
    n, count = len(center), len(blocks)
    signed = np.vstack((blocks, -blocks))
    gram = np.vstack((np.eye(count), np.eye(count)))
    with mosek.Task() as task:
        task.putintparam(mosek.iparam.num_threads, 3)
        task.putintparam(mosek.iparam.optimizer, mosek.optimizertype.intpnt)
        task.putintparam(mosek.iparam.intpnt_basis, mosek.basindtype.never)
        for par in (mosek.dparam.intpnt_tol_pfeas, mosek.dparam.intpnt_tol_dfeas, mosek.dparam.intpnt_tol_rel_gap):
            task.putdouparam(par, 1e-11)
        task.appendvars(n + 1 + count)
        task.putvarboundslice(0, n, [mosek.boundkey.ra]*n, -lower/radius, np.ones(n))
        task.putvarboundsliceconst(n, n+1+count, mosek.boundkey.lo, 0., 0.)
        task.putcj(n, 1.)
        affine = moments * radius
        eq_scale = np.max(abs(affine), axis=1)
        append_rows(task, affine/eq_scale[:, None], np.zeros(len(affine)), mosek.boundkey.fx)

        def add(rows, factors):
            rhs = -(rows @ center)
            data = np.column_stack((rows * radius, factors))
            scale = np.maximum(np.max(abs(data), axis=1), np.maximum(abs(rhs), 1e-15))
            append_rows(task, data / scale[:, None], rhs / scale, mosek.boundkey.up)
            return scale

        test_scale = add(tests, np.full((len(tests), 1), -q))
        block_scale = add(signed, np.column_stack((np.zeros(2*count), -q*gram)))
        append_rows(task, np.r_[np.zeros(n), -1., np.ones(count)][None, :], np.zeros(1), mosek.boundkey.up)
        stop = task.optimize()
        if task.getsolsta(mosek.soltype.itr) not in (mosek.solsta.optimal, mosek.solsta.unknown):
            raise ArithmeticError(f"Residual pricing LP failed: {stop}")
        x = np.array(task.getxx(mosek.soltype.itr))
        dual = -q*np.array(task.gety(mosek.soltype.itr))
    alpha = dual[:len(moments)] / eq_scale
    begin = len(moments)
    weights = dual[begin:begin+len(tests)] / test_scale
    begin += len(tests)
    pair = dual[begin:begin+2*count] / block_scale
    pair = pair[:count] - pair[count:]
    weight_error = max(0., -min(weights), weights.sum() + max(abs(pair)) - 1.)
    if weight_error > 1e-6:
        raise ArithmeticError("The minimax dual weights do not define a residual support plane")
    plane = weights @ tests + pair @ blocks
    reduced = plane + alpha @ moments
    bound = center @ plane - lower @ np.maximum(reduced, 0) + radius @ np.minimum(reduced, 0)
    trial = center + radius*x[:n]
    actual = max(0., np.max(tests @ trial), np.abs(blocks @ trial).sum())
    # These multipliers rank hosts only. Check the support plane against the
    # local LP to two parts in a thousand of its input residual scale.
    if not np.isfinite(actual + bound) or abs(actual-bound) > 2e-3*q:
        raise ArithmeticError(f"The box primal and reconstructed dual disagree: {actual}, {bound}")
    return weights, pair, alpha, reduced, dict(local_test_residual=actual, local_dual_bound=bound,
                                               local_primal_dual_discrepancy=abs(actual-bound))


def price(cache, checkpoint, proof, witness, output, budget):
    capture = json.loads((checkpoint / "capture.json").read_bytes())
    state = json.loads((checkpoint / "state.json").read_bytes())
    recipe = json.loads((proof / "recipe.json").read_bytes())
    origin = state["origin"]
    verified = read_proof(proof)
    if (sha(checkpoint / "state.json") != capture["state_sha256"]
            or json.loads((proof/"capture.json").read_bytes()) != capture
            or recipe["state_sha256"] != capture["state_sha256"]
            or sha(proof/"candidate.json") != json.loads((proof/"provenance.json").read_bytes())["source_sha256"]
            or origin["initial_host_masks"] != [0] or origin["initial_directions"] != 0
            or not origin.get("stationarity", True)):
        raise ValueError("Inconsistent pricing source")
    model = Seven(cache, origin["perturb"])
    masks = np.asarray(json.loads((proof/"declared-hosts.json").read_bytes()), dtype=np.uint64)
    ids = np.searchsorted(model.hosts, masks)
    if (max(ids) >= len(model.hosts) or not np.array_equal(masks, model.hosts[ids])
            or not np.array_equal(masks, np.unique(masks)) or not np.isin(state["ids"], ids).all()):
        raise ValueError("Invalid declared hosts")
    mass = read_mass(witness, masks)
    ops = model.operators(ids)
    dirs = Directions(model, state.pop("directions"))
    src = Incumbent(model, proof/"candidate.json")
    ref = state["incumbent_checkpoint"]
    score_path = checkpoint / f".scores-{ref['slot']}.npy"
    if sha(score_path) != capture["scores_sha256"]:
        raise ValueError("Incorrect aggregate scores")
    previous = np.load(score_path, mmap_mode="r") - model.edge
    cols = np.column_stack((dirs.columns(ops), previous[ids]))
    norms = np.maximum(abs(cols).max(axis=0), np.r_[dirs.traces, ref["trace"]] / state["trace_limit"])
    if np.any(norms <= 0):
        raise ValueError("Expected strictly positive scales for the retained directions")
    means = (mass @ cols)/norms
    chosen = np.argsort(means)[:min(100, len(means))]
    tests = list((-cols[:, chosen]/norms[chosen]).T)
    del cols
    rays = []
    for value, key, modes in eigenmodes(model, ops, mass):
        if value > -2e-8:
            continue
        b = model.blocks[key]
        for v in modes[:, :4].T:
            row = model.compress(b, np.outer(v,v))*b["norm"]
            rays.append((key,row))
            tests.append(-(ops[key] @ row))
    tests.append(src.scores.max()-src.scores[ids])
    tests = np.asarray(tests)
    groups = defaultdict(list)
    for (k,v), weight in src.terms.items():
        groups[k].append((v,weight))
    gram_coeff = {k:model.compress(model.blocks[k],weighted_gram(terms))*model.blocks[k]["norm"]
                  for k,terms in groups.items()}
    blocks = np.array([ops[k] @ coeff for k,coeff in gram_coeff.items()])
    if np.max(abs(blocks.sum(axis=0)+model.edge[ids]+src.station*model.station[ids]-src.scores[ids])) > 2e-11:
        raise ArithmeticError("The certificate blocks do not reconstruct source scores")
    density = model.edge[ids] @ mass
    moments = np.array([np.ones(len(ids)), model.station[ids], model.edge[ids]-density])
    weights, pairs, alpha, local_reduced, record = price_box(mass, moments, tests, blocks)
    cut_weights = np.zeros(len(norms))
    cut_weights[chosen] = -weights[:len(chosen)]/norms[chosen]
    tables = dirs.weighted(cut_weights[:-1])
    for (key,row), w in zip(rays, weights[len(chosen):-1], strict=True):
        model.place(tables, key, -w*row)
    for (key,row), w in zip(gram_coeff.items(), pairs, strict=True):
        model.place(tables, key, w*row)
    reduced = (model.scan(tables) + cut_weights[-1]*previous + weights[-1]*(src.scores.max()-src.scores)
               + alpha[0] + alpha[1]*model.station + alpha[2]*(model.edge-density))
    mismatch = np.max(abs(reduced[ids]-local_reduced))
    if not np.isfinite(reduced).all() or mismatch > 2e-10:
        raise ArithmeticError("Full-catalogue reduced costs disagree with the restricted LP")
    reduced[ids] = np.inf
    added = np.argsort(reduced)[:budget]
    improving = added[reduced[added] < 0]
    output.mkdir()
    atomic(output/"declared-hosts.json", np.union1d(masks,model.hosts[improving]).tolist())
    atomic(output/"pricing.json", dict(**record, source_certificate=verified["sha256"], state_sha256=capture["state_sha256"],
            declared_sha256=sha(proof/"declared-hosts.json"), witness_sha256=sha(witness), density=float(density),
            source_hosts=len(ids), catalogue_hosts=len(model.hosts), selected_cuts=len(chosen), selected_rays=len(rays),
            certificate_blocks=len(pairs), reconstruction_error=float(mismatch), added_hosts=len(improving),
            best_outside_reduced_cost=float(reduced[added[0]]),
            added=[[int(model.hosts[i]),float(reduced[i])] for i in improving]))
    print(json.dumps(record | {"added_hosts":len(improving),"best_outside_reduced_cost":float(reduced[added[0]])}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache","checkpoint","proof","witness","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--hosts",type=int,default=256)
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.hosts <= 10000:
        parser.error("Use a fresh output directory and a host budget between one and ten thousand")
    price(args.cache,args.checkpoint,args.proof,args.witness,args.output,args.hosts)
