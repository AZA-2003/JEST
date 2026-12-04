"""Fréchet-based preprocessing for indexed consensus, plus Fréchet post-filtering.

Scores are mean branch-length distances, never MSE disguised as uncertainty.
A null query has random_placements equally weighted attachments sampled
uniformly along total reference branch length. Null percentiles measure position
in that reference distribution; they are not upper-tail significance p-values.
"""
from bisect import bisect_left
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

from .tree_consensus import (_prepare_consensus_input, _solve_prepared_consensus,
                             _resolve_query_groups, _finite_number, _validate_method,
                             _validate_filtering_method)

SCORE_FIELDS = ["query", "group", "mean_distance", "null_percentile", "alpha", "filtered",
                "reference_edge_num", "reference_distal_length"]


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _cutoff(value, name):
    value = _finite_number(value, name)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return value


def _buffers(distributions):
    edges, distal, weights, offsets = [], [], [], [0]
    for distribution in distributions:
        for edge, distance, weight, _ in distribution:
            edges.append(edge)
            distal.append(distance)
            weights.append(weight)
        offsets.append(len(edges))
    return edges, distal, weights, offsets


def _select_records(records, retained):
    selected = []
    for record in records:
        key = "n" if "n" in record else "nm"
        names = [item for item in record[key] if (item if key == "n" else item[0]) in retained]
        if names:
            copy = deepcopy(record)
            copy[key] = names
            selected.append(copy)
    return selected


def _score(name, group, raw, null, alpha, reference):
    # Strict lower-tail rank makes ties conservative, including an all-zero tree.
    percentile = bisect_left(null, raw) / len(null)
    return {"query": name, "group": group, "mean_distance": raw,
            "null_percentile": percentile, "alpha": alpha, "filtered": percentile > alpha,
            "reference_edge_num": reference["edge_num"],
            "reference_distal_length": reference["distal_length"]}


def _pre_null_metadata(document, trials, random_placements, random_seed):
    # Exact serialization is deliberately conservative: equivalent rewritten
    # trees must regenerate, rather than risk accepting different geometry.
    return {"format": "jest_preconsensus_null", "version": 1,
            "tree_sha256": hashlib.sha256(document["tree"].encode("utf-8")).hexdigest(),
            "statistic": "mean_distance_to_own_frechet_center",
            "sampling": "uniform_branch_length_equal_weights_including_root_stem",
            "trials": trials, "random_placements": random_placements,
            "random_seed": random_seed}


def _load_pre_null(path, expected):
    try:
        with open(path) as stream:
            cached = json.load(stream)
    except (OSError, ValueError) as exc:
        raise ValueError("Cannot load pre-filter null JSON; legacy scores are not calibrated for this filtering") from exc
    if not isinstance(cached, dict):
        raise ValueError("Legacy scores are not calibrated for this filtering; expected a pre-filter null JSON object")
    for key, value in expected.items():
        if type(cached.get(key)) is not type(value) or cached[key] != value:
            raise ValueError(f"Pre-filter null cache mismatch: {key}; regenerate with matching tree and sampling settings")
    scores = cached.get("scores")
    if not isinstance(scores, list) or len(scores) != expected["trials"]:
        raise ValueError("Pre-filter null cache must contain one score per trial")
    scores = [_finite_number(score, "Pre-filter null score") for score in scores]
    if any(score < 0 for score in scores):
        raise ValueError("Pre-filter null scores must be nonnegative")
    return sorted(scores)


def _validate_sampling(trials, random_placements, random_seed, pre_filter):
    _positive_integer(trials, "trials")
    _positive_integer(random_placements, "random_placements")
    if pre_filter and random_placements < 2:
        raise ValueError("Pre-consensus filtering requires at least two random_placements")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int) or not 0 <= random_seed < 2**64:
        raise ValueError("random_seed must be an unsigned 64-bit integer")


def _random_buffers(index, trials, random_placements, random_seed):
    samples = index.random_points(trials * random_placements, random_seed)
    null_edges = [p.edge_num for p in samples]
    null_distal = [p.distal_length for p in samples]
    null_weights = [1 / random_placements] * len(null_edges)
    null_offsets = list(range(0, len(null_edges) + 1, random_placements))
    return (null_edges, null_distal, null_weights, null_offsets)


def _query_uncertainty(prepared, mapping, alpha, null, null_buffers, trials, num_threads):
    index, distributions, names_by_record = prepared
    centers = index.solve_batch(*_buffers(distributions), [1] * len(distributions), num_threads)
    if null is None:
        random_centers = index.solve_batch(*null_buffers, [1] * trials, num_threads)
        null = sorted(center.mean_distance for center in random_centers)
    scores = []
    for center, names in zip(centers, names_by_record):
        reference = {"edge_num": center.edge_num, "distal_length": center.distal_length}
        for name in names:
            scores.append(_score(name, mapping.get(name), center.mean_distance, null, alpha, reference))
    return scores, null


def standalone_uncertainty(document, alpha, trials, random_placements, seed, num_threads, cache):
    _validate_sampling(trials, random_placements, seed, True)
    alpha = _cutoff(alpha, "alpha")
    prepared = _prepare_consensus_input(document, num_threads)
    metadata = _pre_null_metadata(document, trials, random_placements, seed)
    null = _load_pre_null(cache, metadata) if cache else None
    buffers = None if cache else _random_buffers(prepared[0], trials, random_placements, seed)
    return _query_uncertainty(prepared, {}, alpha, null, buffers, trials, num_threads)


def filtered_consensus(document, *, genome_map, num_threads, pre_filter, post_filter,
                       pre_alpha, post_alpha, trials, random_placements, random_seed,
                       random_dist_path="", method="frechet", kernel_alpha=None):
    kernel_alpha = _validate_method(method, kernel_alpha)
    _validate_filtering_method(method, post_filter, post_alpha if post_filter else None, random_dist_path)
    if random_dist_path and not pre_filter:
        raise ValueError("random_dist_path requires pre_filter=True; post-filter nulls are generated separately")
    _validate_sampling(trials, random_placements, random_seed, pre_filter)
    if pre_filter:
        pre_alpha = _cutoff(pre_alpha, "pre_alpha")
    if post_filter:
        post_alpha = _cutoff(post_alpha, "post_alpha")
    prepared = _prepare_consensus_input(document, num_threads)
    index, distributions, names_by_record = prepared
    names = [name for row in names_by_record for name in row]
    mapping = _resolve_query_groups(names, genome_map)
    original_groups = list(dict.fromkeys(mapping[name] for name in names))
    pre_null_metadata = _pre_null_metadata(document, trials, random_placements, random_seed) if pre_filter else None
    pre_null = _load_pre_null(random_dist_path, pre_null_metadata) if random_dist_path else None
    # Reuse cached pre scores without sampling or fitting random centers.
    # Post-filtering still needs fresh point sets for its group-specific nulls.
    if post_filter or (pre_filter and pre_null is None):
        null_buffers = _random_buffers(index, trials, random_placements, random_seed)
    pre_scores, post_scores = [], []
    retained = set(names)
    if pre_filter:
        pre_scores, pre_null = _query_uncertainty(prepared, mapping, pre_alpha, pre_null, null_buffers if pre_null is None else None, trials, num_threads)
        retained.difference_update(row["query"] for row in pre_scores if row["filtered"])
    before_consensus = _select_records(document["placements"], retained)
    groups = {}
    for i, row in enumerate(names_by_record):
        for name in row:
            if name in retained:
                groups.setdefault(mapping[name], []).append(i)
    result, diagnostics = _solve_prepared_consensus(document, prepared, grouped=True,
                                              num_threads=num_threads, groups=groups,
                                              method=method, kernel_alpha=kernel_alpha)
    if post_filter and groups:
        references = {d["group"]: d for d in diagnostics}
        entries = [(name, i) for i, row in enumerate(names_by_record) for name in row if name in retained]
        buffers = _buffers(distributions[i] for _, i in entries)
        ref_edges = [references[mapping[name]]["edge_num"] for name, _ in entries]
        ref_distal = [references[mapping[name]]["distal_length"] for name, _ in entries]
        raw_scores = index.mean_distance_batch(*buffers, ref_edges, ref_distal, num_threads)
        # Only one null score array is resident per group, not groups * trials.
        by_group = {}
        for (name, _), raw in zip(entries, raw_scores):
            by_group.setdefault(mapping[name], []).append((name, raw))
        scores_by_name = {}
        for group, entries_in_group in by_group.items():
            reference = references[group]
            null = sorted(index.mean_distance_batch(
                *null_buffers, [reference["edge_num"]] * trials,
                [reference["distal_length"]] * trials, num_threads))
            for name, raw in entries_in_group:
                score = _score(name, group, raw, null, post_alpha, reference)
                scores_by_name[name] = score
                if score["filtered"]:
                    retained.remove(name)
        post_scores = [scores_by_name[name] for name, _ in entries]
    remaining = _select_records(document["placements"], retained)
    filtering = {
        "pre_filter": pre_filter, "post_filter": post_filter,
        "consensus_method": method,
        "pre_filter_method": "frechet" if pre_filter else None,
        "pre_alpha": pre_alpha if pre_filter else None,
        "post_alpha": post_alpha if post_filter else None,
        "statistic": "normalized placement-weighted mean branch-length distance",
        "pre_reference": "each query's own Frechet consensus",
        "post_reference": "group Frechet consensus after pre-filtering; not refitted after post-filtering" if post_filter else None,
        "null_sampling": "independent uniform branch-length attachments with equal weights; includes positive root stem",
        "percentile": "fraction of null scores strictly less than observed; filter when percentile > alpha",
        "random_seed": random_seed, "trials": trials, "random_placements": random_placements,
        "pre_scores": pre_scores, "post_scores": post_scores,
        "pre_filtered_queries": [s["query"] for s in pre_scores if s["filtered"]],
        "post_filtered_queries": [s["query"] for s in post_scores if s["filtered"]],
        "omitted_groups": [g for g in original_groups if g not in groups],
    }
    if pre_filter:
        filtering["pre_null_distribution"] = {**pre_null_metadata, "scores": pre_null}
    result["metadata"][method]["filtering"] = filtering
    return result, diagnostics, remaining, before_consensus, filtering


def write_filter_outputs(document, filtering, before_consensus, remaining, *,
                         dest_path, prefix, write_file, get_error):
    if not (write_file or get_error):
        return
    if filtering["pre_filter"]:
        with open(Path(dest_path) / f"{prefix}_preconsensus_null.json", "w") as stream:
            json.dump(filtering["pre_null_distribution"], stream, indent=2, allow_nan=False)
    for stage, records in [("pre", before_consensus), ("post", remaining)]:
        if not filtering[f"{stage}_filter"]:
            continue
        with open(Path(dest_path) / f"{prefix}_{stage}consensus_filter.tsv", "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=SCORE_FIELDS, delimiter="\t")
            writer.writeheader()
            writer.writerows(filtering[f"{stage}_scores"])
        if write_file:
            filtered = deepcopy(document)
            filtered["placements"] = records
            filtered.setdefault("metadata", {})["frechet_filtering"] = filtering
            with open(Path(dest_path) / f"{prefix}_{stage}consensus_filtered.jplace", "w") as stream:
                json.dump(filtered, stream, indent=2, allow_nan=False)
