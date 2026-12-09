"""Fréchet-based preprocessing for indexed consensus, plus Fréchet post-filtering.

Scores are mean branch-length distances, never MSE disguised as uncertainty.
A null query has random_placements equally weighted attachments sampled
uniformly along total reference branch length. Null percentiles measure position
in that reference distribution; they are not upper-tail significance p-values.
"""
from .CTree import TreeConsensusIndex
from bisect import bisect_left
from copy import deepcopy
import math
import warnings
import csv
import hashlib
import json
from pathlib import Path

from .tree_consensus import (_prepare_consensus_input, _solve_prepared_consensus,
                             _group_members, _resolve_query_groups, _finite_number, _validate_method)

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


def _score(name, group, raw, null, alpha, reference, correction=0):
    # Strict lower-tail rank makes ties conservative, including an all-zero tree.
    percentile = bisect_left(null, raw - correction) / len(null)
    return {"query": name, "group": group, "mean_distance": raw,
            "null_percentile": percentile, "alpha": alpha, "filtered": percentile > alpha,
            "reference_edge_num": reference["edge_num"],
            "reference_distal_length": reference["distal_length"]}


def _pre_null_metadata(document, trials, random_placements, random_seed):
    normalized = TreeConsensusIndex.normalized_tree(document["tree"], False)
    return {"format": "jest_preconsensus_null", "version": 1,
            "geometry_sha256": hashlib.sha256(normalized.encode()).hexdigest(),
            "tree_sha256": hashlib.sha256(document["tree"].encode("utf-8")).hexdigest(),
            "statistic": "mean_distance_to_own_frechet_center",
            "sampling": "uniform_branch_length_equal_weights_including_root_stem",
            "trials": trials, "random_placements": random_placements,
            "random_seed": random_seed}


def _load_null(path, expected):
    try:
        with open(path) as stream:
            cached = json.load(stream)
    except (OSError, ValueError) as exc:
        raise ValueError("Cannot load filter null JSON; legacy scores are not calibrated for this filtering") from exc
    if not isinstance(cached, dict):
        raise ValueError("Legacy scores are not calibrated for this filtering; expected a filter null JSON object")
    for key, value in expected.items():
        if key == "geometry_sha256" and key not in cached:
            continue  # Older caches require the original exact tree hash.
        if key == "tree_sha256" and "geometry_sha256" in cached:
            continue
        if type(cached.get(key)) is not type(value) or cached[key] != value:
            raise ValueError(f"Filter null cache mismatch: {key}; regenerate with matching tree and sampling settings")
    scores = cached.get("scores")
    if not isinstance(scores, list) or len(scores) != expected["trials"]:
        raise ValueError("Filter null cache must contain one score per trial")
    scores = [_finite_number(score, "Filter null score") for score in scores]
    if expected["format"] == "jest_preconsensus_null" and any(score < 0 for score in scores):
        raise ValueError("Filter null scores must be nonnegative")
    return sorted(scores)


def _trial_count(trials, alpha):
    if trials is not None:
        _positive_integer(trials, "trials")
        return trials
    alpha = _cutoff(alpha, "alpha")
    if alpha == 0 or not math.isfinite(10 / alpha):
        raise ValueError("Specify --trials for a zero or unrepresentably small alpha")
    return math.ceil(10 / alpha)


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


def _post_calibration(document, index, null_buffers, trials, random_placements, random_seed, num_threads, post_null_path):
    # Separate deterministic streams for pilot points, references, and trials.
    pilot = _random_buffers(index, 1, 128, random_seed ^ 1)
    def correction(edge, distal):
        return index.mean_distance_batch(*pilot, [edge], [distal], 1)[0]

    post_metadata = _pre_null_metadata(document, trials, random_placements, random_seed)
    post_metadata.update(format="jest_postconsensus_null", statistic="mean_distance_minus_pilot_mean",
                         pilot_points=128, trials_per_reference=100)
    if post_null_path:
        post_null = _load_null(post_null_path, post_metadata)
    else:
        refs = index.random_points((trials + 99) // 100, random_seed ^ 2)
        edges, distals, corrections = [], [], []
        for j, ref in enumerate(refs):
            count = min(100, trials - 100*j)
            edges.extend([ref.edge_num] * count)
            distals.extend([ref.distal_length] * count)
            corrections.extend([correction(ref.edge_num, ref.distal_length)] * count)
        distances = index.mean_distance_batch(*null_buffers, edges, distals, num_threads)
        post_null = sorted(d - m for d, m in zip(distances, corrections))
    return post_metadata, post_null, correction


def _pre_null_scores(index, buffers, trials, num_threads):
    random_centers = index.solve_batch(*buffers, [1] * trials, num_threads)
    return sorted(center.mean_distance for center in random_centers)


def write_random_null(tree_path, dest_file, stage, trials, random_placements, random_seed, num_threads):
    from .CTree import TreeConsensusIndex
    from .utils import read_jplace

    source = str(tree_path)
    if source.lstrip().startswith("("):
        tree = source.strip()
    elif source.endswith((".jplace", ".jplace.gz", ".json", ".json.gz")):
        tree = read_jplace(source)["tree"]
    else:
        tree = Path(source).read_text().strip()
    document = {"tree": tree}
    _validate_sampling(trials, random_placements, random_seed, stage == "pre")
    _positive_integer(num_threads, "num_threads")
    index = TreeConsensusIndex(TreeConsensusIndex.normalized_tree(tree, False))
    buffers = _random_buffers(index, trials, random_placements, random_seed)
    if stage == "pre":
        metadata = _pre_null_metadata(document, trials, random_placements, random_seed)
        scores = _pre_null_scores(index, buffers, trials, num_threads)
    else:
        metadata, scores, _ = _post_calibration(document, index, buffers, trials, random_placements, random_seed, num_threads, "")
    with open(dest_file, "w") as stream:
        json.dump({**metadata, "scores": scores}, stream, indent=2, allow_nan=False)
    return scores


def _query_uncertainty(prepared, mapping, alpha, null, null_buffers, trials, num_threads):
    index, distributions, names_by_record = prepared
    centers = index.solve_batch(*_buffers(distributions), [1] * len(distributions), num_threads)
    if null is None:
        null = _pre_null_scores(index, null_buffers, trials, num_threads)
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
    null = _load_null(cache, metadata) if cache else None
    buffers = None if cache else _random_buffers(prepared[0], trials, random_placements, seed)
    return _query_uncertainty(prepared, {}, alpha, null, buffers, trials, num_threads)


def _handle_empty_groups(mapping, retained, keep_all):
    """Apply the fallback per genome, after scoring every input query."""
    represented = {mapping[name] for name in retained}
    empty = dict.fromkeys(group for group in mapping.values() if group not in represented)
    for group in empty:
        action = "using all its subgenomes for consensus" if keep_all else "omitting this genome"
        warnings.warn(f"All subgenomes failed the pre-filter for {group!r}; {action}.", stacklevel=2)
    if keep_all:
        retained.update(name for name, group in mapping.items() if group in empty)
    return list(empty) if keep_all else []


def filtered_consensus(document, *, genome_map, num_threads, pre_filter, post_filter,
                       pre_alpha, post_alpha, trials, random_placements, random_seed,
                       random_dist_path="", method="exponential_mode", kernel_alpha=None, post_null_path="", multi_copy=False, keep_all_if_empty=True):
    kernel_alpha = _validate_method(method, kernel_alpha)
    if post_null_path and not post_filter:
        raise ValueError("post_null_path requires post_filter=True")
    if random_dist_path and not pre_filter:
        raise ValueError("random_dist_path requires pre_filter=True; post-filter nulls are generated separately")
    if pre_filter:
        pre_alpha = _cutoff(pre_alpha, "pre_alpha")
    if post_filter:
        post_alpha = _cutoff(post_alpha, "post_alpha")
    pre_trials = _trial_count(trials, pre_alpha) if pre_filter else None
    post_trials = _trial_count(trials, post_alpha) if post_filter else None
    _validate_sampling(pre_trials or post_trials or 1, random_placements, random_seed, pre_filter)
    prepared = _prepare_consensus_input(document, num_threads)
    index, distributions, names_by_record = prepared
    names = [name for row in names_by_record for name in row]
    markers, query_weights = {}, {}
    mapping = _resolve_query_groups(names, genome_map, markers if multi_copy else None, query_weights)
    original_groups = list(dict.fromkeys(mapping[name] for name in names))
    pre_null_metadata = _pre_null_metadata(document, pre_trials, random_placements, random_seed) if pre_filter else None
    pre_null = _load_null(random_dist_path, pre_null_metadata) if random_dist_path else None
    pre_buffers = None
    if pre_filter and pre_null is None:
        pre_buffers = _random_buffers(index, pre_trials, random_placements, random_seed)
    if post_filter:
        post_buffers = pre_buffers if post_trials == pre_trials else None
        if post_buffers is None and not post_null_path:
            post_buffers = _random_buffers(index, post_trials, random_placements, random_seed)
        post_metadata, post_null, correction = _post_calibration(
            document, index, post_buffers, post_trials, random_placements, random_seed, num_threads, post_null_path)
    pre_scores, post_scores = [], []
    retained = set(names)
    restored_groups = []
    if pre_filter:
        pre_scores, pre_null = _query_uncertainty(prepared, mapping, pre_alpha, pre_null, pre_buffers, pre_trials, num_threads)
        retained.difference_update(row["query"] for row in pre_scores if row["filtered"])
        restored_groups = _handle_empty_groups({name: mapping[name] for name in names}, retained, keep_all_if_empty)
        for row in pre_scores:
            row["failed_cutoff"] = row["filtered"]
            row["filtered"] = row["query"] not in retained
    before_consensus = _select_records(document["placements"], retained)
    groups = _group_members(names_by_record, mapping, markers, query_weights, retained)
    result, diagnostics = _solve_prepared_consensus(document, prepared, grouped=True,
                                              num_threads=num_threads, groups=groups, multi_copy=multi_copy,
                                              method=method, kernel_alpha=kernel_alpha)
    distances = dict.fromkeys(names)  # None when the entire genome was omitted.
    if groups:
        references = {d["group"]: d for d in diagnostics}
        entries = [(name, i) for i, row in enumerate(names_by_record) for name in row if mapping[name] in groups]
        buffers = _buffers(distributions[i] for _, i in entries)
        ref_edges = [references[mapping[name]]["edge_num"] for name, _ in entries]
        ref_distal = [references[mapping[name]]["distal_length"] for name, _ in entries]
        raw_scores = index.mean_distance_batch(*buffers, ref_edges, ref_distal, num_threads)
        distances.update((name, raw) for (name, _), raw in zip(entries, raw_scores))
    if post_filter and groups:
        group_corrections = {group: correction(ref["edge_num"], ref["distal_length"])
                             for group, ref in references.items()}
        for name, raw in distances.items():
            if name not in retained:
                continue
            group = mapping[name]
            score = _score(name, group, raw, post_null, post_alpha, references[group], group_corrections[group])
            post_scores.append(score)
            if score["filtered"]:
                retained.remove(name)
    remaining = _select_records(document["placements"], retained)
    filtering = {
        "pre_filter": pre_filter, "post_filter": post_filter,
        "consensus_method": method,
        "pre_filter_method": "frechet" if pre_filter else None,
        "pre_alpha": pre_alpha if pre_filter else None,
        "post_alpha": post_alpha if post_filter else None,
        "statistic": "normalized placement-weighted mean branch-length distance",
        "pre_reference": "each query's own Frechet consensus",
        "post_reference": f"group {method} consensus after pre-filtering; not refitted after post-filtering" if post_filter else None,
        "null_sampling": "independent uniform branch-length attachments with equal weights; includes positive root stem",
        "percentile": "fraction of null scores strictly less than observed; filter when percentile > alpha",
        "random_seed": random_seed, "trials": (pre_trials or post_trials) if not (pre_trials and post_trials and pre_trials != post_trials) else None,
        "pre_trials": pre_trials, "post_trials": post_trials, "random_placements": random_placements,
        "mean_distance_to_genome_consensus": distances,
        "pre_scores": pre_scores, "post_scores": post_scores,
        "pre_filtered_queries": [s["query"] for s in pre_scores if s["filtered"]],
        "post_filtered_queries": [s["query"] for s in post_scores if s["filtered"]],
        "restored_groups": restored_groups,
        "omitted_groups": [g for g in original_groups if g not in groups],
    }
    if pre_filter:
        filtering["pre_null_distribution"] = {**pre_null_metadata, "scores": pre_null}
    if post_filter:
        filtering["post_null_distribution"] = {**post_metadata, "scores": post_null}
    result["metadata"][method]["filtering"] = filtering
    return result, diagnostics, remaining, before_consensus, filtering


def write_filter_outputs(document, filtering, before_consensus, remaining, *,
                         dest_path, prefix, write_file, get_error):
    if not (write_file or get_error):
        return
    for stage, records in [("pre", before_consensus), ("post", remaining)]:
        if not filtering[f"{stage}_filter"]:
            continue
        with open(Path(dest_path) / f"{prefix}_{stage}consensus_null.json", "w") as stream:
            json.dump(filtering[f"{stage}_null_distribution"], stream, indent=2, allow_nan=False)
        with open(Path(dest_path) / f"{prefix}_{stage}consensus_filter.tsv", "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=SCORE_FIELDS + (["failed_cutoff", "mean_distance_to_genome_consensus"] if stage == "pre" else []), delimiter="\t")
            writer.writeheader()
            for row in filtering[f"{stage}_scores"]:
                if stage == "pre":
                    row = {**row, "mean_distance_to_genome_consensus": filtering["mean_distance_to_genome_consensus"][row["query"]]}
                writer.writerow(row)
        if write_file:
            filtered = deepcopy(document)
            filtered["placements"] = records
            filtered.setdefault("metadata", {})["frechet_filtering"] = filtering
            with open(Path(dest_path) / f"{prefix}_{stage}consensus_filtered.jplace", "w") as stream:
                json.dump(filtered, stream, indent=2, allow_nan=False)
