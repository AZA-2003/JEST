"""Validated equal-query indexed consensus; geometry stays in the C++ index.

Each distinct n/nm name is one query. nm abundance is preserved in per-record
output but does not affect the objective. A reusable TreeConsensusIndex is also
available through JEST.CTree for callers managing their own numeric batches.
"""
from collections import Counter
from copy import deepcopy
import csv
import json
import math
import warnings
from pathlib import Path
import re

from .CTree import TreeConsensusIndex

FIELDS = ["edge_num", "likelihood", "like_weight_ratio", "distal_length", "pendant_length"]


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be finite") from exc
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


def _validate_method(method, kernel_alpha):
    if method not in ("frechet", "exponential_mode"):
        raise ValueError("Indexed consensus method must be 'frechet' or 'exponential_mode'")
    if method == "exponential_mode":
        if kernel_alpha is None:
            # Keep an omission sentinel so other methods can reject explicit rates.
            kernel_alpha = 1.0
        kernel_alpha = _finite_number(kernel_alpha, "kernel_alpha")
        if kernel_alpha <= 0:
            raise ValueError("kernel_alpha must be finite and positive")
    elif kernel_alpha is not None:
        raise ValueError("kernel_alpha is only supported with method='exponential_mode'")
    return kernel_alpha


def _edge_id(value):
    # Accept exact integral JSON numbers, but never round a fractional ID.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("edge_num must be an integer")
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        raise ValueError("edge_num must be an integer")
    value = int(value)
    if not 0 <= value <= 2**64 - 1:
        raise ValueError("edge_num must fit an unsigned 64-bit integer")
    return value


def _names(record):
    if ("n" in record) == ("nm" in record):
        raise ValueError("Every placement record requires exactly one of n or nm")
    values = record.get("n", record.get("nm"))
    if not isinstance(values, list) or not values:
        raise ValueError("Placement names must be a nonempty list")
    if "nm" in record:
        names = []
        for item in values:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError("nm entries must be [name, multiplicity]")
            if _finite_number(item[1], "nm multiplicity") <= 0:
                raise ValueError("nm multiplicity must be positive")
            names.append(item[0])
    else:
        names = values
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Query names must be nonempty strings")
    return names


def _resolve_query_groups(names, genome_map, markers, query_weights):
    if not genome_map:
        if markers is not None:
            raise ValueError("multi_copy requires a genome and marker mapping")
        return {name: "consensus" for name in names}
    if Path(genome_map).is_file():
        mapping = {}
        with open(genome_map, newline="") as stream:
            for number, row in enumerate(csv.reader(stream, delimiter="\t"), 1):
                if markers is not None:
                    if number == 1:
                        if row != ["query", "genome", "marker"]:
                            raise ValueError("multi_copy requires a TSV header: query, genome, marker")
                        continue
                    if len(row) != 3 or not all(row):
                        raise ValueError(f"Expected query, genome, marker on line {number}")
                    name, group, marker = row
                    if name in markers and markers[name] != marker:
                        raise ValueError(f"Conflicting marker for {name!r}")
                    markers[name] = marker
                    row = [name, group]
                if number == 1 and row == ["query", "genome", "weight"]:
                    continue
                if len(row) == 3:
                    try:
                        weight = float(row[2])
                    except ValueError as exc:
                        raise ValueError(f"Expected numeric weight on mapping line {number}") from exc
                    if not math.isfinite(weight) or weight <= 0:
                        raise ValueError(f"Mapping weight must be finite and positive on line {number}")
                    if row[0] in mapping and query_weights.get(row[0], 1.0) != weight:
                        raise ValueError(f"Conflicting weight for {row[0]!r}")
                    query_weights[row[0]] = weight
                    row = row[:2]
                elif len(row) == 2 and query_weights.get(row[0], 1.0) != 1.0:
                    raise ValueError(f"Conflicting weight for {row[0]!r}")
                if len(row) != 2 or not all(row):
                    raise ValueError(f"Mapping line {number} must contain query<TAB>group")
                if row[0] in mapping and mapping[row[0]] != row[1]:
                    raise ValueError(f"Conflicting mapping for {row[0]!r}")
                mapping[row[0]] = row[1]
        missing = set(names) - mapping.keys()
        if missing:
            raise ValueError(f"Missing query mapping: {sorted(missing)[0]!r}")
        return mapping
    try:
        pattern = re.compile(genome_map)
    except re.error as exc:
        raise ValueError("genome_map must be a file or valid regex") from exc
    if pattern.groups < 2:
        raise ValueError("Grouping regex requires genome (group 1) and subgenome (group 2) captures")
    mapping = {}
    for name in names:
        match = pattern.fullmatch(name)
        if match is None or not match[1] or not match[2]:
            raise ValueError(f"Grouping regex does not capture genome and subgenome for {name!r}")
        if markers is not None:
            markers[name] = match[2]
        mapping[name] = match[1]
    return mapping


def _group_members(names_by_record, mapping, markers, query_weights, retained=None):
    """Keep name-level marker identity even when several names share a record."""
    groups = {}
    for i, names in enumerate(names_by_record):
        for name in names:
            if retained is None or name in retained:
                groups.setdefault(mapping[name], []).append((i, markers.get(name), query_weights.get(name)))
    return groups


def _copy_weights(members):
    # Each represented marker contributes one unit before group normalization.
    counts = Counter(marker for _, marker, _ in members)
    scale = max(weight or 1.0 for _, _, weight in members)
    return [1 / counts[marker] if marker is not None else (weight or 1.0) / scale
            for _, marker, weight in members]


def _prepare_consensus_input(document, num_threads, *, warn_clamps=True):
    """Return the shared index, normalized distributions, and per-record names.

    Validation and normalization occur before parallel solving. The C++ index
    is constructed once and can be reused across numeric batches directly.
    """
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads <= 0:
        raise ValueError("num_threads must be a positive integer")
    fields = document.get("fields")
    if not isinstance(fields, list) or any(not isinstance(f, str) for f in fields) or len(set(fields)) != len(fields):
        raise ValueError("fields must be a list of unique field names")
    required = {"edge_num", "like_weight_ratio", "distal_length"}
    if not required <= set(fields):
        raise ValueError("Indexed consensus requires edge_num, like_weight_ratio, and distal_length")
    columns = {field: i for i, field in enumerate(fields)}
    records = document.get("placements")
    if not isinstance(records, list) or not records:
        raise ValueError("No queries supplied for consensus")
    if not isinstance(document.get("tree"), str):
        raise ValueError("jplace tree must be a string")
    index = TreeConsensusIndex(document["tree"])
    distributions, names_by_record, all_names = [], [], set()
    negative_distal = negative_pendant = 0
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Placement records must be objects")
        names = _names(record)
        for name in names:
            if name in all_names:
                raise ValueError(f"Duplicate query name: {name!r}")
            all_names.add(name)
        names_by_record.append(names)
        rows = record.get("p")
        if not isinstance(rows, list) or not rows:
            raise ValueError("Each query needs positive total placement weight")
        clean = []
        for row in rows:
            if not isinstance(row, list) or len(row) != len(fields):
                ## This is off
                raise ValueError("Placement row size does not match fields")
            edge = _edge_id(row[columns["edge_num"]])
            length = index.edge_length(edge)
            distal = _finite_number(row[columns["distal_length"]], "distal_length")
            tolerance = 32 * math.ulp(1.0) * length
            negative_distal += distal < 0
            if distal > length + tolerance:
                raise ValueError(f"distal_length outside edge {edge}")
            distal = max(0.0, min(length, distal))
            weight = _finite_number(row[columns["like_weight_ratio"]], "like_weight_ratio")
            if weight < 0:
                raise ValueError("Placement weights must be nonnegative")
            pendant = 0.0
            if "pendant_length" in columns:
                pendant = _finite_number(row[columns["pendant_length"]], "pendant_length")
                # Pendant lengths summarize the query branch; neither solver uses them.
                negative_pendant += pendant < 0
                pendant = max(0.0, pendant)
            if weight:
                clean.append((edge, distal, weight, pendant))
        if not clean:
            raise ValueError("Each query needs positive total placement weight")
        # Scale first so even finite weights whose sum overflows normalize safely.
        scale = max(row[2] for row in clean)
        total = math.fsum(row[2] / scale for row in clean)
        normalized = [(e, d, (w / scale) / total, p) for e, d, w, p in clean]
        if any(row[2] == 0 for row in normalized):
            raise ValueError("Placement weight dynamic range exceeds double precision")
        distributions.append(normalized)
    if warn_clamps and (negative_distal or negative_pendant):
        warnings.warn(f"Clamped negative placement lengths to zero: distal_length={negative_distal}, "
                      f"pendant_length={negative_pendant} (placement rows).", stacklevel=2)
    return index, distributions, names_by_record


def consensus(document, *, grouped=False, genome_map="", num_threads=1, multi_copy=False, method="exponential_mode", kernel_alpha=None):
    """Compute consensus with one immutable reference index per input batch."""
    kernel_alpha = _validate_method(method, kernel_alpha)
    if multi_copy and not grouped:
        raise ValueError("multi_copy requires grouped consensus")
    prepared = _prepare_consensus_input(document, num_threads)
    return _solve_prepared_consensus(document, prepared, grouped=grouped,
                               genome_map=genome_map, multi_copy=multi_copy, num_threads=num_threads, method=method, kernel_alpha=kernel_alpha)


def _solve_prepared_consensus(document, prepared, *, grouped, genome_map="", num_threads=1, groups=None, multi_copy=False, method, kernel_alpha=None):
    index, distributions, names_by_record = prepared
    records = document["placements"]
    columns = {field: i for i, field in enumerate(document["fields"])}
    if groups is None:
        flat_names = [name for names in names_by_record for name in names]
        if grouped:
            markers, query_weights = {}, {}
            mapping = _resolve_query_groups(flat_names, genome_map, markers if multi_copy else None, query_weights)
            groups = _group_members(names_by_record, mapping, markers, query_weights)
        else:
            groups = {i: [(i, None, None)] for i in range(len(records))}
    edges, distals, weights, offsets, query_counts, pendants = [], [], [], [0], [], []
    for members in groups.values():
        query_counts.append(len(members) if grouped else len(names_by_record[members[0][0]]))
        pendant_terms = []
        shares = _copy_weights(members)
        total_share = math.fsum(shares)
        for (i, _, _), share in zip(members, shares):
            for edge, distal, weight, pendant in distributions[i]:
                edges.append(edge)
                distals.append(distal)
                weights.append(weight * share)
                pendant_terms.append((weight * share / total_share) * pendant)
        offsets.append(len(edges))
        pendants.append(math.fsum(pendant_terms))
    if method == "exponential_mode":
        consensus_results = index.exponential_mode_batch(edges, distals, weights, offsets, query_counts, kernel_alpha, num_threads)
    else:
        consensus_results = index.solve_batch(edges, distals, weights, offsets, query_counts, num_threads)
    output, diagnostics = [], []
    for j, (group, members) in enumerate(groups.items()):
        result = consensus_results[j]
        identity = {"n": [group]} if grouped else {
            key: deepcopy(records[group][key]) for key in ("n", "nm") if key in records[group]
        }
        identity["p"] = [[result.edge_num, 0.0, 1.0, result.distal_length, pendants[j]]]
        output.append(identity)
        diagnostics.append({
            "group": group if grouped else names_by_record[group],
            "consensus_label": index.edge_label(result.edge_num),
            "edge_num": result.edge_num,
            "distal_length": result.distal_length,
            "query_count": result.query_count,
            "positive_row_count": result.positive_row_count if grouped else
                result.positive_row_count * len(names_by_record[group]),
            "mean_squared_distance": result.mean_squared_distance if math.isfinite(result.mean_squared_distance) else None,
            "root_mean_squared_distance": math.sqrt(result.mean_squared_distance) if math.isfinite(result.mean_squared_distance) else None,
            "mean_distance": result.mean_distance if math.isfinite(result.mean_distance) else None,
        })
        if multi_copy:
            diagnostics[-1].update(copy_count=len(members), marker_count=len({marker for _, marker, _ in members}))
        if method == "exponential_mode":
            diagnostics[-1].update(kernel_alpha=kernel_alpha, kernel_score=result.kernel_score,
                                   kernel_tie_count=result.kernel_tie_count,
                                   kernel_tie_tolerance=result.kernel_tie_tolerance)
    result_document = deepcopy(document)
    result_document["placements"] = output
    result_document["fields"] = FIELDS.copy()
    metadata = result_document.setdefault("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("jplace metadata must be an object")
    metadata.pop("frechet" if method == "exponential_mode" else "exponential_mode", None)
    metadata[method] = {
        "method": method, "weighting": "equal-query; within-query normalized placement weights",
        "names": "each distinct n/nm name is a query; nm abundance ignored for weighting",
        "coordinates": "distal from child; smallest incident original edge ID at contracted vertices",
        "pendant_length": "equal-query mixture mean" if "pendant_length" in columns else "zero placeholder (input unavailable)",
        "likelihood": "zero placeholder; not a sequence likelihood estimate",
        "diagnostics": diagnostics,
    }
    if any(weight is not None for members in groups.values() for _, _, weight in members):
        metadata[method]["weighting"] = "genome-map query weights; within-query normalized placement weights"
        if "pendant_length" in columns:
            metadata[method]["pendant_length"] = "query-weighted mixture mean"
    if multi_copy:
        metadata[method]["weighting"] = "equal markers; equal retained copies within each marker; normalized placement weights within each copy"
        if "pendant_length" in columns:
            metadata[method]["pendant_length"] = "marker-weighted mixture mean"
    if method == "exponential_mode":
        metadata[method].update(
            kernel_alpha=kernel_alpha,
            objective="maximize normalized sum of weight * exp(-kernel_alpha * attachment_distance)",
            score_definition="expected exponential proximity; not a normalized tree density or sequence likelihood",
            tie_policy="compare all virtual candidates to numerical maximum within 64 * long-double epsilon * total mass; choose smallest (canonical edge ID, distal length); single-point support returns that point",
            diagnostics_role="mean distance and MSE are comparison diagnostics, not optimized scores")
    return result_document, diagnostics


def run(path, *, grouped, write_file, dest_path, num_threads, get_error,
        edge_error, genome_map="", multi_copy=False, filter_queries=False,
        return_diagnostics=False, pre_filter=None, post_filter=False,
        pre_alpha=None, post_alpha=None, alpha=0.001, trials=None,
        random_placements=10, random_seed=48, random_dist_path="", post_null_path="", method="exponential_mode", kernel_alpha=None, keep_all_if_empty=True):

    kernel_alpha = _validate_method(method, kernel_alpha)
    if multi_copy and not grouped:
        raise ValueError("multi_copy requires grouped consensus")
    if pre_filter is None:
        pre_filter = grouped
    if not pre_filter and (random_dist_path or pre_alpha is not None):
        raise ValueError("pre_alpha and random_dist_path require pre_filter=True")
    post_filter = post_filter or filter_queries
    if not post_filter and post_alpha is not None:
        raise ValueError("post_alpha requires post_filter=True")
    if post_null_path and not post_filter:
        raise ValueError("post_null_path requires post_filter=True")
    if (pre_filter or post_filter) and not grouped:
        raise ValueError("Pre/post consensus filtering requires grouped consensus")
    import gzip
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as stream:
        document = json.load(stream)
    filtering = None
    remaining = before_consensus = document["placements"]
    if pre_filter or post_filter:
        from .frechet_filtering import filtered_consensus
        result, diagnostics, remaining, before_consensus, filtering = filtered_consensus(
            document, genome_map=genome_map, multi_copy=multi_copy, num_threads=num_threads, keep_all_if_empty=keep_all_if_empty,
            pre_filter=pre_filter, post_filter=post_filter,
            pre_alpha=alpha if pre_alpha is None else pre_alpha,
            post_alpha=alpha if post_alpha is None else post_alpha,
            trials=trials, random_placements=random_placements,
            random_seed=random_seed, random_dist_path=random_dist_path, post_null_path=post_null_path,
            method=method, kernel_alpha=kernel_alpha)
    else:
        result, diagnostics = consensus(document, grouped=grouped, genome_map=genome_map, multi_copy=multi_copy, num_threads=num_threads, method=method, kernel_alpha=kernel_alpha)
    if edge_error and diagnostics:
        # Report distances in unit-edge geometry at the existing consensus.
        units = TreeConsensusIndex(TreeConsensusIndex.normalized_tree(document["tree"], True))
        original, distributions, names = _prepare_consensus_input({**document, "placements": before_consensus}, num_threads, warn_clamps=False)
        if grouped:
            markers, query_weights = {}, {}
            mapping = _resolve_query_groups([n for row in names for n in row], genome_map, markers if multi_copy else None, query_weights)
            members = _group_members(names, mapping, markers, query_weights)
        else:
            members = {tuple(row): [(i, None, None)] for i, row in enumerate(names)}
        def fraction(edge, distal):
            length = original.edge_length(edge)
            return distal / length if length else 0.0
        for d in diagnostics:
            group = d["group"] if grouped else tuple(d["group"])
            points = [(e, x, w * share, pendant)
                      for (i, _, _), share in zip(members[group], _copy_weights(members[group]))
                      for e, x, w, pendant in distributions[i]]
            edges, distances, weights, _ = zip(*points)
            ref = d["edge_num"]
            d["mean_edge_distance"] = units.mean_distance_batch(
                edges, [fraction(e,x) for e,x in zip(edges, distances)], weights,
                [0,len(edges)], [ref], [fraction(ref,d["distal_length"])], num_threads)[0]
        get_error = True
    prefix = Path(str(path).removesuffix(".gz")).stem
    kind = "subgenome" if grouped else "placement"
    if write_file or get_error:
        Path(dest_path).mkdir(parents=True, exist_ok=True)
        # A label describes the selected edge's child; the coordinate is needed
        # to identify the continuous consensus, including at a proximal endpoint.
        name_column = "group" if grouped else "query"
        with open(Path(dest_path) / f"{prefix}_{kind}_consensus.tsv", "w", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow([name_column, "consensus_label", "edge_num", "distal_length"])
            for diagnostic in diagnostics:
                names = [diagnostic["group"]] if grouped else diagnostic["group"]
                for name in names:
                    writer.writerow([name, diagnostic["consensus_label"],
                                     diagnostic["edge_num"], diagnostic["distal_length"]])
    if write_file:
        with open(Path(dest_path) / f"{prefix}_{kind}_consensus.jplace", "w") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
    if get_error:
        with open(Path(dest_path) / f"{prefix}_{kind}_{method}.tsv", "w", newline="") as stream:
            diagnostic_fields = ["group", "consensus_label", "edge_num", "distal_length", "query_count",
                                 "positive_row_count", "mean_squared_distance", "root_mean_squared_distance", "mean_distance"]
            if multi_copy:
                diagnostic_fields.extend(["copy_count", "marker_count"])
            if edge_error:
                diagnostic_fields.append("mean_edge_distance")
            if method == "exponential_mode":
                diagnostic_fields += ["kernel_alpha", "kernel_score", "kernel_tie_count", "kernel_tie_tolerance"]
            writer = csv.DictWriter(stream, fieldnames=diagnostic_fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(diagnostics)
    if filtering is not None:
        from .frechet_filtering import write_filter_outputs
        write_filter_outputs(document, filtering, before_consensus, remaining,
                             dest_path=dest_path, prefix=prefix,
                             write_file=write_file, get_error=get_error)
    if return_diagnostics:
        out = {"placements": result["placements"], "diagnostics": diagnostics}
        if grouped:
            out["remaining_placements"] = remaining
        if filtering is not None:
            out["filtering"] = filtering
            out["preconsensus_placements"] = before_consensus
        return out
    if grouped:
        return result["placements"], remaining
    return result["placements"]
