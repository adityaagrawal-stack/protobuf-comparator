#!/usr/bin/env python3
"""
compare_pb.py — Structural diff of .pb files between a "before" and "after" folder.

Goal: verify that an upgrade did not change the SHAPE of the data, even though
VALUES are allowed to change. For each matching file pair it checks:

  - field paths present in both (no fields appeared/disappeared)
  - the TYPE at each path is the same (int vs str vs object vs list ...)
  - nesting / position is the same
  - repeated fields (lists) keep a consistent element structure

It does NOT care whether the actual values differ — that's expected. It is also
insensitive to list ORDER and list LENGTH at the structural level: a repeated
field is reduced to the SET of element shapes it contains, so reordering rows or
having more/fewer rows is not reported as drift (only a genuine shape change is).

Supports three on-disk formats automatically:
  1. JSON-encoded reports that happen to be named .pb     (handled natively)
  2. A single binary protobuf message                      (decoded structurally)
  3. A length-delimited protobuf STREAM (writeDelimitedTo / SerializeDelimitedTo:
     many messages, each prefixed with its varint length)  (decoded structurally)

Binary protobuf is decoded WITHOUT a .proto schema, so fields are compared by
field NUMBER rather than name — still fine for a structural comparison. Because
there is no schema, a length-delimited field is heuristically treated as a nested
message when its bytes parse cleanly as one, otherwise as a string/bytes scalar
(this mirrors how `protoc --decode_raw` guesses).

Usage:
    python3 compare_pb.py --before /path/to/before --after /path/to/after
    python3 compare_pb.py --before ./before --after ./after --json-report report.json

Exit code is 0 if every pair is structurally identical, 1 if any drift is found,
2 for setup errors (missing folders, unmatched files when --strict, etc).
"""

import argparse
import json
import os
import sys
from collections import OrderedDict


# ----------------------------------------------------------------------------
# Loading: turn a .pb file (JSON or binary protobuf) into a Python structure
# ----------------------------------------------------------------------------

def looks_like_json(raw_bytes):
    """Heuristic: does this file start like JSON text?"""
    stripped = raw_bytes.lstrip()[:1]
    return stripped in (b"{", b"[")


def load_pb_file(path):
    """
    Return (structure, fmt) where fmt is 'json', 'protobuf' or 'protobuf_stream'.
    Raises RuntimeError on unrecoverable decode failure.
    """
    with open(path, "rb") as f:
        raw = f.read()

    if looks_like_json(raw):
        try:
            return json.loads(raw.decode("utf-8")), "json"
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise RuntimeError(f"{path}: looked like JSON but failed to parse: {e}")

    return load_protobuf(raw, path)


# --- minimal schema-less protobuf wire decoder -----------------------------

class StreamList(list):
    """A list of records that came from a length-delimited protobuf stream.

    Holds only the distinct-by-shape representative records (so a stream of
    14k identically-shaped messages collapses to one), while `.total` remembers
    how many messages were actually in the file.
    """
    total = None


class Mixed:
    """Marker: a position held more than one type across merged elements."""
    def __init__(self, types):
        self.types = types


def _read_varint(buf, i):
    """Read a base-128 varint from buf at offset i. Returns (value, next_i)."""
    shift = 0
    result = 0
    while True:
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, i
        shift += 7


def decode_message(buf, start, end):
    """
    Decode a single protobuf message from buf[start:end] into an OrderedDict
    keyed by field-number (as a string). Repeated field numbers become lists.
    Raises (IndexError, ValueError) if the bytes are not a valid message.
    """
    out = OrderedDict()
    i = start
    while i < end:
        tag, i = _read_varint(buf, i)
        field_no = tag >> 3
        wire = tag & 0x7
        key = str(field_no)

        if wire == 0:            # varint
            value, i = _read_varint(buf, i)
        elif wire == 1:          # 64-bit
            if i + 8 > end:
                raise ValueError("truncated 64-bit field")
            value = int.from_bytes(buf[i:i + 8], "little")
            i += 8
        elif wire == 5:          # 32-bit
            if i + 4 > end:
                raise ValueError("truncated 32-bit field")
            value = int.from_bytes(buf[i:i + 4], "little")
            i += 4
        elif wire == 2:          # length-delimited
            length, i = _read_varint(buf, i)
            j = i + length
            if j > end:
                raise ValueError("length-delimited field overruns message")
            value = _decode_length_delimited(buf, i, j)
            i = j
        else:                    # 3/4 = groups (deprecated), 6/7 invalid
            raise ValueError(f"unsupported wire type {wire} for field {field_no}")

        _add(out, key, value)

    if i != end:
        raise ValueError("trailing bytes in message")
    return out


def _decode_length_delimited(buf, start, end):
    """
    Decide what a length-delimited field is, schema-less. Mirrors the guess made
    by `protoc --decode_raw`: if the bytes parse cleanly as a nested message,
    treat them as one; otherwise treat them as a UTF-8 string, or raw bytes.
    """
    if end > start:
        try:
            return decode_message(buf, start, end)
        except (IndexError, ValueError):
            pass
    chunk = bytes(buf[start:end])
    try:
        return chunk.decode("utf-8")
    except UnicodeDecodeError:
        return chunk  # genuine bytes


def _add(block, field, value):
    """Insert field->value, promoting to a list on a repeated field number."""
    if field in block:
        if not isinstance(block[field], list):
            block[field] = [block[field]]
        block[field].append(value)
    else:
        block[field] = value


def load_protobuf(raw, path):
    """
    Decode binary protobuf that is either a single message or a length-delimited
    stream. Returns (structure, fmt).
    """
    n = len(raw)

    # 1) Try the whole file as one message.
    try:
        msg = decode_message(raw, 0, n)
        return msg, "protobuf"
    except (IndexError, ValueError):
        pass

    # 2) Try it as a length-delimited stream (varint length, then that many
    #    bytes of message, repeated). Keep one representative per distinct shape
    #    so a huge homogeneous stream stays cheap to compare.
    reps = OrderedDict()
    count = 0
    i = 0
    try:
        while i < n:
            length, i = _read_varint(raw, i)
            j = i + length
            if j > n:
                raise ValueError("stream frame overruns file")
            rec = decode_message(raw, i, j)
            i = j
            count += 1
            sig = shape_signature(rec)
            if sig not in reps:
                reps[sig] = rec
    except (IndexError, ValueError) as e:
        raise RuntimeError(
            f"{path}: not a single protobuf message nor a length-delimited "
            f"stream ({e})")

    if i != n:
        raise RuntimeError(
            f"{path}: trailing bytes after last stream frame — not clean protobuf")

    stream = StreamList(reps.values())
    stream.total = count
    return stream, "protobuf_stream"


# ----------------------------------------------------------------------------
# Structural fingerprint: reduce a value to its TYPE shape, dropping values
# ----------------------------------------------------------------------------

def type_name(value):
    """Coarse type label used for structural comparison."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, (bytes, bytearray)):
        return "bytes"
    if value is None:
        return "null"
    if isinstance(value, Mixed):
        return "mixed(" + "|".join(value.types) + ")"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "list"
    return type(value).__name__


def shape_signature(value):
    """A hashable canonical structure (no values) used to dedupe by shape."""
    t = type_name(value)
    if t == "object":
        return ("obj",) + tuple((k, shape_signature(v)) for k, v in value.items())
    if t == "list":
        return ("list", frozenset(shape_signature(e) for e in value))
    return t


def merge_values(values):
    """
    Collapse a list of values into ONE representative capturing the union of
    their structure (so a repeated field is compared by the shapes it contains,
    not index-by-index). Distinct scalar types at the same position become a
    Mixed marker so genuine type drift is still surfaced.
    """
    types = {type_name(v) for v in values}

    if len(types) == 1:
        t = next(iter(types))
        if t == "object":
            grouped = OrderedDict()
            for v in values:
                for k, val in v.items():
                    grouped.setdefault(k, []).append(val)
            return OrderedDict((k, merge_values(vs)) for k, vs in grouped.items())
        if t == "list":
            inner = []
            for v in values:
                inner.extend(v)
            return [merge_values(inner)] if inner else []
        return values[0]  # homogeneous scalar

    # Distinct types at this position -> surface as genuine type drift.
    return Mixed(sorted(types))


def walk_structure(value, path, acc, ignore_list_length):
    """
    Recursively record the structure of `value` into `acc` as a dict:
        path -> descriptor

    Scalars record their type name. Objects recurse per key. Lists record the
    set of element shapes (order- and count-insensitive) under a "[]" suffix,
    plus, unless suppressed, the element count under "#len".
    """
    t = type_name(value)
    acc[path] = t

    if t == "object":
        for k, v in value.items():
            child_path = f"{path}.{k}" if path else str(k)
            walk_structure(v, child_path, acc, ignore_list_length)

    elif t == "list":
        if not ignore_list_length:
            acc[f"{path}#len"] = getattr(value, "total", len(value))
        if value:
            merged = merge_values(value)
            walk_structure(merged, f"{path}[]", acc, ignore_list_length)
        else:
            acc[f"{path}[]"] = "empty"


def fingerprint(structure, ignore_list_length):
    acc = OrderedDict()
    walk_structure(structure, "", acc, ignore_list_length)
    return acc


# ----------------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------------

def compare_pair(before_struct, after_struct, ignore_list_length):
    """
    Compare two structures. Returns a list of difference records:
        {"path":..., "kind":..., "before":..., "after":...}
    Empty list == structurally identical.
    """
    fb = fingerprint(before_struct, ignore_list_length)
    fa = fingerprint(after_struct, ignore_list_length)

    diffs = []
    all_paths = list(fb.keys()) + [p for p in fa.keys() if p not in fb]

    for path in all_paths:
        in_b = path in fb
        in_a = path in fa
        if in_b and not in_a:
            diffs.append({"path": path, "kind": "removed_after_upgrade",
                          "before": fb[path], "after": None})
        elif in_a and not in_b:
            diffs.append({"path": path, "kind": "added_after_upgrade",
                          "before": None, "after": fa[path]})
        elif fb[path] != fa[path]:
            # path exists in both but the type/length descriptor changed
            kind = "length_changed" if path.endswith("#len") else "type_changed"
            diffs.append({"path": path, "kind": kind,
                          "before": fb[path], "after": fa[path]})
    return diffs


# ----------------------------------------------------------------------------
# File pairing across folders
# ----------------------------------------------------------------------------

def list_pb_files(folder):
    out = {}
    for root, _, files in os.walk(folder):
        for fn in files:
            if fn.endswith(".pb"):
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, folder)
                out[rel] = full
    return out


def pair_files(before_dir, after_dir):
    before = list_pb_files(before_dir)
    after = list_pb_files(after_dir)
    common = sorted(set(before) & set(after))
    only_before = sorted(set(before) - set(after))
    only_after = sorted(set(after) - set(before))
    return before, after, common, only_before, only_after


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Structurally compare before/after .pb files (values may "
                    "differ; structure/types/positions must match).")
    ap.add_argument("--before", required=True, help="Path to 'before' folder")
    ap.add_argument("--after", required=True, help="Path to 'after' folder")
    ap.add_argument("--ignore-list-length", action="store_true",
                    help="Do not flag changes in the number of elements in lists "
                         "(useful when row/result counts legitimately change).")
    ap.add_argument("--strict", action="store_true",
                    help="Treat files present in only one folder as a failure.")
    ap.add_argument("--json-report", metavar="PATH",
                    help="Write a machine-readable diff report to this path.")
    args = ap.parse_args()

    for d in (args.before, args.after):
        if not os.path.isdir(d):
            print(f"ERROR: not a directory: {d}", file=sys.stderr)
            sys.exit(2)

    before, after, common, only_before, only_after = pair_files(
        args.before, args.after)

    if not common:
        print("ERROR: no matching .pb filenames found in both folders.",
              file=sys.stderr)
        sys.exit(2)

    report = {"pairs": [], "only_before": only_before,
              "only_after": only_after}
    any_drift = False

    print(f"Matched {len(common)} file pair(s).\n")

    for rel in common:
        try:
            b_struct, b_fmt = load_pb_file(before[rel])
            a_struct, a_fmt = load_pb_file(after[rel])
        except RuntimeError as e:
            print(f"  [ERROR] {rel}: {e}")
            report["pairs"].append({"file": rel, "error": str(e)})
            any_drift = True
            continue

        diffs = compare_pair(b_struct, a_struct, args.ignore_list_length)
        report["pairs"].append({
            "file": rel,
            "before_format": b_fmt,
            "after_format": a_fmt,
            "diffs": diffs,
        })

        if not diffs:
            print(f"  [OK]    {rel}  — structure identical")
        else:
            any_drift = True
            print(f"  [DRIFT] {rel}  — {len(diffs)} structural difference(s):")
            for d in diffs[:50]:  # cap console noise; full set in JSON report
                print(f"            {d['kind']:22} {d['path']}  "
                      f"({d['before']} -> {d['after']})")
            if len(diffs) > 50:
                print(f"            ... and {len(diffs) - 50} more "
                      f"(see --json-report for the full list)")

    # Report unmatched files
    if only_before or only_after:
        print()
        for f in only_before:
            print(f"  [MISSING AFTER]  {f}  — present in before/ only")
        for f in only_after:
            print(f"  [MISSING BEFORE] {f}  — present in after/ only")
        if args.strict:
            any_drift = True

    if args.json_report:
        with open(args.json_report, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\nFull report written to {args.json_report}")

    print("\n" + ("FAILED: structural drift detected." if any_drift
                  else "PASSED: all pairs structurally identical."))
    sys.exit(1 if any_drift else 0)


if __name__ == "__main__":
    main()

    # /Users/adityaa1/Downloads/before_proto /Users/adityaa1/Downloads/after_proto