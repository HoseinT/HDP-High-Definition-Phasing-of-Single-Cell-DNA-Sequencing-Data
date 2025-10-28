#!/usr/bin/env python3
"""
Split per-chromosome TSVs into per-cell TSVs.

Reads one or more TSV files where the first line is a header and the first
column contains a cell identifier. For each row, appends it to a per-cell
output file (writing the header once per cell). Designed to stream large
files and handle hundreds of cells without exceeding the open file limit.
"""

import argparse
import os
import sys
from collections import OrderedDict


def parse_args():
    ap = argparse.ArgumentParser(
        description="Split TSVs (per chromosome) into per-cell TSVs."
    )
    ap.add_argument("inputs", nargs="+", help="Input TSV files (e.g., A96213A_*.tsv)")
    ap.add_argument("-o", "--outdir", required=True, help="Output directory for per-cell TSVs")
    ap.add_argument("--cell-col", type=int, default=1,
                    help="1-based index of the cell column (default: 1)")
    ap.add_argument("--delimiter", default="\t", help="Field delimiter (default: tab)")
    ap.add_argument("--suffix", default=".tsv", help="Output file suffix (default: .tsv)")
    ap.add_argument("--max-open", type=int, default=256,
                    help="Max simultaneously open output files (default: 256)")
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    cell_idx = args.cell_col - 1
    delim = args.delimiter

    # Track which cells already had their header written
    header_written = set()

    # Simple LRU of open file handles to avoid hitting ulimit
    open_files = OrderedDict()

    def get_writer(cell_name):
        # Reuse if open
        if cell_name in open_files:
            fh = open_files.pop(cell_name)
            open_files[cell_name] = fh
            return fh
        # Evict least-recently used if at limit
        if len(open_files) >= args.max_open:
            _, fh_old = open_files.popitem(last=False)
            try:
                fh_old.close()
            except Exception:
                pass
        out_path = os.path.join(args.outdir, f"{cell_name}{args.suffix}")
        fh = open(out_path, "a", buffering=1)
        open_files[cell_name] = fh
        return fh

    total_lines = 0
    total_inputs = 0
    for path in args.inputs:
        total_inputs += 1
        try:
            with open(path, "r") as f:
                # First line is header
                header = f.readline()
                if not header:
                    continue
                header = header.rstrip("\n")
                for line in f:
                    if not line.strip():
                        continue
                    total_lines += 1
                    fields = line.rstrip("\n").split(delim)
                    if cell_idx >= len(fields):
                        # Skip malformed line
                        continue
                    cell = fields[cell_idx]
                    fh = get_writer(cell)
                    # Write header once per cell
                    if cell not in header_written:
                        fh.write(header + "\n")
                        header_written.add(cell)
                    fh.write(line)
        except FileNotFoundError:
            print(f"Warning: file not found: {path}", file=sys.stderr)
            continue

    # Close any remaining open files
    for _, fh in list(open_files.items()):
        try:
            fh.close()
        except Exception:
            pass

    print(
        f"Done. Wrote rows for {len(header_written)} cells from {total_inputs} input files "
        f"({total_lines} data lines).", file=sys.stderr
    )


if __name__ == "__main__":
    main()
