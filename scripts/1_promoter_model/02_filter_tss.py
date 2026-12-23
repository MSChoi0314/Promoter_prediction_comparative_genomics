import argparse
import sys

import numpy as np
import pandas as pd

CHR_COL, POS_COL, STRAND_COL = "chr", "pos_1based", "strand"
RNA_FEATURES = {"tRNA", "rRNA", "tmRNA", "ncRNA", "SRP_RNA", "RNase_P_RNA", "antisense_RNA"}


def read_table(path):
    if path.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    sep = "\t" if path.endswith((".tsv", ".txt")) else ","
    return pd.read_csv(path, sep=sep)


def parse_gff(gff_path):
    rows = []
    with open(gff_path) as f:
        for line in f:
            if line.startswith("##FASTA"):
                break
            if line.startswith("#") or not line.strip():
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9:
                continue
            if cols[2] == "CDS" or cols[2] in RNA_FEATURES:
                rows.append((cols[0], cols[2], int(cols[3]), int(cols[4]), cols[6]))
    gff = pd.DataFrame(rows, columns=["scaffold", "type", "start", "end", "strand"])
    return gff.drop_duplicates()


def window_bounds(pos, strand, up, down):
    pos = np.asarray(pos)
    plus = np.asarray(strand) == "+"
    lo = np.where(plus, pos - up, pos - down)
    hi = np.where(plus, pos + down, pos + up)
    return lo, hi


def max_overlap(lo, hi, starts, ends):
    if len(starts) == 0:
        return 0
    ov = np.minimum(hi, ends) - np.maximum(lo, starts) + 1
    return int(max(ov.max(), 0))


def annotate_tss(prom, gff, up, down):
    lo, hi = window_bounds(prom[POS_COL], prom[STRAND_COL], up, down)
    groups = {k: g for k, g in gff.groupby(["scaffold", "strand", gff["type"] == "CDS"])}
    empty = gff.iloc[0:0]

    in_cds, in_rna, antisense, win_ov = [], [], [], []
    for k, (chrom, pos, strand) in enumerate(zip(prom[CHR_COL], prom[POS_COL], prom[STRAND_COL])):
        other = "-" if strand == "+" else "+"
        cds_same = groups.get((chrom, strand, True), empty)
        cds_opp = groups.get((chrom, other, True), empty)
        rna_same = groups.get((chrom, strand, False), empty)
        in_cds.append(bool(((cds_same["start"] <= pos) & (cds_same["end"] >= pos)).any()))
        in_rna.append(bool(((rna_same["start"] <= pos) & (rna_same["end"] >= pos)).any()))
        antisense.append(bool(((cds_opp["start"] <= pos) & (cds_opp["end"] >= pos)).any()))
        win_ov.append(max_overlap(lo[k], hi[k], cds_same["start"].values, cds_same["end"].values))

    prom = prom.copy()
    prom["tss_in_same_strand_CDS"] = in_cds
    prom["tss_in_same_strand_RNA_gene"] = in_rna
    prom["antisense_TSS"] = antisense
    prom["window_same_strand_CDS_overlap_bp"] = win_ov
    return prom


def apply_filters(prom, args):
    keep = ~prom["tss_in_same_strand_CDS"]
    print(f"Dropped (TSS inside same-strand CDS): {(~keep).sum()}")

    if not args.keep_rna_gene_tss:
        m = keep & prom["tss_in_same_strand_RNA_gene"]
        print(f"Dropped (TSS inside same-strand RNA gene): {m.sum()}")
        keep &= ~m

    if args.max_window_cds_overlap is not None:
        m = keep & (prom["window_same_strand_CDS_overlap_bp"] > args.max_window_cds_overlap)
        print(f"Dropped (window overlaps CDS > {args.max_window_cds_overlap} nt): {m.sum()}")
        keep &= ~m

    if args.drop_antisense:
        m = keep & prom["antisense_TSS"]
        print(f"Dropped (antisense TSS): {m.sum()}")
        keep &= ~m

    return prom[keep]


def collapse_tss(df, window, score_col):
    df = df.copy()
    if window <= 0:
        df["n_merged_tss"] = 1
        return df

    df = df.sort_values([CHR_COL, STRAND_COL, POS_COL]).reset_index(drop=True)
    gap = df.groupby([CHR_COL, STRAND_COL])[POS_COL].diff()
    df["_cl"] = (gap.isna() | (gap > window)).cumsum()

    rank_cols, ascending = [score_col], [False]
    if "fdr_qval" in df.columns:
        rank_cols.append("fdr_qval")
        ascending.append(True)
    best = df.sort_values(rank_cols, ascending=ascending).drop_duplicates("_cl")

    agg = df.groupby("_cl").agg(n_merged_tss=(POS_COL, "size"),
                                tss_cluster_start=(POS_COL, "min"),
                                tss_cluster_end=(POS_COL, "max"),
                                tss_cluster_total=(score_col, "sum"))
    out = best.merge(agg, left_on="_cl", right_index=True).drop(columns="_cl")
    return out.sort_values([CHR_COL, POS_COL]).reset_index(drop=True)


def add_cds_distances(prom, gff):
    cds = gff[gff["type"] == "CDS"]
    cds_idx = {k: (np.sort(g["start"].values), np.sort(g["end"].values))
               for k, g in cds.groupby(["scaffold", "strand"])}

    up, down = [], []
    for chrom, pos, strand in zip(prom[CHR_COL], prom[POS_COL], prom[STRAND_COL]):
        starts, ends = cds_idx.get((chrom, strand), (np.array([]), np.array([])))
        before = ends[ends < pos]
        after = starts[starts > pos]
        d_before = pos - before.max() if len(before) else pd.NA
        d_after = after.min() - pos if len(after) else pd.NA
        if strand == "+":
            up.append(d_before)
            down.append(d_after)
        else:
            up.append(d_after)
            down.append(d_before)

    prom["dist_to_upstream_CDS"] = up
    prom["dist_to_downstream_CDS"] = down
    return prom


def read_fasta(path):
    seqs, name, buf = {}, None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if name:
                    seqs[name] = "".join(buf).upper()
                name, buf = line[1:].split()[0], []
            elif line:
                buf.append(line)
    if name:
        seqs[name] = "".join(buf).upper()
    return seqs


def extract_seqs(df, fasta_path, up, down):
    genome = read_fasta(fasta_path)
    comp = str.maketrans("ACGTN", "TGCAN")
    lo, hi = window_bounds(df[POS_COL], df[STRAND_COL], up, down)

    seqs = []
    for chrom, l, h, strand in zip(df[CHR_COL], lo, hi, df[STRAND_COL]):
        g = genome[chrom]
        if l < 1 or h > len(g):
            seqs.append(pd.NA)
            continue
        seq = g[l - 1:h]
        seqs.append(seq if strand == "+" else seq.translate(comp)[::-1])
    return seqs


def window_overlap_groups(df, up, down):
    lo, hi = window_bounds(df[POS_COL], df[STRAND_COL], up, down)
    tmp = pd.DataFrame({"chr": df[CHR_COL].values, "lo": lo, "hi": hi, "i": np.arange(len(df))})
    tmp = tmp.sort_values(["chr", "lo"])

    group = np.empty(len(df), dtype=int)
    gid, cur_chr, cur_hi = 0, None, -1
    for chrom, l, h, i in tmp.itertuples(index=False):
        if chrom != cur_chr or l > cur_hi:
            gid += 1
            cur_chr, cur_hi = chrom, h
        else:
            cur_hi = max(cur_hi, h)
        group[i] = gid
    return group


def filter_promoters(args):
    gff = parse_gff(args.gff)
    prom = read_table(args.promoters)
    for col in (CHR_COL, POS_COL, STRAND_COL, args.score_col):
        if col not in prom.columns:
            sys.exit(f"Column '{col}' not found in {args.promoters}")
    n_input = len(prom)

    missing = set(prom[CHR_COL]) - set(gff["scaffold"])
    if missing:
        sys.exit(f"Scaffolds {sorted(missing)} not in GFF (GFF has {sorted(set(gff['scaffold']))[:10]})")
    print(f"GFF: {(gff['type'] == 'CDS').sum()} CDS, {(gff['type'] != 'CDS').sum()} RNA genes")

    prom = annotate_tss(prom, gff, args.up, args.down)
    prom = apply_filters(prom, args)
    n_filtered = len(prom)

    prom = collapse_tss(prom, args.merge_window, args.score_col)
    n_merged = len(prom)

    prom = add_cds_distances(prom, gff)

    if "promoter_seq" not in prom.columns:
        if args.fasta:
            prom["promoter_seq"] = extract_seqs(prom, args.fasta, args.up, args.down)
            prom["seq_length"] = prom["promoter_seq"].str.len()
        else:
            print("No promoter_seq column and no --fasta, sequences not added")

    prom["window_overlap_group"] = window_overlap_groups(prom, args.up, args.down)
    group_counts = prom["window_overlap_group"].value_counts()
    prom["window_overlap_group_size"] = prom["window_overlap_group"].map(group_counts)

    prom.to_excel(args.output, index=False)
    print(f"Input promoters: {n_input}")
    print(f"After filters: {n_filtered}")
    print(f"After merging within {args.merge_window} bp: {n_merged}")
    print(f"Promoters sharing DNA with another window: {(prom['window_overlap_group_size'] > 1).sum()} "
          f"in {(group_counts > 1).sum()} groups")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter TSSs, merge nearby TSSs and add distances to flanking CDS")
    parser.add_argument("--gff", default="reference_Bacil/licheniformis/genomic.gff")
    parser.add_argument("--promoters", default="licheniformis_promoters_revised.xlsx",
                        help="TSS_promoters.tsv from 01_detect_tss.py (.xlsx, .tsv or .csv)")
    parser.add_argument("--output", default="filtered_promoters_with_distances.xlsx")
    parser.add_argument("--fasta", default=None, help="Genome FASTA, only used if promoter_seq is missing")
    parser.add_argument("--score_col", default="total", help="Column used to pick the main TSS of a cluster")
    parser.add_argument("--up", type=int, default=99, help="Upstream bases from TSS")
    parser.add_argument("--down", type=int, default=0, help="Downstream bases from TSS")
    parser.add_argument("--merge_window", type=int, default=100,
                        help="Merge same-strand TSSs closer than this (0 = off)")
    parser.add_argument("--keep_rna_gene_tss", action="store_true",
                        help="Keep TSSs inside same-strand tRNA/rRNA/ncRNA genes")
    parser.add_argument("--max_window_cds_overlap", type=int, default=None,
                        help="Drop TSSs whose window overlaps a same-strand CDS by more than this (bp)")
    parser.add_argument("--drop_antisense", action="store_true", help="Drop TSSs inside an opposite-strand CDS")
    args = parser.parse_args()
    filter_promoters(args)