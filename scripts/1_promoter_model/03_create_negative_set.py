import argparse
import json
import logging
import shlex
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(seq):
    return seq.translate(COMP)[::-1]


def gc_content(seq):
    return (seq.count("G") + seq.count("C")) / len(seq)


def parse_args():
    p = argparse.ArgumentParser(description="Build coding and intergenic negatives from dRNA-seq 5' ends")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--tex_plus", nargs="+", help="Raw TEX(+) FASTQ files")
    src.add_argument("--bams", nargs="+", help="Sorted, indexed TEX(+) BAMs (skips trimming and alignment)")
    p.add_argument("--tex_minus", nargs="*", default=[], help="Raw TEX(-) FASTQ files added to the 5' end pool")
    p.add_argument("--fasta", required=True, help="Reference genome FASTA")
    p.add_argument("--gff3", required=True, help="Genome annotation GFF3")
    p.add_argument("--promoters", required=True, help="Positive CSV (contig, position, strand, sequence[, promoter])")
    p.add_argument("--out_dir", required=True, help="Output directory")
    p.add_argument("--threads", type=int, default=8, help="CPU threads to use")
    p.add_argument("--resume", action="store_true", help="Reuse trimmed FASTQs, BAMs and 5' counts in out_dir")

    p.add_argument("--min_read_len", type=int, default=20, help="Minimum read length after trimming")
    p.add_argument("--adapter_sequence", default="auto", help="3' adapter for fastp")
    p.add_argument("--min_align_rate", type=float, default=10.0, help="Minimum bowtie2 alignment rate (%%)")
    p.add_argument("--strandedness", choices=["auto", "forward", "reverse"], default="auto",
                   help="Library strandedness")
    p.add_argument("--mapq", type=int, default=0, help="Minimum MAPQ for a 5' end to count")

    p.add_argument("--up", type=int, default=99, help="Upstream bases from the window end")
    p.add_argument("--down", type=int, default=0, help="Downstream bases from the window end")

    p.add_argument("--max_5p_positions", type=int, default=0,
                   help="Maximum positions with a 5' end in the checked region")
    p.add_argument("--max_reads_per_position", type=int, default=1, help="Maximum 5' ends at a single position")
    p.add_argument("--tss_margin", type=int, default=50, help="Extra bases checked beyond the window")
    p.add_argument("--no_opposite_strand_check", action="store_true", help="Check 5' ends on the window strand only")
    p.add_argument("--promoter_buffer", type=int, default=100, help="Bases masked on each side of a positive window")
    p.add_argument("--exclude_types",
                   default="tRNA,rRNA,ncRNA,tmRNA,SRP_RNA,RNase_P_RNA,riboswitch,binding_site,sequence_feature,exon",
                   help="GFF feature types excluded from both classes")
    p.add_argument("--pseudogene_handling", choices=["intergenic", "coding", "exclude"], default="exclude",
                   help="How pseudo=true CDS are treated")
    p.add_argument("--repeat_handling", choices=["exclude", "keep"], default="exclude",
                   help="Exclude windows touching genomic repeats")
    p.add_argument("--repeat_k", type=int, default=25, help="k-mer size for the repeat mask (<=31)")
    p.add_argument("--coding_orientation", choices=["both", "sense", "antisense"], default="both",
                   help="Orientation of coding negatives relative to the CDS")
    p.add_argument("--kmer", type=int, default=20,
                   help="Reject negatives sharing a k-mer with a positive or another negative (0 = off)")

    p.add_argument("--n_coding", type=int, default=600, help="Number of coding negatives")
    p.add_argument("--n_intergenic", type=int, default=600, help="Number of intergenic negatives")
    p.add_argument("--min_gap", type=int, default=0, help="Minimum distance between sampled negatives")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p.parse_args()


def setup_logger(out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    log_file = Path(out_dir) / "negative_set.log"

    logger = logging.getLogger("negset")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_file)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger


def run_cmd(cmd, logger):
    logger.info(f"Running: {cmd}")
    result = subprocess.run(["bash", "-c", f"set -o pipefail; {cmd}"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        logger.error(f"Command failed:\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}")
        sys.exit(1)
    return result


def sample_name(fq):
    name = Path(fq).name
    for ext in (".gz", ".fastq", ".fq"):
        if name.endswith(ext):
            name = name[:-len(ext)]
    return name


def bam_label(bam_fp):
    p = Path(bam_fp)
    return f"{p.parent.name}/{p.name}" if p.parent.name else p.name


def run_fastp(in_fq, out_fq, sample, out_dir, threads, min_len, adapter, logger):
    q = shlex.quote
    html_report = Path(out_dir) / f"{sample}_fastp.html"
    json_report = Path(out_dir) / f"{sample}_fastp.json"
    adapter_opt = "" if adapter == "auto" else f"--adapter_sequence {q(adapter)} "

    cmd = (
        f"fastp -i {q(str(in_fq))} -o {q(str(out_fq))} "
        f"--thread {threads} {adapter_opt}"
        f"--trim_poly_x "
        f"--cut_tail "
        f"--cut_mean_quality 20 "
        f"--qualified_quality_phred 20 "
        f"--unqualified_percent_limit 20 "
        f"--length_required {min_len} "
        f"-h {q(str(html_report))} -j {q(str(json_report))}"
    )
    logger.info(f"fastp: {sample}")
    run_cmd(cmd, logger)


def build_bowtie2_index(fasta, out_dir, threads, logger):
    prefix = Path(out_dir) / "bt2_idx" / "reference"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if Path(f"{prefix}.1.bt2").exists():
        logger.info("Using existing Bowtie2 index")
        return str(prefix)

    logger.info("Building Bowtie2 index")
    run_cmd(f"bowtie2-build --threads {threads} {shlex.quote(str(fasta))} {shlex.quote(str(prefix))}", logger)
    return str(prefix)


def align_bowtie2(trimmed_fq, idx_prefix, out_bam, threads, min_rate, logger):
    q = shlex.quote
    stats_out = f"{out_bam}.align_stats.txt"
    cmd = (
        f"bowtie2 -p {threads} --end-to-end --very-sensitive -x {q(idx_prefix)} -U {q(trimmed_fq)} 2> {q(stats_out)} "
        f"| samtools view -b -F 4 - "
        f"| samtools sort -@ {threads} -o {q(out_bam)} -"
    )
    logger.info(f"Aligning {trimmed_fq}")
    run_cmd(cmd, logger)
    run_cmd(f"samtools index {q(out_bam)}", logger)

    last = Path(stats_out).read_text().strip().splitlines()[-1]
    logger.info(f"{bam_label(out_bam)}: {last}")
    rate = float(last.split("%")[0])
    if rate < min_rate:
        logger.error(f"{Path(out_bam).name}: alignment rate {rate}% < {min_rate}%, check adapter and reference")
        sys.exit(1)


def fastqs_to_bams(fastqs, tag, args, idx_prefix, logger):
    bams, used = [], defaultdict(int)
    for fq in fastqs:
        base = sample_name(fq)
        used[base] += 1
        name = f"{tag}_{base}" if used[base] == 1 else f"{tag}_{base}_{used[base]}"
        if used[base] > 1:
            logger.warning(f"Duplicate FASTQ name '{base}', using '{name}' for {fq}")

        trimmed = Path(args.out_dir) / f"{name}.trimmed.fq.gz"
        bam = Path(args.out_dir) / f"{name}.bam"
        if not (args.resume and trimmed.exists()):
            run_fastp(fq, trimmed, name, args.out_dir, args.threads, args.min_read_len,
                      args.adapter_sequence, logger)
        if not (args.resume and bam.exists() and Path(f"{bam}.bai").exists()):
            align_bowtie2(str(trimmed), idx_prefix, str(bam), args.threads, args.min_align_rate, logger)
        bams.append(str(bam))
    return bams


def read_fasta(fasta_fp):
    seqs, name, buf = {}, None, []
    with open(fasta_fp) as f:
        for line in f:
            if line.startswith(">"):
                if name:
                    seqs[name] = "".join(buf).upper()
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line.strip())
    if name:
        seqs[name] = "".join(buf).upper()
    return seqs


def gff_attr(attr_str):
    attrs = {}
    for kv in attr_str.split(";"):
        if "=" in kv:
            k, v = kv.split("=", 1)
            attrs[k] = v
    return attrs


def load_annotation(gff_fp, genome, exclude_types, logger):
    cds = {ch: {"+": np.zeros(len(s), bool), "-": np.zeros(len(s), bool)} for ch, s in genome.items()}
    pseudo = {ch: {"+": np.zeros(len(s), bool), "-": np.zeros(len(s), bool)} for ch, s in genome.items()}
    excl = {ch: np.zeros(len(s), bool) for ch, s in genome.items()}
    cds_list = defaultdict(list)
    n_cds = n_pseudo = 0
    excl_counts = defaultdict(int)

    with open(gff_fp) as f:
        for line in f:
            if line.startswith("##FASTA"):
                break
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[0] not in genome:
                continue

            ch, ftype, strand = parts[0], parts[2], parts[6]
            s0, e0 = int(parts[3]) - 1, int(parts[4])
            if ftype == "CDS":
                if gff_attr(parts[8]).get("pseudo", "").lower() == "true":
                    n_pseudo += 1
                    if strand in "+-":
                        pseudo[ch][strand][s0:e0] = True
                    continue
                n_cds += 1
                if strand in "+-":
                    cds[ch][strand][s0:e0] = True
                    cds_list[ch].append((s0, e0, strand))
            elif ftype in exclude_types:
                excl[ch][s0:e0] = True
                excl_counts[ftype] += 1

    if n_cds == 0:
        logger.error("No CDS found on any FASTA contig, check that GFF seqids match the FASTA headers")
        sys.exit(1)
    logger.info(f"GFF: {n_cds} CDS, {n_pseudo} pseudo=true CDS")
    logger.info("GFF excluded features: " + ", ".join(f"{k}={v}" for k, v in sorted(excl_counts.items())))

    for ch in cds_list:
        cds_list[ch].sort()
    return cds, excl, pseudo, cds_list


def repeat_mask(seq, k):
    code = np.full(len(seq), 255, np.uint8)
    arr = np.frombuffer(seq.encode(), np.uint8)
    for base, v in zip(b"ACGT", range(4)):
        code[arr == base] = v

    n = len(seq) - k + 1
    if n <= 0:
        return np.zeros(len(seq), bool)

    fwd = np.zeros(n, np.uint64)
    rev = np.zeros(n, np.uint64)
    valid = np.ones(n, bool)
    for j in range(k):
        c = code[j:j + n]
        valid &= c != 255
        cc = np.where(c == 255, 0, c).astype(np.uint64)
        fwd = fwd * np.uint64(4) + cc
        rev = rev + (np.uint64(3) - cc) * np.uint64(4 ** j)

    canon = np.minimum(fwd, rev)
    _, inv, counts = np.unique(canon, return_inverse=True, return_counts=True)
    multi = (counts[inv] > 1) & valid

    diff = np.zeros(len(seq) + 1, np.int32)
    starts = np.where(multi)[0]
    np.add.at(diff, starts, 1)
    np.add.at(diff, starts + k, -1)
    return np.cumsum(diff[:-1]) > 0


def window_bounds(t, strand, up, down):
    return (t - up, t + down) if strand == "+" else (t - down, t + up)


def window_seq(genome_seq, t, strand, up, down):
    a, b = window_bounds(t, strand, up, down)
    seq = genome_seq[a:b + 1]
    return seq if strand == "+" else revcomp(seq)


def load_positives(csv_fp, genome, up, down, buffer, logger):
    df = pd.read_csv(csv_fp, encoding="utf-8-sig")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df = df.dropna(subset=["contig", "position", "strand", "sequence"])
    df["position"] = df["position"].astype(int)

    unknown = set(df["contig"]) - set(genome)
    if unknown:
        logger.error(f"Positive contigs not in the FASTA: {sorted(unknown)}")
        sys.exit(1)
    if "promoter" in df.columns and (df["promoter"] != 1).any():
        logger.warning(f"{int((df['promoter'] != 1).sum())} rows with promoter != 1 are dropped "
                       f"from the positives but still masked from the negatives")

    prom = {ch: np.zeros(len(s), bool) for ch, s in genome.items()}
    mismatch = 0
    for r in df.itertuples():
        t = r.position - 1
        if window_seq(genome[r.contig], t, r.strand, up, down) != r.sequence.upper():
            mismatch += 1
        a, b = window_bounds(t, r.strand, up, down)
        prom[r.contig][max(0, a - buffer): b + buffer + 1] = True

    pos_df = df[df["promoter"] == 1] if "promoter" in df.columns else df
    logger.info(f"Positives: {len(df)} rows, {len(pos_df)} with promoter == 1, "
                f"{mismatch} not matching the genome with up={up} down={down}")
    if mismatch:
        logger.warning("Some positive sequences do not match the genome, check --up/--down")
    return pos_df, prom


def infer_strandedness(bam_fp, cds_list, mapq, logger):
    starts = {ch: np.array([c[0] for c in v]) for ch, v in cds_list.items()}
    counts = {"forward": 0, "reverse": 0}

    with pysam.AlignmentFile(bam_fp, "rb") as bam:
        for read in bam.fetch(until_eof=True):
            if (read.is_unmapped or read.is_secondary or read.is_supplementary
                    or read.mapping_quality < max(mapq, 20)):
                continue
            ch = read.reference_name
            if ch not in starts:
                continue

            mid = (read.reference_start + read.reference_end) // 2
            i = np.searchsorted(starts[ch], mid, side="right") - 1
            if i < 0:
                continue
            s0, e0, strand = cds_list[ch][i]
            if not (s0 <= mid < e0):
                continue

            same = (not read.is_reverse) == (strand == "+")
            counts["forward" if same else "reverse"] += 1

    total = sum(counts.values())
    inferred = "forward" if counts["forward"] >= counts["reverse"] else "reverse"
    frac = counts[inferred] / total if total else 0
    logger.info(f"{bam_label(bam_fp)}: forward={counts['forward']} reverse={counts['reverse']} "
                f"-> {inferred} ({frac:.1%})")
    if frac < 0.8:
        logger.warning(f"{bam_label(bam_fp)}: weak strand bias ({frac:.1%})")
    return inferred


def count_5prime(bam_fp, genome, lib_strand, mapq):
    cov = {s: {ch: np.zeros(len(seq), np.int32) for ch, seq in genome.items()} for s in "+-"}
    n = n_lowq = 0

    with pysam.AlignmentFile(bam_fp, "rb") as bam:
        for read in bam.fetch(until_eof=True):
            if not read.is_unmapped and read.mapping_quality <= 1:
                n_lowq += 1
            if (read.is_unmapped or read.is_secondary or read.is_supplementary or read.is_qcfail
                    or read.mapping_quality < mapq):
                continue
            ch = read.reference_name
            if ch not in genome:
                continue

            if lib_strand == "forward":
                if not read.is_reverse:
                    tx_strand, pos = "+", read.reference_start
                else:
                    tx_strand, pos = "-", read.reference_end - 1
            else:
                if not read.is_reverse:
                    tx_strand, pos = "-", read.reference_end - 1
                else:
                    tx_strand, pos = "+", read.reference_start

            cov[tx_strand][ch][pos] += 1
            n += 1
    return cov, n, n_lowq


def pooled_counts(bams, genome, args, cds_list, logger):
    cache = Path(args.out_dir) / "pooled_5prime_counts.npz"
    sig = json.dumps({"bams": [str(Path(b).resolve()) for b in bams], "mapq": args.mapq,
                      "strandedness": args.strandedness, "fasta": str(Path(args.fasta).resolve()),
                      "contigs": {ch: len(s) for ch, s in genome.items()}}, sort_keys=True)

    if args.resume and cache.exists():
        z = np.load(cache)
        if "signature" in z.files and str(z["signature"]) == sig:
            logger.info(f"Loading cached 5' end counts from {cache}")
            return {s: {ch: z[f"{s}|{ch}"] for ch in genome} for s in "+-"}
        logger.warning("Cached 5' end counts were made with different inputs, recounting")

    pooled = {s: {ch: np.zeros(len(seq), np.int32) for ch, seq in genome.items()} for s in "+-"}
    strands = {}
    for bam in bams:
        if args.strandedness == "auto":
            lib = infer_strandedness(bam, cds_list, args.mapq, logger)
        else:
            lib = args.strandedness
        strands[bam] = lib

        cov, n, n_lowq = count_5prime(bam, genome, lib, args.mapq)
        logger.info(f"{bam_label(bam)}: {n} 5' ends (MAPQ >= {args.mapq}, {lib}), {n_lowq} alignments with MAPQ <= 1")
        if n > 10000 and n_lowq == 0:
            logger.warning(f"{bam_label(bam)} has no MAPQ <= 1 alignments and was probably MAPQ-filtered, "
                           f"so 5' ends in repeats are missing. Re-align the raw FASTQs with --tex_plus.")
        if n == 0:
            logger.error(f"{bam_label(bam)}: no 5' ends counted")
            sys.exit(1)

        for s in "+-":
            for ch in genome:
                pooled[s][ch] += cov[s][ch]

    if len(set(strands.values())) > 1:
        logger.warning(f"Libraries disagree on strandedness: {strands}")
    if "reverse" in strands.values():
        logger.warning("Reverse-stranded library: the RNA 5' end is the read 3' end, which trimming can shift")

    np.savez_compressed(cache, signature=np.array(sig),
                        **{f"{s}|{ch}": pooled[s][ch] for s in "+-" for ch in genome})
    return pooled


def csum(x):
    return np.concatenate([[0], np.cumsum(x, dtype=np.int64)])


def range_sum(cs, a, b):
    return cs[b + 1] - cs[a]


def candidate_windows(ch, L, genome_seq, masks, cnt, args, logger):
    up, down, margin = args.up, args.down, args.tss_margin
    acgt = np.frombuffer(genome_seq.encode(), dtype=np.uint8)
    bad_base = ~np.isin(acgt, np.frombuffer(b"ACGT", dtype=np.uint8))

    blocked = masks["excl"][ch] | masks["prom"][ch] | bad_base
    cds_any = masks["cds"][ch]["+"] | masks["cds"][ch]["-"]
    cs_blocked = csum(blocked)
    cs_cds = {"+": csum(masks["cds"][ch]["+"]), "-": csum(masks["cds"][ch]["-"]), "any": csum(cds_any)}

    nz = {s: csum(cnt[s][ch] > 0) for s in "+-"}
    hi = {s: csum(cnt[s][ch] > args.max_reads_per_position) for s in "+-"}
    rd = {s: csum(cnt[s][ch]) for s in "+-"}

    out = {"coding": [], "intergenic": []}
    stats = defaultdict(int)
    wlen = up + down + 1
    for strand in "+-":
        opp = "-" if strand == "+" else "+"
        t = np.arange(L)
        a, b = window_bounds(t, strand, up, down)
        ok = (a >= 0) & (b < L)
        t, a, b = t[ok], a[ok], b[ok]

        clean = range_sum(cs_blocked, a, b) == 0
        n_any_cds = range_sum(cs_cds["any"], a, b)
        inter = clean & (n_any_cds == 0)
        if args.coding_orientation == "both":
            coding = clean & (n_any_cds == wlen)
        elif args.coding_orientation == "sense":
            coding = clean & (range_sum(cs_cds[strand], a, b) == wlen)
        else:
            coding = clean & (range_sum(cs_cds[opp], a, b) == wlen)
        stats[f"{strand} structural intergenic"] = int(inter.sum())
        stats[f"{strand} structural coding"] = int(coding.sum())

        if strand == "+":
            ra, rb = a, np.minimum(b + margin, L - 1)
        else:
            ra, rb = np.maximum(a - margin, 0), b
        npos = range_sum(nz[strand], ra, rb)
        nhi = range_sum(hi[strand], ra, rb)
        nreads = range_sum(rd[strand], ra, rb)

        if not args.no_opposite_strand_check:
            oa, ob = np.maximum(a - margin, 0), np.minimum(b + margin, L - 1)
            npos = npos + range_sum(nz[opp], oa, ob)
            nhi = nhi + range_sum(hi[opp], oa, ob)
            nreads = nreads + range_sum(rd[opp], oa, ob)
        quiet = (npos <= args.max_5p_positions) & (nhi == 0)

        for pool, sel in (("intergenic", inter & quiet), ("coding", coding & quiet)):
            stats[f"{strand} {pool} after 5' filter"] = int(sel.sum())
            out[pool].extend(zip(t[sel].tolist(), [strand] * int(sel.sum()), nreads[sel].tolist()))

    for k in sorted(stats):
        logger.info(f"{ch} {k}: {stats[k]}")
    return out


def positive_kmers(pos_df, k):
    kmers = set()
    if k <= 0:
        return kmers
    for s in pos_df["sequence"].str.upper():
        for seq in (s, revcomp(s)):
            for i in range(len(seq) - k + 1):
                kmers.add(seq[i:i + k])
    return kmers


def sample_pool(cands, n, genome, occupied, kmers, picked_state, pseudo_any, repeats, args, rng, pool, logger):
    order = rng.permutation(len(cands))
    picked, rejected_kmer, rejected_rep, k = [], 0, 0, args.kmer
    seen, neg_kmers = picked_state["seqs"], picked_state["kmers"]

    for i in order:
        if len(picked) == n:
            break
        ch, t, strand, nreads = cands[i]
        a, b = window_bounds(t, strand, args.up, args.down)
        occ = occupied[ch]
        if occ[max(0, a - args.min_gap): min(len(occ), b + args.min_gap + 1)].any():
            continue

        seq = window_seq(genome[ch], t, strand, args.up, args.down)
        if seq in seen or revcomp(seq) in seen:
            rejected_rep += 1
            continue

        if k > 0:
            win_kmers = [seq[j:j + k] for j in range(len(seq) - k + 1)]
            if any(x in kmers for x in win_kmers):
                rejected_kmer += 1
                continue
            if any(x in neg_kmers for x in win_kmers):
                rejected_rep += 1
                continue
            for x in win_kmers:
                neg_kmers.add(x)
                neg_kmers.add(revcomp(x))

        occ[a:b + 1] = True
        seen.add(seq)
        picked.append({"contig": ch, "position": t + 1, "strand": strand, "sequence": seq,
                       "promoter": 0, "neg_class": pool,
                       "gc": round(gc_content(seq), 4),
                       "five_prime_reads_in_region": int(nreads),
                       "pseudogene_fraction": round(float(pseudo_any[ch][a:b + 1].mean()), 3),
                       "repeat_fraction": round(float(repeats[ch][a:b + 1].mean()), 3)})

    if rejected_kmer:
        logger.info(f"{pool}: {rejected_kmer} rejected for sharing a {k}-mer with a positive")
    if rejected_rep:
        logger.info(f"{pool}: {rejected_rep} rejected as repeats of a sampled negative")
    if len(picked) < n:
        logger.warning(f"{pool}: only {len(picked)} of {n} negatives sampled")
    return picked


def main():
    args = parse_args()
    logger = setup_logger(args.out_dir)
    logger.info("Start")
    logger.info("Arguments: " + " ".join(f"{k}={v}" for k, v in vars(args).items()))

    genome = read_fasta(args.fasta)
    logger.info("Genome: " + ", ".join(f"{ch} ({len(s):,} bp)" for ch, s in genome.items()))

    cds, excl, pseudo, cds_list = load_annotation(args.gff3, genome, set(args.exclude_types.split(",")), logger)
    pseudo_any = {ch: pseudo[ch]["+"] | pseudo[ch]["-"] for ch in genome}
    if args.pseudogene_handling == "coding":
        for ch in genome:
            for st in "+-":
                cds[ch][st] = cds[ch][st] | pseudo[ch][st]
    elif args.pseudogene_handling == "exclude":
        for ch in genome:
            excl[ch] = excl[ch] | pseudo_any[ch]
    logger.info(f"Pseudogenes treated as: {args.pseudogene_handling}")

    if not 1 <= args.repeat_k <= 31:
        logger.error("--repeat_k must be between 1 and 31")
        sys.exit(1)
    repeats = {ch: repeat_mask(seq, args.repeat_k) for ch, seq in genome.items()}
    n_repeat = sum(int(r.sum()) for r in repeats.values())
    logger.info(f"Repeats ({args.repeat_k}-mers seen more than once): {n_repeat:,} bp, {args.repeat_handling}")
    if args.repeat_handling == "exclude":
        for ch in genome:
            excl[ch] = excl[ch] | repeats[ch]

    pos_df, prom = load_positives(args.promoters, genome, args.up, args.down, args.promoter_buffer, logger)

    if args.tex_plus:
        idx_prefix = build_bowtie2_index(args.fasta, args.out_dir, args.threads, logger)
        bams = fastqs_to_bams(args.tex_plus, "TEXplus", args, idx_prefix, logger)
    else:
        bams = list(args.bams)
    if args.tex_minus:
        if not args.tex_plus:
            idx_prefix = build_bowtie2_index(args.fasta, args.out_dir, args.threads, logger)
        bams += fastqs_to_bams(args.tex_minus, "TEXminus", args, idx_prefix, logger)
        logger.info("TEX(-) libraries added to the 5' end pool")

    logger.info("Counting 5' ends")
    cnt = pooled_counts(bams, genome, args, cds_list, logger)
    for s in "+-":
        n_reads = sum(int(v.sum()) for v in cnt[s].values())
        n_pos = sum(int((v > 0).sum()) for v in cnt[s].values())
        logger.info(f"Pooled 5' ends on {s} strand: {n_reads:,} reads at {n_pos:,} positions")

    masks = {"cds": cds, "excl": excl, "prom": prom}
    rng = np.random.default_rng(args.seed)
    kmers = positive_kmers(pos_df, args.kmer)
    occupied = {ch: prom[ch].copy() for ch in genome}

    cand = {"coding": [], "intergenic": []}
    for ch, seq in genome.items():
        c = candidate_windows(ch, len(seq), seq, masks, cnt, args, logger)
        for pool in cand:
            cand[pool].extend((ch, *x) for x in c[pool])

    picked, picked_state = [], {"seqs": set(), "kmers": set()}
    for pool, n in (("intergenic", args.n_intergenic), ("coding", args.n_coding)):
        logger.info(f"{pool}: {len(cand[pool]):,} candidate windows")
        picked += sample_pool(cand[pool], n, genome, occupied, kmers, picked_state, pseudo_any,
                              repeats, args, rng, pool, logger)

    if not picked:
        logger.error("No negatives passed the filters, relax --max_5p_positions or --promoter_buffer")
        sys.exit(1)

    out_dir = Path(args.out_dir)
    neg = pd.DataFrame(picked)
    neg.to_csv(out_dir / "negatives.csv", index=False)

    bounds = [window_bounds(p - 1, s, args.up, args.down) for p, s in zip(neg["position"], neg["strand"])]
    bed = pd.DataFrame({"contig": neg["contig"],
                        "start0": [a for a, _ in bounds],
                        "end0": [b + 1 for _, b in bounds],
                        "name": neg["neg_class"],
                        "score": 0,
                        "strand": neg["strand"]})
    bed.to_csv(out_dir / "negatives.bed", sep="\t", header=False, index=False)

    pos_out = pos_df[["contig", "position", "strand", "sequence"]].assign(promoter=1, neg_class="positive")
    combined = pd.concat([pos_out, neg[["contig", "position", "strand", "sequence", "promoter", "neg_class"]]])
    combined.to_csv(out_dir / "combined_dataset.csv", index=False)

    lines = ["class\tn\tmean_GC\tsd_GC"]
    for name, seqs in (("positive", pos_df["sequence"].str.upper()),
                       ("coding", neg.loc[neg["neg_class"] == "coding", "sequence"]),
                       ("intergenic", neg.loc[neg["neg_class"] == "intergenic", "sequence"])):
        v = np.array([gc_content(s) for s in seqs]) if len(seqs) else np.array([np.nan])
        lines.append(f"{name}\t{len(seqs)}\t{np.nanmean(v):.3f}\t{np.nanstd(v):.3f}")
    (out_dir / "summary_gc.tsv").write_text("\n".join(lines) + "\n")
    logger.info("GC summary:\n" + "\n".join(lines))

    n_pseudo = int(((neg["neg_class"] == "intergenic") & (neg["pseudogene_fraction"] > 0.5)).sum())
    logger.info(f"Intergenic negatives mostly (>50%) in pseudogenes: {n_pseudo}")
    logger.info(f"Wrote {len(neg)} negatives to {out_dir / 'negatives.csv'}")
    logger.info("Done")


if __name__ == "__main__":
    main()