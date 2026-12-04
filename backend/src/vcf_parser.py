"""Parse uploaded CSV or VCF genetic files into the simplified 9-feature HCM genetic vector."""

import io
import re
from typing import Any, Dict, List, Tuple
import pandas as pd

from .schema import GENETIC_FEATURES, HEALTHY_BASELINE, PRIMARY_SARCOMERIC_GENES


def _clnsig_to_weight(clnsig: str) -> float:
    s = clnsig.lower()
    if "pathogenic" in s and "likely_benign" not in s and "benign" not in s:
        return 1.0 if "likely" not in s else 0.9
    if "uncertain" in s or "vus" in s or "conflicting" in s:
        return 0.5
    if "benign" in s:
        return 0.1
    return 0.5


def _gt_multiplier(gt: str) -> float:
    if gt in {"1/1", "1|1"}:
        return 1.5
    if gt in {"0/1", "1/0", "0|1", "1|0"}:
        return 1.0
    if gt in {"0/0", "0|0", "./."}:
        return 0.0
    return 1.0


def parse_csv_genetic_file(content: bytes) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Parse first row of an uploaded CSV file into the 8 sarcomeric genes + family history."""
    df = pd.read_csv(io.BytesIO(content))
    if df.empty:
        raise ValueError("Uploaded CSV file contains no rows.")

    row = df.iloc[0].to_dict()
    features = {k: float(HEALTHY_BASELINE[k]) for k in GENETIC_FEATURES}

    for col, val in row.items():
        if pd.isna(val):
            continue
        col_clean = str(col).strip()
        short = col_clean.replace("_score", "").upper()
        if col_clean in features:
            features[col_clean] = float(val)
        elif short in PRIMARY_SARCOMERIC_GENES:
            features[short] = float(val)

    return features, _summarize_detected_variants(features)


def parse_vcf_genetic_file(content: bytes) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Parse a VCF file and extract variants in the 8 primary HCM sarcomeric genes."""
    text = content.decode("utf-8", errors="replace")
    features = {k: float(HEALTHY_BASELINE[k]) for k in GENETIC_FEATURES}
    parsed_variants: List[Dict[str, Any]] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        parts = line.split("\t")
        if len(parts) < 8:
            parts = re.split(r"\s+", line)
        if len(parts) < 8:
            continue

        chrom, pos, var_id, ref, alt, _qual, _flt, info = parts[:8]
        fmt = parts[8] if len(parts) > 8 else ""
        sample = parts[9] if len(parts) > 9 else ""

        info_dict: Dict[str, str] = {}
        for item in info.split(";"):
            if "=" in item:
                k, v = item.split("=", 1)
                info_dict[k.upper()] = v

        gene = info_dict.get("GENE", "")
        if not gene and "GENEINFO" in info_dict:
            gene = info_dict["GENEINFO"].split(":")[0]
        if not gene and "ANN" in info_dict:
            ann_parts = info_dict["ANN"].split("|")
            if len(ann_parts) > 3:
                gene = ann_parts[3]
        gene_upper = gene.strip().upper()

        clnsig = info_dict.get("CLNSIG", "Uncertain_significance")
        gt = "0/1"
        if fmt and sample and "GT" in fmt.split(":"):
            gt_idx = fmt.split(":").index("GT")
            sample_fields = sample.split(":")
            if gt_idx < len(sample_fields):
                gt = sample_fields[gt_idx]

        mult = _gt_multiplier(gt)
        score = round(min(1.5, _clnsig_to_weight(clnsig) * mult), 3)

        if gene_upper in PRIMARY_SARCOMERIC_GENES and mult > 0:
            features[gene_upper] = max(features[gene_upper], score)
            parsed_variants.append({
                "gene": gene_upper,
                "variant_id": var_id if var_id != "." else f"{chrom}:{pos}:{ref}>{alt}",
                "clnsig": clnsig,
                "genotype": gt,
                "assigned_score": score,
            })

    if not parsed_variants:
        parsed_variants = _summarize_detected_variants(features)

    return features, parsed_variants


def _summarize_detected_variants(features: Dict[str, float]) -> List[Dict[str, Any]]:
    detected = []
    for gene in PRIMARY_SARCOMERIC_GENES:
        val = float(features.get(gene, 0.0))
        if val > 0.0:
            if val >= 0.9:
                status = "Pathogenic / Likely Pathogenic"
            elif val >= 0.4:
                status = "Variant of Uncertain Significance (VUS)"
            else:
                status = "Mild / Low-Penetrance"
            detected.append({
                "gene": gene,
                "variant_id": f"{gene}_CSV",
                "clnsig": status,
                "genotype": "1/1" if val >= 1.4 else "0/1",
                "assigned_score": round(val, 3),
            })
    return detected


def parse_genetic_upload(filename: str, content: bytes) -> Tuple[Dict[str, float], List[Dict[str, Any]], str]:
    """Dispatch uploaded genetic file by extension (.vcf or .csv)."""
    lower = (filename or "").lower()
    if lower.endswith(".vcf") or content.lstrip().startswith(b"##fileformat=VCF"):
        feats, variants = parse_vcf_genetic_file(content)
        return feats, variants, "VCF"
    feats, variants = parse_csv_genetic_file(content)
    return feats, variants, "CSV"
