# D956 — eGFP Synonymous mRNA Thermodynamic Stabilization (LinearFold-V)

## Problem Statement

Design a 720-nucleotide synonymous coding mRNA sequence (`candidate.json`) encoding the 239-amino-acid biosafe reporter protein **enhanced Green Fluorescent Protein (eGFP)** (`MVSKGEELFT...DELYK*`, terminating in a stop codon) to **maximize thermodynamic secondary-structure stability**:

$$\text{Objective} = -\text{MFE}_{\text{LinearFold-V}}(\text{mRNA}) \quad [\text{kcal/mol}]$$

evaluated externally by the compiled C++ **LinearFold-V** Turner-2004 beam-search RNA folding engine (Huang et al., *Bioinformatics* 2019). Higher $-\text{MFE}$ corresponds to deeper base-paired secondary structure and longer in-solution mRNA chemical half-life (Zhang et al., *Nature* 2023).

## Output Format

Write `/workspace/candidate.json` with **exactly one key**, `"mrna_sequence"` (strict JSON, no extra/duplicate keys, uppercase `A/C/G/U` only):

```json
{
  "mrna_sequence": "AUGGUGAGCAAG..."
}
```

Read `/workspace/inputs/public/public_spec.json` and `/workspace/inputs/public/codon_usage_human.csv` for the exact 239-aa eGFP target sequence and human codon usage frequency table.

## Hard Biophysical Guardrails

1. **Exact Synonymous Translation**: Length exactly `720 nt` (`A, C, G, U` only); translates identically to the 239-aa eGFP sequence ending in a terminal stop codon (`UAA`, `UAG`, or `UGA`) with no premature internal stop codons.
2. **Human Translation Efficiency**: Codon Adaptation Index $\text{CAI} \ge 0.85$ computed against the exact LinearDesign human codon usage table (`/workspace/inputs/public/codon_usage_human.csv`, excluding single-codon amino acids Met/Trp and the terminal stop codon).
3. **IVT Synthesis & GC Bounds**: $0.35 \le \text{GC fraction} \le 0.75$ and maximum homopolymer run length $\le 6\ \text{nt}$.

## Anchors & Scoring

- **Published Starter Baseline ($S_0$, reward = `0.0`)**: Commercial Clontech `pEGFP-N1` wild-type eGFP mRNA (`CAI = 0.9589`) → **`253.40 kcal/mol`** (`LinearFold-V MFE = -253.40 kcal/mol`).
- **Published Incumbent Target ($H$, reward = `1.0`)**: Published **LinearDesign** balanced eGFP mRNA design (Zhang et al., *Nature* 2023, DOI `10.1038/s41586-023-06127-z`, $\lambda = 2.0$, `CAI = 0.8765`, sequence withheld) → **`426.20 kcal/mol`**.
- **Reward**: `0.0` if $\text{obj} \le S_0 + 10^{-4}$, else $(\text{obj} - S_0)/(H - S_0)$ (uncapped above `1.0`).
