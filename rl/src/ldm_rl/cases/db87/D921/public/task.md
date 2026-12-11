# D921: Cooperative Tandem Dual-Aptamer Theophylline Translational ON-Riboswitch (ViennaRNA 2.6.4, 80-nt Discrete)

## Scientific Problem
Design an **80-nucleotide regulatory sequence** embedded around **two canonical 33-nt theophylline aptamers (`mTCT8-4`)** in a **156-nt cooperative tandem bacterial translational ON-riboswitch** evaluated by the compiled **ViennaRNA 2.6.4 C++ McCaskill partition function** simultaneously at **30 °C and 37 °C**.

The assembled 156-nt mRNA leader is:
`x[0:10] + APTAMER(33nt) + x[10:34] + APTAMER(33nt) + x[34:68] + RBS(AGGAGGU) + x[68:74] + START(AUG) + x[74:80]`
where both aptamers carry exact ligand-binding motif soft-constraints (`-9.22 kcal/mol` each) in the HOLO state.

## Decision Variables (`rna_sequence`: 80-character RNA string)
Write `/workspace/candidate.json` with a single key `"rna_sequence"` (length-80 string over `A, C, G, U`).

## Hard Biophysical & Synthesis Constraints (must hold at BOTH 30 °C and 37 °C)
1. **Clean HOLO ON State**: Ribosome-initiation opening penalty $\Delta G_{\text{init}}^{\text{HOLO}} \le 2.00\text{ kcal/mol}$.
2. **Tight APO OFF Repression**: $\Delta G_{\text{init}}^{\text{APO}} \ge 7.50\text{ kcal/mol}$.
3. **True Tandem Cooperativity**: Total ligand binding stabilization $F_{\text{APO}} - F_{\text{HOLO}} \ge 10.50\text{ kcal/mol}$ (strictly exceeding the `9.22 kcal/mol` ceiling of any single aptamer!) with $P_{\text{bound}} \ge 0.95$.
4. **Synthesis & Genetic Integrity**: GC content $\in [0.42, 0.58]$, max homopolymer run $\le 4$, zero premature `AUG` in `x[10:74]`, and zero shared 7-mers between inter-aptamer bridge `x[10:34]` and expression platform `x[34:68]`.

## Objective (maximize)
Worst-temperature allosteric switching contrast:
$$\Delta\Delta G_{\text{switch}} = \min_{T \in \{30^\circ\text{C}, 37^\circ\text{C}\}}\left(\Delta G_{\text{init}}^{\text{APO}}(T) - \Delta G_{\text{init}}^{\text{HOLO}}(T)\right) \quad [\text{kcal/mol}]$$
- **Baseline (`S0`)**: `ddG = 6.10406 kcal/mol` (reward `0.0`).
- **Reward `1.0`** corresponds to the hidden cooperative tandem riboswitch frontier.
