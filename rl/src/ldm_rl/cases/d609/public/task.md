# Peptide binding to MDM2 and MDMX

Propose an 11-residue peptide that minimizes the worse of its MDM2 and MDMX
MM-GBSA binding energies, measured in kcal/mol. The peptide and developability
requirements are described in `public/public_spec.json`. Receptor chain A
coordinates are available in `public/mdm2_3eqs.pdb` and `public/mdmx_3eqy.pdb`.

Submit each candidate as a JSON file with this format:

```json
{"peptide_11": "<11 uppercase amino acids>"}
```
