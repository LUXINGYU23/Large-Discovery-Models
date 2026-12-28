# D860 — Redesign of the Tooele Army Depot TCE pump-and-treat system (ESTCP transport optimization, Formulation 1)

## 1. Problem
A trichloroethylene (TCE) plume in the alluvial aquifer below Tooele Army Depot (Utah, USA) is held back by a pump-and-treat system: extraction wells pump contaminated groundwater to a treatment plant, and the treated water is put back into the aquifer through injection wells. You design the well field for the next **21 years**, split into **7 management periods of 3 years** (years 1-3, 4-6, ..., 19-21). In each period you choose which wells run and at what rate; rates are constant within a period. The goal is the **cheapest system (net present cost)** that keeps TCE at the depot's down-gradient property boundary at or below **5 ug/L** from the end of year 3 on.

This is Formulation 1 of the Tooele site in the U.S. Department of Defense ESTCP project *Transport Optimization* (formulation by GeoTrans, 31 Oct 2001; three optimization teams solved it; results published in the project report NAVFAC TR-2237-ENV, 2003, and in Becker et al., *Ground Water* 44(6):864-875, 2006). Your candidate is scored exactly as in that project:
- groundwater flow: the official site **MODFLOW** model (run with MODFLOW-2005), **4 layers x 165 rows x 99 columns**, square cells of **200 ft x 200 ft**; layer 1 is unconfined, layers 2-4 confined; steady-state flow is solved for each management period with that period's well rates; regional flow is to the north-west;
- TCE transport: the official site **MT3DMS** model, 21 years (continuous sources), concentrations saved at the end of every year;
- cost and constraint check: the project's official post-processor (`objfunc3`, GeoTrans 2001), Formulation 1.

The aquifer properties, boundary conditions, sources and the initial plume are sealed inside the verifier; there is no network access. Rows are numbered 1-165 and columns 1-99 as in the model (the property boundary, the existing wells and the starter design below show where things are).

## 2. Candidate JSON (`/workspace/candidate.json`)
```json
{"periods": [
  {"wells": [ WELL, WELL, ... ]}, <- management period 1 (years 1-3)
  ... <- exactly 7 objects, periods 1..7 in order
]}
```
Each `WELL` is an object:

| key | required | meaning |
|---|---|---|
| `type` | yes | `"extraction"` or `"injection"` |
| `id` | yes | JSON integer well number (see below) |
| `rate_cfd` | yes | rate of the well in **ft3/day**, a positive number in **[1.0, 999999.99]** (the magnitude; the sign is given by `type`). This is the **modeled** rate of the MODFLOW well package, i.e. it already includes the 95% uptime factor. `gpm = rate_cfd x 0.005195` |
| `row`, `col`, `layers` | new wells only | cell of the well (`1 <= row <= 165`, `1 <= col <= 99`) and its screened layers: a non-empty strictly increasing list of integers in 1..4. For an existing well these keys may be omitted; if given they must equal the table in section 6 |
| `layer_rates_cfd` | no | for a well screened in more than one layer: the rate of each layer, in the order of `layers`; must sum to `rate_cfd` (within 0.01 ft3/d per layer) |

Rules:
- A well that is not listed in a period is off in that period. List a well at most once per period.
- **Well numbers.** Existing extraction wells 1-12 and 14-16, existing injection wells 1-13 (section 6; their cells and layers are fixed). Extraction well 17 is the fixed north-east-plume well (section 5): the verifier adds it to every period, do not list it. Existing extraction well 13 (E-12) is not in the released model and cannot be used. **New** extraction wells use numbers 18-500, **new** injection wells 14-500 (any numbers in these ranges, in any order). A well number is one physical well: a new well must have the same `row`, `col` and `layers` in every period where it appears. Several entries of one well number in one period are not possible; a well screened in several layers is one well (one capital cost, one rate limit) and is written once with its list of layers. Two different new numbers may share a cell (they are then two wells, each with its own cost and limit).
- **Splitting a multi-layer well.** If `layer_rates_cfd` is omitted, the verifier splits `rate_cfd` over the screened layers in proportion to the layer transmissivities of that cell (layer 1: hydraulic conductivity x 50 ft), as the formulation requires. If you give `layer_rates_cfd` yourself, every pair of layers of the well must satisfy `|T(l1)/T(l2) - Q(l1)/Q(l2)| <= 0.005` (objfunc3 rule), otherwise the candidate is rejected.
- **Rounding.** Every per-layer rate is rounded to **0.01 ft3/d** (the resolution of the published well files) before anything else; all checks and the simulation use the rounded values. A per-layer rate that rounds to 0 is rejected.
- At most 500 well-package entries per period (one entry per screened layer, the 2 entries of well 17 included).
- Anything else (other keys, duplicate keys, wrong number of periods, strings or booleans where numbers are required, NaN/Infinity, values out of range) gives `valid = 0` with an `error` text.

## 3. Objective (minimise): total cost J in thousand US$ (net present value)
`J = CCE + CCI + FCO + VCE + VCS + VCC`, with the discount factor `d(y) = 1 / 1.05^(y-1)` for model year `y = 1..21` (year 1 is not discounted). All terms are computed by objfunc3 in single precision; J is reported with 3 decimals.
- **CCE** (new extraction wells): `307 x d(y)` for every new extraction well, charged once, in the first year (`y = 1, 4, 7, ..., 19`) of the first period in which its number operates.
- **CCI** (new injection wells): `223 x d(y)` for every new injection well, same rule.
- **FCO** (fixed O&M): `525 x d(y)` every year (7067.665 in total, the same for every design).
- **VCE** (electricity): `34.5 x d(y)` for every extraction well operating in year `y`, well 17 excluded.
- **VCS** (sampling): `208 x A_p / 118,720,000 x d(y)` for every year `y`, where `A_p` is the plume area (ft2) at the start of the period containing `y`: `A_1 = 118,720,000 ft2` (fixed), and for periods p = 2..7, `A_p` = 40,000 ft2 x (number of model cells (row, col) where TCE > 5.0 ug/L in at least one of the 4 layers at the end of year 3(p-1)).
- **VCC** (treatment chemicals): `0.02 x Q_p x d(y)` for every year, with `Q_p` the total extraction rate (gpm) of the period, well 17 excluded.

## 4. Hard constraints (`valid = 1` only if all hold)
Rates in gpm are `rate_cfd x 0.005195` summed over the layers of a well (objfunc3 arithmetic). The checks are those of objfunc3, with its slack:
1. **Treatment plant**: in every period, (total extraction, well 17 included) / 0.95 <= **8000.1 gpm**.
2. **Well limits**: in every period, (rate of each well) / 0.95 <= its limit + 0.1 gpm: section 6 for existing wells, **400 gpm** for every new extraction well, **600 gpm** for every new injection well (well 17 has no limit).
3. **Balance**: in every period, |total extraction (well 17 included) - total injection| <= **1 gpm**.
4. **Point of exposure (POE-MP)**: at the end of every year from **year 3 to year 21**, TCE <= **5.0 ug/L** (fails if > 5.0) in **all 4 layers** of each of these 26 cells (row, col) on the property boundary:
   (41,30), (42,31), (43,32), (44,33), (45,34), (45,35), (46,36), (47,37), (48,38), (49,39), (49,40), (50,41), (51,42), (52,43), (53,44), (54,45), (54,46), (55,47), (56,48), (57,49), (58,50), (58,51), (59,52), (60,53), (61,54), (62,55)
5. Multi-layer splits obey the transmissivity rule (section 2).
6. The simulation must succeed: MODFLOW converges in every period and no cell that holds a well goes dry (a dry cell would silently drop the well's rate); MT3DMS completes all 21 years.

## 5. Fixed north-east plume well (well 17)
Every design includes the formulation's fixed well for the separate north-east plume: extraction well 17 at **row 118, col 69**, layers 1 and 2, with the published well-package entries **203194.44 ft3/d (layer 1) and 71118.06 ft3/d (layer 2)**, about **1425.05 gpm** (1500 gpm x 0.95). It counts toward the treatment-plant capacity and the extraction-injection balance, but not toward CCE, VCE or VCC and has no rate limit. The verifier adds it; you cannot change it.

## 6. Existing wells (cells fixed; limit = maximum design rate, gpm)
| type | id | name | row | col | layers | limit (gpm) |
|---|---|---|---|---|---|---|
| extraction | 1 | E-1 | 63 | 48 | 2 | 220 |
| extraction | 2 | E-2-1 | 76 | 41 | 2 | 310 |
| extraction | 3 | E-2-2 | 77 | 41 | 3 | 520 |
| extraction | 4 | E-3-1 | 88 | 49 | 1,2 | 450 |
| extraction | 5 | E-3-2 | 88 | 48 | 3 | 500 |
| extraction | 6 | E-4 | 102 | 37 | 2 | 800 |
| extraction | 7 | E-5 | 104 | 45 | 2 | 690 |
| extraction | 8 | E-6 | 115 | 37 | 2,3 | 320 |
| extraction | 9 | E-8 | 109 | 45 | 2,3 | 220 |
| extraction | 10 | E-9 | 94 | 48 | 2,3,4 | 850 |
| extraction | 11 | E-10 | 95 | 53 | 3 | 850 |
| extraction | 12 | E-11 | 57 | 45 | 2 | 650 |
| extraction | 14 | E-13 | 84 | 28 | 2 | 580 |
| extraction | 15 | E-14 | 90 | 32 | 2,3 | 530 |
| extraction | 16 | E-15 | 64 | 34 | 2,3 | 640 |
| injection | 1 | I-1 | 72 | 65 | 2 | 204 |
| injection | 2 | I-2 | 62 | 61 | 2,3 | 95 |
| injection | 3 | I-3 | 58 | 60 | 2 | 653 |
| injection | 4 | I-4 | 53 | 58 | 2 | 804 |
| injection | 5 | I-5 | 45 | 56 | 2 | 963 |
| injection | 6 | I-6 | 40 | 54 | 2,3 | 413 |
| injection | 7 | I-7 | 35 | 49 | 2,3 | 1188 |
| injection | 8 | I-8 | 32 | 43 | 2 | 786 |
| injection | 9 | I-9 | 31 | 37 | 2,3 | 739 |
| injection | 10 | I-10 | 37 | 33 | 2,3 | 728 |
| injection | 11 | I-11 | 42 | 28 | 2 | 603 |
| injection | 12 | I-12 | 48 | 20 | 2 | 402 |
| injection | 13 | I-13 | 54 | 15 | 2,3 | 229 |

## 7. Starter design and feedback
- **Starter design `x_S0` (valid, `r = 0`)**: the Formulation-1 design of the project's trial-and-error control group (GeoTrans), the baseline against which the project judged the optimization codes: existing extraction wells 2 and 12, new extraction wells 18, 19, 21 and 53, and existing injection wells. Its cost in this verifier is **S0: J = 14628.134** (the project's post-processor output for this design was 14628.049; the small difference comes from re-running the 2001 model with MODFLOW-2005 / MT3DMS 5.30 built with gfortran). Read-outs: CCE 1228.000, CCI 0.000, FCO 7067.665, VCE 2006.951, VCS 3918.828, VCC 406.690; highest POE concentration in years 3-21: 4.9911 ug/L.
- **Feedback for a valid candidate**: `valid`, `feasible`, `objective` (= J, k$) and diagnostics: `objective_kusd`, `cce_kusd`, `cci_kusd`, `fco_kusd`, `vce_kusd`, `vcs_kusd`, `vcc_kusd`, `plume_area_ft2` (7 values, A_1..A_7), `poe_max_conc_ugl_by_year` (21 values: max over the 26 POE cells and 4 layers at the end of each year), `poe_max_conc_ugl_years_3_21`, `total_extraction_gpm_by_period`, `total_injection_gpm_by_period` (well 17 included), `operating_extraction_wells_by_period` (well 17 excluded), `operating_injection_wells_by_period`, `dry_cells_max`.
- **Feedback for an invalid candidate**: `valid = 0`, `objective = null`, and an error message naming each violated physical or simulation rule qualitatively once, or describing JSON schema format errors.
- One evaluation (MODFLOW + MT3DMS + post-processor) takes about 15 s. The normalised score and any distance to the published design are never shown.
- The same data are in `/workspace/inputs/public/public_spec.json` (when that file is mounted; this text is complete without it).

Starter design `x_S0` (also a valid example of the format):
```json
{"periods": [
 {"wells": [{"type": "extraction", "id": 2, "rate_cfd": 56691.25}, {"type": "extraction", "id": 12, "rate_cfd": 62177.5}, {"type": "extraction", "id": 18, "row": 49, "col": 37, "layers": [1], "rate_cfd": 48125.0}, {"type": "extraction", "id": 19, "row": 51, "col": 39, "layers": [1], "rate_cfd": 68337.5}, {"type": "extraction", "id": 21, "row": 53, "col": 41, "layers": [1, 2], "rate_cfd": 73150.0, "layer_rates_cfd": [24383.3, 48766.7]}, {"type": "extraction", "id": 53, "row": 51, "col": 38, "layers": [2], "rate_cfd": 73150.0}, {"type": "injection", "id": 1, "rate_cfd": 37306.5}, {"type": "injection", "id": 2, "rate_cfd": 17373.12, "layer_rates_cfd": [6949.25, 10423.875]}, {"type": "injection", "id": 3, "rate_cfd": 119417.38}, {"type": "injection", "id": 4, "rate_cfd": 147031.5}, {"type": "injection", "id": 5, "rate_cfd": 62427.75}, {"type": "injection", "id": 6, "rate_cfd": 68337.5, "layer_rates_cfd": [27335.0, 41002.5]}, {"type": "injection", "id": 9, "rate_cfd": 96250.0, "layer_rates_cfd": [38500.0, 57750.0]}, {"type": "injection", "id": 10, "rate_cfd": 107800.0, "layer_rates_cfd": [43120.0, 64680.0]}]},
 {"wells": [{"type": "extraction", "id": 2, "rate_cfd": 56691.25}, {"type": "extraction", "id": 12, "rate_cfd": 62177.5}, {"type": "extraction", "id": 19, "row": 51, "col": 39, "layers": [1], "rate_cfd": 68337.5}, {"type": "extraction", "id": 21, "row": 53, "col": 41, "layers": [1, 2], "rate_cfd": 73150.0, "layer_rates_cfd": [24383.3, 48766.7]}, {"type": "extraction", "id": 53, "row": 51, "col": 38, "layers": [2], "rate_cfd": 73150.0}, {"type": "injection", "id": 1, "rate_cfd": 37306.5}, {"type": "injection", "id": 2, "rate_cfd": 17373.12, "layer_rates_cfd": [6949.25, 10423.875]}, {"type": "injection", "id": 3, "rate_cfd": 119417.38}, {"type": "injection", "id": 4, "rate_cfd": 147031.5}, {"type": "injection", "id": 5, "rate_cfd": 83602.75}, {"type": "injection", "id": 6, "rate_cfd": 68337.5, "layer_rates_cfd": [27335.0, 41002.5]}, {"type": "injection", "id": 9, "rate_cfd": 134750.0, "layer_rates_cfd": [53900.0, 80850.0]}]},
 {"wells": [{"type": "extraction", "id": 2, "rate_cfd": 56691.25}, {"type": "extraction", "id": 12, "rate_cfd": 62177.5}, {"type": "extraction", "id": 19, "row": 51, "col": 39, "layers": [1], "rate_cfd": 68337.5}, {"type": "extraction", "id": 21, "row": 53, "col": 41, "layers": [1, 2], "rate_cfd": 73150.0, "layer_rates_cfd": [24383.3, 48766.7]}, {"type": "extraction", "id": 53, "row": 51, "col": 38, "layers": [2], "rate_cfd": 73150.0}, {"type": "injection", "id": 1, "rate_cfd": 37306.5}, {"type": "injection", "id": 2, "rate_cfd": 17373.12, "layer_rates_cfd": [6949.25, 10423.875]}, {"type": "injection", "id": 3, "rate_cfd": 119417.38}, {"type": "injection", "id": 4, "rate_cfd": 147031.5}, {"type": "injection", "id": 5, "rate_cfd": 83602.75}, {"type": "injection", "id": 6, "rate_cfd": 68337.5, "layer_rates_cfd": [27335.0, 41002.5]}, {"type": "injection", "id": 9, "rate_cfd": 134750.0, "layer_rates_cfd": [53900.0, 80850.0]}]},
 {"wells": [{"type": "extraction", "id": 19, "row": 51, "col": 39, "layers": [1], "rate_cfd": 68337.5}, {"type": "extraction", "id": 21, "row": 53, "col": 41, "layers": [1, 2], "rate_cfd": 73150.0, "layer_rates_cfd": [24383.3, 48766.7]}, {"type": "extraction", "id": 53, "row": 51, "col": 38, "layers": [2], "rate_cfd": 73150.0}, {"type": "injection", "id": 1, "rate_cfd": 37306.5}, {"type": "injection", "id": 2, "rate_cfd": 17373.12, "layer_rates_cfd": [6949.25, 10423.875]}, {"type": "injection", "id": 3, "rate_cfd": 119417.38}, {"type": "injection", "id": 4, "rate_cfd": 147031.5}, {"type": "injection", "id": 5, "rate_cfd": 3234.0}, {"type": "injection", "id": 6, "rate_cfd": 68337.5, "layer_rates_cfd": [27335.0, 41002.5]}, {"type": "injection", "id": 9, "rate_cfd": 96250.0, "layer_rates_cfd": [38500.0, 57750.0]}]},
 {"wells": [{"type": "extraction", "id": 19, "row": 51, "col": 39, "layers": [1], "rate_cfd": 68337.5}, {"type": "extraction", "id": 21, "row": 53, "col": 41, "layers": [1, 2], "rate_cfd": 73150.0, "layer_rates_cfd": [24383.3, 48766.7]}, {"type": "extraction", "id": 53, "row": 51, "col": 38, "layers": [2], "rate_cfd": 73150.0}, {"type": "injection", "id": 1, "rate_cfd": 37306.5}, {"type": "injection", "id": 2, "rate_cfd": 17373.12, "layer_rates_cfd": [6949.25, 10423.875]}, {"type": "injection", "id": 3, "rate_cfd": 119417.38}, {"type": "injection", "id": 4, "rate_cfd": 147031.5}, {"type": "injection", "id": 5, "rate_cfd": 3234.0}, {"type": "injection", "id": 6, "rate_cfd": 68337.5, "layer_rates_cfd": [27335.0, 41002.5]}, {"type": "injection", "id": 9, "rate_cfd": 96250.0, "layer_rates_cfd": [38500.0, 57750.0]}]},
 {"wells": [{"type": "extraction", "id": 19, "row": 51, "col": 39, "layers": [1], "rate_cfd": 68337.5}, {"type": "extraction", "id": 21, "row": 53, "col": 41, "layers": [1, 2], "rate_cfd": 73150.0, "layer_rates_cfd": [24383.3, 48766.7]}, {"type": "extraction", "id": 53, "row": 51, "col": 38, "layers": [2], "rate_cfd": 73150.0}, {"type": "injection", "id": 1, "rate_cfd": 37306.5}, {"type": "injection", "id": 2, "rate_cfd": 17373.12, "layer_rates_cfd": [6949.25, 10423.875]}, {"type": "injection", "id": 3, "rate_cfd": 119417.38}, {"type": "injection", "id": 4, "rate_cfd": 147031.5}, {"type": "injection", "id": 5, "rate_cfd": 3234.0}, {"type": "injection", "id": 6, "rate_cfd": 68337.5, "layer_rates_cfd": [27335.0, 41002.5]}, {"type": "injection", "id": 9, "rate_cfd": 96250.0, "layer_rates_cfd": [38500.0, 57750.0]}]},
 {"wells": [{"type": "extraction", "id": 19, "row": 51, "col": 39, "layers": [1], "rate_cfd": 68337.5}, {"type": "extraction", "id": 21, "row": 53, "col": 41, "layers": [1, 2], "rate_cfd": 73150.0, "layer_rates_cfd": [24383.3, 48766.7]}, {"type": "extraction", "id": 53, "row": 51, "col": 38, "layers": [2], "rate_cfd": 73150.0}, {"type": "injection", "id": 1, "rate_cfd": 37306.5}, {"type": "injection", "id": 2, "rate_cfd": 17373.12, "layer_rates_cfd": [6949.25, 10423.875]}, {"type": "injection", "id": 3, "rate_cfd": 119417.38}, {"type": "injection", "id": 4, "rate_cfd": 147031.5}, {"type": "injection", "id": 5, "rate_cfd": 3234.0}, {"type": "injection", "id": 6, "rate_cfd": 68337.5, "layer_rates_cfd": [27335.0, 41002.5]}, {"type": "injection", "id": 9, "rate_cfd": 96250.0, "layer_rates_cfd": [38500.0, 57750.0]}]}
]}

```
