# Offshore wind farm site selection

Select 61 of the fixed set of 79 Poisson-disc sampled candidate positions for identical offshore turbines. Minimize the discounted lifetime cost of electricity in EUR/kWh. Turbines affect one another's wind speeds. Spreading them apart can improve energy yield and increase the cost of connecting them to the substation.

Site IDs run from 1 to 79. The list of planar site coordinates in metres and the fixed substation position are in `/workspace/inputs/public/public_spec.json`. ID 1 corresponds to the first row. IDs must be distinct. Every pair of selected sites must be at least 351 metres apart. The published site pool satisfies this spacing for every pair. Order has no effect.

The evaluator computes annual production using a multiplicative Jensen wake model at 12 wind directions and four wind speeds with a site-specific wind distribution and turbine power curve. It sorts turbines by angle around the substation, partitions them into consecutive feeders by maximum cable capacity, and connects each feeder's minimum spanning tree through its nearest turbine. Each segment uses the smallest cable that can carry its downstream load. Fixed costs and collection-cable costs are divided by discounted energy over 25 years at 5%. Feedback lists designs in submission order under `results`. A scored design has `valid` equal to 1, `feasible` equal to true, its cost in EUR/kWh under `objective`, and a null `error`. The `diagnostics` object gives `annual_energy_kWh` in kWh/year and `collection_cable_EUR` in EUR when available. A rejected design has `valid` equal to 0, `feasible` equal to false, a null `objective`, an empty `diagnostics` object and a reason in `error`. A malformed round returns one rejection.

The starting layout costs 0.05620536095968027 EUR/kWh. The published target (`incumbent_target_score`) is 0.05567887917179576 EUR/kWh. The starting layout in submission format is

```json
{"sites": [1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 22, 23, 24, 26, 28, 31, 32, 33, 34, 35, 36, 37, 38, 40, 41, 43, 45, 47, 49, 50, 52, 53, 54, 55, 57, 58, 59, 60, 62, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78]}
```

For each candidate you submit in this round, write a separate UTF-8 JSON file containing **one single candidate object** in the format shown above—sole key `sites` containing 61 distinct site IDs in 1..79 (for example `{"sites": [...]}`). Do **not** wrap designs inside a `{"candidates": [...]}` array envelope; submit multiple separate single-candidate `.json` files via `submit_candidates`.
