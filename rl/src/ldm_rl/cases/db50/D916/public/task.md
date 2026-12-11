# Integrated ward and operating theatre scheduling

Plan admissions and nurse coverage for a 14-day hospital horizon. Minimize the competition's total weighted penalty. The published starting plan costs 2389 points (baseline_score). The published target costs 1257 points (incumbent_target_score).

The public instance /workspace/inputs/public/ward.json contains room capacities, existing occupants, patient release dates, mandatory deadlines, stay lengths, compatibility restrictions, surgery durations in minutes, daily surgeon and theatre capacity in minutes, ages, genders and nurse availability. All subscript indices are zero-based. Each admission uses the patient's listed surgeon. Surgery occurs on admission day. Residents stay in one room through their last day, truncated at the horizon. Each occupied room needs a single on-duty nurse each shift. A nurse may cover several rooms. An empty room may have an on-duty nurse or no nurse. Keep each room within its capacity, free of gender mixing and compatible with its patients. Admit mandatory patients in their allowed window. An elective patient may be postponed beyond the horizon. The verifier applies the complete instance including per-shift care requirements, nursing qualifications and workload allowances.

For each candidate you submit, write a separate UTF-8 JSON file containing **one single plan object** directly (do **not** wrap plans inside a `{"candidates": [...]}` envelope; submit multiple separate single-candidate `.json` files via `submit_candidates`). Each plan object has exactly two fields. admissions has 37 entries in the listed patient order. Use [admission_day,room_index,theatre_index] or null to postpone. staff has 42 rows in chronological order (early, late, night for each day). Each row has five values in room order, each a nurse index or null. Use exact integers within the instance ranges. Numeric spellings with equal mathematical values are equivalent. Duplicate keys, extra fields and invalid schedules are rejected. Malformed JSON, a wrapped `{"candidates": [...]}` envelope, or an invalid plan is rejected.

The single objective sums the eight terms using the weights in ward.json. The public starting breakdown is in /workspace/inputs/public/public_spec.json. Each round returns results in input order. The following fields use the same names in the public specification.

- valid — Integer flag, 1 for a legal plan, 0 on rejection.
- objective — Total weighted penalty points, lower is better. Null on rejection.
- error — Null on success. Text explaining a rejection otherwise.
- diagnostics — Object of weighted penalty points by term. Empty on rejection or when the breakdown is unavailable.
- diagnostics.RoomAgeMix — Daily age-group range in a room, weighted penalty points. Absent on rejection.
- diagnostics.RoomSkillLevel — Qualification shortfall per person and shift, weighted penalty points. Absent on rejection.
- diagnostics.ContinuityOfCare — Distinct nurses caring for each person, weighted penalty points. Absent on rejection.
- diagnostics.ExcessiveNurseWorkload — Nursing load above the shift allowance, weighted penalty points. Absent on rejection.
- diagnostics.OpenOperatingTheater — Open theatre-days, weighted penalty points. Absent on rejection.
- diagnostics.SurgeonTransfer — Additional theatres used by each surgeon on a day, weighted penalty points. Absent on rejection.
- diagnostics.PatientDelay — Days from release to admission, weighted penalty points. Absent on rejection.
- diagnostics.ElectiveUnscheduledPatients — Postponed elective patients, weighted penalty points. Absent on rejection.

The full baseline_candidate is also available in /workspace/inputs/public/public_spec.json.

```json
{"admissions":[[7,1,0],[3,4,0],[10,0,0],[4,3,0],[11,3,0],[2,2,0],[3,4,0],[2,3,0],[11,3,0],[2,0,0],[2,2,0],[7,0,0],[1,0,0],[3,4,0],[3,2,0],[1,0,0],[10,0,0],[11,4,0],[11,3,0],[4,3,0],[4,0,0],[2,3,0],[11,2,0],[13,4,0],[1,3,0],[11,4,0],[10,1,0],[1,2,0],[11,2,0],[11,4,0],[10,4,0],[11,0,0],[13,3,0],[3,4,0],[4,0,0],[7,0,0],[10,2,0]],"staff":[[4,9,11,4,9],[0,1,3,5,0],[2,7,8,2,7],[4,9,10,4,9],[0,1,6,0,1],[3,7,3,7,3],[2,4,8,2,4],[0,10,11,0,10],[1,5,9,1,5],[2,7,12,2,7],[0,4,6,0,4],[1,8,1,8,1],[3,7,9,3,7],[2,4,5,2,4],[1,6,1,6,1],[3,8,3,8,3],[0,2,5,0,2],[6,7,6,7,6],[1,4,9,10,1],[0,3,5,0,3],[2,6,8,2,6],[7,10,11,7,10],[1,5,12,1,5],[3,8,3,8,3],[0,2,7,null,null],[1,4,5,null,null],[3,6,3,null,null],[0,2,7,null,null],[1,5,8,null,null],[3,6,9,null,null],[0,2,11,null,0],[4,5,7,null,4],[3,6,3,null,6],[0,2,8,0,2],[7,9,10,7,9],[1,5,6,1,5],[4,11,12,4,11],[0,2,3,0,2],[5,6,7,5,6],[1,8,9,1,8],[3,4,10,3,4],[0,2,5,0,2]]}
```
