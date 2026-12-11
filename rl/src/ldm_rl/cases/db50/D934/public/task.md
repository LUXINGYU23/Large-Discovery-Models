# Sequence a production line

A plant must run 100 jobs through 20 machines. Choose one job order for the whole line to minimize the time when the final job leaves machine 20. All jobs and machines are available at time zero. Every job visits machines 1 through 20 in that order, without interruption on a machine. A machine handles one job at a time. A job can wait between machines. Every operation begins as soon as its job and machine are ready.

The public workload file at `/workspace/inputs/public/job_workloads.json` has one row per job in job-ID order, starting at 1. Its four numbers give the total processing time on machines 1–5, 6–10, 11–15, and 16–20, respectively. Times for individual operations are measured in integer time units and held by the evaluator. Jobs retain their IDs when you change their positions.

The starting design runs jobs in file order and finishes at time **7840**. The target is **6171** time units. The complete starting candidate is

```json
{"order": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]}
```

For each candidate you submit, write a separate UTF-8 JSON file containing **one single candidate object** directly—sole key `order`, a list with each integer from 1 through 100 exactly once (for example `{"order": [...]}`). Do **not** wrap candidates inside a `{"candidates": [...]}` array envelope (ignore any legacy batch `"candidates"` schema in `public_spec.json`); submit multiple separate single-candidate `.json` files via `submit_candidates`.

The evaluator returns one result per slot in submission order. `valid` is 1 for a successfully evaluated legal order and 0 for a rejection. `objective` is the finish time in integer time units, or null on rejection. `error` is null on success and gives the reason on rejection. For a legal order, `diagnostics.machine_completion` lists the last job's completion time on machines 1 through 20 in time units, or null if unavailable. On rejection `diagnostics` is empty. Normalized progress is (7840 − objective) / 1669, with the start at 0 and target at 1. The round feedback exposes the physical objective and diagnostics.
