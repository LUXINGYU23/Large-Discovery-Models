"""Append-only decision and physical request audit trail."""
import json
import threading
import time


class EventLog:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()

    def __call__(self, event, **fields):
        row = dict(time=time.time(), event=event, **fields)
        text = json.dumps(row, ensure_ascii=False, allow_nan=False)
        with self.lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(text+"\n")
        if event == "decision":
            ratio = "undefined" if fields.get("ratio") is None else f"{fields['ratio']:.6g}"
            print(f"round {fields['round']} | {fields['strategy']} | C={fields['compute_gain']:.6g} "
                  f"Q={fields['target_gain']:.6g} | ratio={ratio} | threshold={fields.get('ratio_threshold',1):g} | {fields['decision']}", flush=True)
        elif event in {"request_submitted", "request_completed", "compute_stopped", "refit", "wet_submitted"}:
            print(f"{event} | round {fields.get('round')} | "
                  f"{fields.get('request_id', fields.get('reason', ''))}", flush=True)
