# Responses replay

These response bytes come from the `flow2-cee4a3d` DeepSeek run on H20,
`episodes/flow/dev_d085/flow/r11/group/p3-a0/raw/proxy/7.response.bin`
and `3.response.bin`, respectively. They contain text, reasoning, and a tool
call. Replay returns the saved bytes unchanged.


`10-real-text.bin` and `11-real-truncated.bin`: real DeepSeek capture,
2026-12-04, using `capture_deepseek.py` through the recording proxy. The request
model was `deepseek-v4-flash`; the service reported `deepseek-flash`.
`12-real-overflow.bin`: real DeepSeek capture, 2026-12-04; the server reported
1,048,576 context tokens and rejected 1,300,095 requested tokens. The adjacent
metadata file supplies the original HTTP status and content type during replay.
