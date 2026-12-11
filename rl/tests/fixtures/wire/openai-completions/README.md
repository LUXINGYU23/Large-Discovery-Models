# Chat Completions replay

This response is from the `stu-b086c2435d8146a097aa4af808080704` run on H20,
`episodes/chat/dev_d085/chat--warmup/r1/g0/p3-a0/raw/proxy/3.response.bin`.
It reports model `deepseek-flash` and contains a tool call. Replay returns the
saved bytes unchanged.


`10-real-text.bin` and `11-real-truncated.bin`: real DeepSeek capture,
2026-12-04, using `capture_deepseek.py` through the recording proxy. The request
model was `deepseek-v4-flash`; the service reported `deepseek-flash`.
`12-real-overflow.bin`: real DeepSeek capture, 2026-12-04; the server reported
1,048,576 context tokens and rejected 1,300,095 requested tokens. The adjacent
metadata file supplies the original HTTP status and content type during replay.
