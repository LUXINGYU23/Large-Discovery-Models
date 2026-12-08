# Architecture

The framework coordinates teacher tree search (TTS), episode sampling and group rewards around LDM cases and the Pi harness. A single-host deployment is the supported starting point. Storage, index, queue and execution interfaces provide extension points; distributed workers, shared gateway rate limits and high-concurrency load testing remain future work.

```mermaid
flowchart LR
    CLI[CLI / scheduler] --> Q[Task queue and index]
    CLI --> TTS[Teacher campaign / Pi sidecar]
    CLI --> EP[Episode / Harbor and Pi]
    TTS --> GW[Protocol-native gateway]
    EP --> GW
    GW --> P[Model provider or capture service]
    TTS --> S[Storage: raw campaign]
    EP --> S
    S --> D[Derived calls and snapshots]
    D --> R[Group close and rewards]
    R --> TRAIN[Training consumer]
```

An episode is planned against a snapshot and a provider/model. The scheduler leases an individual path; the local backend registers a gateway route, builds a task from the visible snapshot, and runs Pi in Harbor. The gateway records the exchange; Pi replay normalizes successful responses into calls. The episode writes its terminal record and publishes the tree. Once the required paths reach terminal states, group closure evaluates candidates and computes rewards. Infrastructure failures can be retried independently, so a group is a reward and closure boundary, not the scheduling unit.

A TTS campaign runs a persistent main research session and forks leaf sessions from its history. In each round the sidecar sends provider requests through a gateway route; it records the raw exchanges while the gateway records their index and attempts. After leaf evaluation and round checkpointing, exports derive nodes, calls, leaves and rounds; eligible round starts become snapshots for episode sampling.

The protocol-native gateway keeps provider-specific paths and response bytes intact while centralizing authentication, request limits, retries and recording. It does not translate APIs or parse token usage. Normalization replays recorded response bytes through the pinned Pi parser, keeping output interpretation aligned with the harness; request views are protocol-specific. Raw campaign and episode records, checkpoints, group plans and evaluator receipts are authoritative. Calls, exports, indexes, queues and collected rewards are derived; preserve their sources when rebuilding. See [layout](data/layout.md), [gateway records](data/gateway-records.md), and [training contract](data/contracts.md).

Cloud deployments can route campaign tools, episodes and scoring through a
sandbox backend, or combine local and sandbox backends. TTS route B runs the
sidecar on the controller and its tools in task sandboxes while retaining the
research tree on the controller. See the [cloud runbook](runbook/cloud.md) and
[sandbox configuration](config/sandbox.md) for topology and isolation limits.
