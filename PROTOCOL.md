# livegym Protocol (v1)

> **Note:** If you're using the Python SDK (`livegym.connect()`), you usually won't need this. This document is only for implementing a client in another language or debugging the wire layer.

Wire contract between an agent **program** and the **runtime**.

## Transport

- **ZeroMQ:** runtime binds a `ROUTER` socket; each program connects one `REQ` socket to `LIVEGYM_ENDPOINT` (e.g. `tcp://127.0.0.1:5555`).
- **Framing:** strict request/reply using msgpack maps.
- **Arrays:** msgpack extension type `1` with payload `msgpack([dtype_str, shape]) + raw C-order bytes` (`dtype_str` uses NumPy notation, e.g. `"<f4"`, `"|u1"`).

## Environment Variables

| Variable | Description |
|---|---|
| `LIVEGYM_ENDPOINT` | Runtime ZeroMQ endpoint |
| `LIVEGYM_SLOT` | Assigned slot id (e.g. `e0.agent`, `e0.alice`) |
| `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, `GOOGLE_GEMINI_BASE_URL`, `LIVEGYM_LLM_URL` | Per-slot LLM proxy URLs |

## Operations

Every reply includes `now` (program's env time in seconds) and `over` (bool). Rejected requests return `{"error": "..."}`.

| `op` | Request fields | Reply fields |
|---|---|---|
| `hello` | `slot` (or `null`), `pid`, `version: 1` | `spec`, `env` |
| `describe` | — | `spec` |
| `observe` | — | `t`, `tick`, `obs` |
| `act` | `chunk`, `t0`?, `mode` (`"replace"`/`"append"`), `dt`?, `robot`? | `starts_at`, `accepted_ticks`, `dropped_ticks` |
| `wait` | `until`?, `new_obs`?, `new_msg`? (default: `new_obs`) | `{}` once condition holds |
| `now` | — | `{}` |
| `send` | `to` (peer name or `"*"`), `payload`, `topic`? | `sent`, `delivers_at` |
| `recv` | — | `messages`: `[{from, topic, t_sent, t_delivered, payload}]` |
| `finish` | `reason`? | `over: true` |

`spec` contains `protocol`, `slot`, `name`, `env_index`, `controls`, `peers`, `dt`, `horizon_s`, `clock`, `hold`, `instruction`, `action_space`, `observation_space`, and `comms`.

## Semantics

- **Time:** env advances in ticks of `dt` (tick `k` is time `k * dt`). Each slot maintains a virtual clock `c`. Before serving a request, work since the last reply (compute + LLM proxy charges) is added to `c`. A request is served once env tick `T >= floor(c / dt)`. The env steps only when every slot is blocked in the future, waiting, or over.
- **Actions:** `act` writes rows into a per-(env, agent) tick queue starting at `ceil(t0 / dt)` (or current tick for `"replace"`, or after the last queued row for `"append"`). Past rows are dropped and counted in `dropped_ticks`. Empty ticks use the hold rule (`"last"`, `"zero"`, or custom). Box actions are clipped to bounds.
- **Episodes:** an env ends on termination/truncation, `horizon_s`, or when all its slots finish/exit. Rewards and `info` are never sent to programs.
- **Messages:** scoped to peers in the same env. `t_delivered = c_sender + latency_s + bytes / bandwidth_Bps`, dropped with probability `loss` (seeded), and visible to `recv` once env time reaches `t_delivered`.
