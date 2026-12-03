# livegym

[![PyPI version](https://img.shields.io/pypi/v/livegym.svg)](https://pypi.org/project/livegym/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Run Gymnasium environments without pausing simulation time while an agent thinks.

`livegym` separates the environment runtime from the agent program. The runtime owns `env.step()`, the simulation clock, and per-agent action queues; the agent connects over ZeroMQ and interacts through a small `RobotTerminal` API.

## Quickstart

```python
# program.py
import livegym

rt = livegym.connect()
while not rt.over:
    obs = rt.observe()
    rt.act(policy(obs.data))   # single action or chunk of timed rows
    rt.wait(new_obs=True)
```

```python
# run from Python
import gymnasium as gym
import livegym

env = livegym.wrap(gym.make("Pendulum-v1"), clock="charged")
result = env.run("program.py")
print(result.summary)
```

```bash
# or from the CLI
livegym run --env Pendulum-v1 --program program.py --clock charged -n 8
```

## Clocks

| Clock | Behavior |
|---|---|
| `paused` | Thinking is free; env advances only when all programs wait (matches standard `env.step`). |
| `charged` | Measured compute (`wall` or `cpu`) + LLM latency are billed to env time. |
| `charged-tokens` | Deterministic: bills only LLM output tokens at a fixed rate (`TokenRate`). |
| `wall[:k]` | Real-time clock (optionally slowed by `k`×). |

While a program is computing, the runtime executes queued actions and falls back to the **hold rule** (`"last"`, `"zero"`, or a custom callable) when the queue is empty.

## Program API

```python
rt.spec                                            # dt, horizon_s, spaces, peers, instruction
rt.observe() -> Observation(t, tick, data)
rt.act(chunk, t0=None, mode="replace", dt=None, robot=None) -> Ack
rt.wait(until=None, new_obs=False, new_msg=False) -> float
rt.now() -> float
rt.send(to, payload, topic="") -> float            # peer name or "*"
rt.recv() -> list[Message]
rt.finish(reason="")
rt.over                                            # True once episode ends
rt.loop(policy)                                    # helper for classic obs -> action policies
```

OpenAI, Anthropic, and Gemini SDK calls are automatically routed through a local charging proxy (`OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, `GOOGLE_GEMINI_BASE_URL`). Custom endpoints can be added via `llm_upstreams={"local": "http://..."}`.

## Supported Environments

- `gymnasium.Env` — single environment
- `gymnasium.vector.VectorEnv` — one program per env index, stepped in lockstep
- Batched `gym.Env` (ManiSkill / Isaac style) — detected via `env.unwrapped.num_envs`
- PettingZoo `ParallelEnv` — one program per agent (or `group_agents=True`)

Rewards and `info` are logged by the runtime and never sent to programs.

## Install

```bash
pip install livegym
```
