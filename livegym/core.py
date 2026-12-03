"""Core discrete-event engine: virtual clocks, action queues, hold rules, and stepping.

This is the heart of livegym. It has no ZeroMQ, subprocess, HTTP proxy, or file
I/O dependencies—just pure simulation state and scheduling logic.

Mental model:
  - Environment time advances in integer ticks `T`, where tick `T` is `T * dt` seconds.
  - Each program ("slot") has its own virtual clock `c` and a lifecycle state:
        unbound -> running <-> blocked / waiting -> over
  - In sync modes (Paused, Charged), the runtime drives `WorldCore` in a loop:
        1. While any slot is unbound or running, wait for requests and bill
           the program's compute + LLM work to `c`.
        2. Serve any blocked slot whose `tick_of(c) <= T`, or wake any waiting
           slot whose condition holds at `T`.
        3. Once every slot is blocked in the future, waiting, or over, call
           `step()` to advance `T -> T + 1` in lockstep across all envs.
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from gymnasium import spaces

from .adapters import StepOut, coerce_action, neutral_action, stack_actions
from .codec import index_batch, pack

# Small tolerance to prevent floating-point drift at tick boundaries (e.g. 0.3 / 0.05).
EPS = 1e-9

HoldRule = Union[str, Callable[[str, int, Any, spaces.Space], Any]]


# ------------------------------------------------------------------ Data models

@dataclass
class Comms:
    """Simulated peer-to-peer message channel within a single env.

    Delivery time = sender's virtual clock + latency_s + payload_bytes / bandwidth_Bps.
    Messages are dropped with probability `loss` using a seeded RNG.
    """

    latency_s: float = 0.0
    bandwidth_Bps: Optional[float] = None
    loss: float = 0.0
    seed: int = 0


@dataclass
class SlotStats:
    """Per-program accounting collected over an episode."""

    calls: int = 0
    compute_s: float = 0.0
    llm_s: float = 0.0
    llm_calls: int = 0
    output_tokens: int = 0
    program_ticks: int = 0   # ticks driven by an explicit queued action
    held_ticks: int = 0      # ticks where the queue was empty and hold rule fired
    dropped_rows: int = 0    # action rows scheduled in the past and discarded
    msgs_sent: int = 0
    msgs_received: int = 0


@dataclass
class Slot:
    """State of one connected program controlling one or more agents in an env."""

    index: int
    env: int
    agents: Tuple[str, ...]
    name: str
    key: str
    state: str = "unbound"           # unbound | running | blocked | waiting | over
    clock: float = 0.0               # program's virtual time in seconds
    pending: Optional[dict] = None   # request waiting for env time to catch up
    wake_tick: float = math.inf      # earliest tick to wake a `waiting` slot
    wake_on_msg: bool = False        # wake early if a peer message arrives
    wait_until: Optional[float] = None
    inbox: List[dict] = field(default_factory=list)
    over_reason: str = ""
    stats: SlotStats = field(default_factory=SlotStats)


@dataclass
class StepEvents:
    """Events emitted by a single `WorldCore.step()` call for the runtime to log/notify."""

    tick: int
    sources: Dict[Tuple[int, str], str]    # (env, agent) -> "p" (program) or "h" (hold)
    rewards: Dict[str, np.ndarray]
    ended_slots: List[Tuple[Slot, bool]]   # (slot, needs_over_reply)
    ended_envs: List[int]


def _batch1(action: Any) -> Any:
    """Add a leading batch axis of size 1 to a single action (supports Dict/Tuple)."""
    if isinstance(action, dict):
        return {k: _batch1(v) for k, v in action.items()}
    if isinstance(action, tuple):
        return tuple(_batch1(v) for v in action)
    return np.asarray(action)[None]


# ------------------------------------------------------------------ Core engine

class WorldCore:
    """Pure simulation clock, action buffer, messaging, and stepping engine."""

    def __init__(
        self,
        env: Any,
        horizon_s: float,
        hold: HoldRule = "last",
        group_agents: bool = False,
        comms: Optional[Comms] = None,
    ):
        self.env = env
        self.dt = env.dt
        self.horizon_s = float(horizon_s)
        self.horizon_ticks = int(math.ceil(self.horizon_s / self.dt - EPS))
        self.hold = hold
        self.comms = comms or Comms()
        self._rng = random.Random(self.comms.seed)

        # Create one slot per (env, agent), or one slot per env if grouping all agents.
        self.slots: List[Slot] = []
        for e in range(env.num_envs):
            groups = [tuple(env.agents)] if group_agents else [(a,) for a in env.agents]
            for group in groups:
                name = group[0] if len(group) == 1 else "+".join(group)
                self.slots.append(Slot(
                    index=len(self.slots),
                    env=e,
                    agents=group,
                    name=name,
                    key=f"e{e}.{name}",
                ))
        self.by_key: Dict[str, Slot] = {s.key: s for s in self.slots}

        # Mutable per-episode state (populated by `reset()`).
        self.T = 0
        self.obs: Dict[str, Any] = {}
        self.spaces: Dict[str, spaces.Space] = {}
        self.buffers: Dict[Tuple[int, str], Dict[int, Any]] = {}
        self.last_action: Dict[Tuple[int, str], Any] = {}
        self.returns = np.zeros((env.num_envs, len(env.agents)))
        self.env_over = np.zeros(env.num_envs, bool)
        self.env_reason: List[str] = [""] * env.num_envs
        self.env_end_tick: List[Optional[int]] = [None] * env.num_envs
        self.env_final_info: List[dict] = [{} for _ in range(env.num_envs)]
        self._messages: List[Tuple[int, int, int, dict]] = []  # min-heap: (tick, seq, slot_idx, msg)
        self._msg_seq = 0

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset the underlying env and clear all episode clocks, buffers, and stats."""
        n = self.env.num_envs
        agents = self.env.agents
        self.T = 0
        self.obs = self.env.reset(seed=seed)
        self.spaces = {a: self.env.action_space(a) for a in agents}
        self.buffers = {(e, a): {} for e in range(n) for a in agents}
        self.last_action = {(e, a): None for e in range(n) for a in agents}
        self.returns = np.zeros((n, len(agents)))
        self.env_over = np.zeros(n, bool)
        self.env_reason = [""] * n
        self.env_end_tick = [None] * n
        self.env_final_info = [{} for _ in range(n)]
        self._messages = []
        self._msg_seq = 0

        for s in self.slots:
            s.state = "unbound"
            s.clock = 0.0
            s.pending = None
            s.wake_tick = math.inf
            s.wake_on_msg = False
            s.wait_until = None
            s.inbox = []
            s.over_reason = ""
            s.stats = SlotStats()

    # Clock & scheduling helpers

    def tick_of(self, t: float) -> int:
        """Convert continuous env time `t` (seconds) to its integer tick index."""
        return int(math.floor(t / self.dt + EPS))

    def all_over(self) -> bool:
        return bool(self.env_over.all())

    def slot_obs(self, slot: Slot) -> Any:
        """Slice the latest batched observation for `slot`."""
        if len(slot.agents) == 1:
            return index_batch(self.obs[slot.agents[0]], slot.env)
        return {a: index_batch(self.obs[a], slot.env) for a in slot.agents}

    def charge(self, slot: Slot, compute_s: float, llm_s: float) -> None:
        """Advance a slot's virtual clock by billed compute + LLM time."""
        slot.clock += compute_s + llm_s
        slot.stats.compute_s += compute_s
        slot.stats.llm_s += llm_s

    def ready_blocked_slots(self) -> List[Slot]:
        """Blocked slots whose virtual clock has been reached by env tick `T`."""
        return [s for s in self.slots if s.state == "blocked" and self.tick_of(s.clock) <= self.T]

    def wake_waiters(self) -> List[Slot]:
        """Find waiting slots whose wake tick or message condition holds at tick `T`."""
        woken: List[Slot] = []
        t = self.T * self.dt
        for s in self.slots:
            if s.state != "waiting":
                continue
            if self.T >= s.wake_tick or (s.wake_on_msg and s.inbox):
                # Snap virtual clock forward to current env time (or exact `wait_until`).
                s.clock = max(s.clock, t)
                if s.wait_until is not None and self.T >= s.wake_tick:
                    s.clock = max(s.clock, s.wait_until)
                woken.append(s)
        return woken

    # Action queue & wait

    def queue_action(self, slot: Slot, msg: dict) -> dict:
        """Write one action or a chunk of timed action rows into the tick queue."""
        agent = msg.get("robot") or slot.agents[0]
        if agent not in slot.agents:
            raise ValueError(f"this program controls {list(slot.agents)}, not {agent!r}")

        space = self.spaces[agent]
        rows = [coerce_action(space, a) for a in msg["chunk"]]
        # A row can span multiple env ticks when chunk `dt` > env `dt`.
        stride = max(1, int(round((msg.get("dt") or self.dt) / self.dt)))
        buf = self.buffers[(slot.env, agent)]
        now_tick = max(self.T, self.tick_of(slot.clock))

        # Determine the starting tick for row 0.
        t0 = msg.get("t0")
        mode = msg.get("mode", "replace")
        if t0 is not None:
            start = int(math.ceil(t0 / self.dt - EPS))
        elif mode == "append" and buf:
            start = max(buf) + 1
        else:
            start = now_tick

        # In "replace" mode, clear any previously queued future rows from `start` onward.
        if mode == "replace":
            cutoff = max(start, now_tick)
            for k in [k for k in buf if k >= cutoff]:
                del buf[k]

        # Fill the queue; rows that would land before `now_tick` are dropped (program was late).
        accepted = 0
        dropped = 0
        for i, action in enumerate(rows):
            for j in range(stride):
                tick = start + i * stride + j
                if tick < now_tick:
                    dropped += 1
                    continue
                buf[tick] = action
                accepted += 1

        slot.stats.dropped_rows += dropped
        first = min((k for k in range(start, start + len(rows) * stride) if k >= now_tick), default=None)
        return {
            "starts_at": None if first is None else first * self.dt,
            "accepted_ticks": accepted,
            "dropped_ticks": dropped,
        }

    def enter_wait(self, slot: Slot, msg: dict) -> Optional[dict]:
        """Park `slot` in `waiting` state, or return `{}` immediately if already satisfied."""
        until = msg.get("until")
        new_obs = msg.get("new_obs", False)
        new_msg = msg.get("new_msg", False)
        if until is None and not new_obs and not new_msg:
            new_obs = True  # bare wait() defaults to waiting for the next tick

        # Immediate wakeups: target time already passed, or inbox already has mail.
        if until is not None and until <= slot.clock + EPS:
            return {}
        if new_msg and slot.inbox:
            return {}

        wake = math.inf
        if until is not None:
            if self.tick_of(until) <= self.T:
                # Target lies within the current tick: advance the slot's clock without stepping.
                slot.clock = until
                return {}
            wake = self.tick_of(until)
        if new_obs:
            wake = min(wake, self.T + 1)

        slot.wake_tick = wake
        slot.wake_on_msg = bool(new_msg)
        slot.wait_until = until
        slot.state = "waiting"
        slot.pending = msg
        return None

    # Peer messaging

    def schedule_message(self, slot: Slot, msg: dict) -> dict:
        """Schedule a message to one peer (or '*' for all peers in the same env)."""
        to = msg.get("to", "*")
        peers = [
            s for s in self.slots
            if s.env == slot.env and s is not slot and (to == "*" or s.name == to)
        ]
        if to != "*" and not peers:
            names = [s.name for s in self.slots if s.env == slot.env and s is not slot]
            raise ValueError(f"no peer named {to!r} (peers: {names})")

        size = len(pack(msg.get("payload")))
        bw_delay = size / self.comms.bandwidth_Bps if self.comms.bandwidth_Bps else 0.0
        t_deliver = slot.clock + self.comms.latency_s + bw_delay
        deliver_tick = int(math.ceil(t_deliver / self.dt - EPS))

        sent = 0
        for peer in peers:
            if self.comms.loss and self._rng.random() < self.comms.loss:
                continue
            envelope = {
                "from": slot.name,
                "topic": msg.get("topic", ""),
                "t_sent": slot.clock,
                "t_delivered": t_deliver,
                "payload": msg.get("payload"),
            }
            if deliver_tick <= self.T:
                # Zero-latency message due on the current tick: deliver right away.
                peer.inbox.append(envelope)
            else:
                self._msg_seq += 1
                heapq.heappush(self._messages, (deliver_tick, self._msg_seq, peer.index, envelope))
            sent += 1

        slot.stats.msgs_sent += sent
        return {"sent": sent, "delivers_at": t_deliver}

    def recv_messages(self, slot: Slot) -> dict:
        """Drain and return all messages currently in `slot.inbox`."""
        msgs = slot.inbox
        slot.inbox = []
        slot.stats.msgs_received += len(msgs)
        return {"messages": msgs}

    # World step & episode termination

    def hold_action(self, e: int, agent: str) -> Any:
        """Fallback action when `(e, agent)` has nothing queued for the current tick."""
        last = self.last_action[(e, agent)]
        space = self.spaces[agent]
        if callable(self.hold):
            return coerce_action(space, self.hold(agent, e, last, space))
        if self.hold == "last" and last is not None:
            return last
        return neutral_action(space)

    def end_slot(self, slot: Slot, reason: str) -> Optional[Tuple[Slot, bool]]:
        """Mark `slot` over. Returns `(slot, needs_over_reply)` or `None` if already over."""
        if slot.state == "over":
            return None
        needs_reply = slot.state in ("blocked", "waiting")
        slot.state = "over"
        slot.over_reason = reason
        return (slot, needs_reply)

    def end_env(self, e: int, reason: str) -> List[Tuple[Slot, bool]]:
        """Mark env index `e` and all of its slots over."""
        self.env_over[e] = True
        self.env_reason[e] = reason
        self.env_end_tick[e] = self.T
        ended: List[Tuple[Slot, bool]] = []
        for s in self.slots:
            if s.env == e:
                res = self.end_slot(s, reason)
                if res is not None:
                    ended.append(res)
        return ended

    def check_env_end(self, e: int) -> Tuple[bool, List[Tuple[Slot, bool]]]:
        """Close env `e` if all of its programs have already finished or exited."""
        if not self.env_over[e] and all(s.state == "over" for s in self.slots if s.env == e):
            return True, self.end_env(e, "programs_finished")
        return False, []

    def step(self) -> StepEvents:
        """Advance the environment by one tick `T -> T + 1` in four phases."""
        T = self.T
        n = self.env.num_envs
        actions: Dict[str, Any] = {}
        sources: Dict[Tuple[int, str], str] = {}

        # 1. Pop queued action for tick T, or fall back to the hold rule.
        for agent in self.env.agents:
            items = []
            for e in range(n):
                buf = self.buffers[(e, agent)]
                for k in [k for k in buf if k < T]:
                    del buf[k]
                if T in buf:
                    act, src = buf.pop(T), "p"
                else:
                    act, src = self.hold_action(e, agent), "h"
                self.last_action[(e, agent)] = act
                items.append(act)
                sources[(e, agent)] = src
            actions[agent] = stack_actions(self.spaces[agent], items) if n > 1 else _batch1(items[0])

        # 2. Step the underlying (possibly batched) env once and update returns/stats.
        out: StepOut = self.env.step(actions)
        self.obs = out.obs
        self.T += 1

        for e in range(n):
            if self.env_over[e]:
                continue
            for i, agent in enumerate(self.env.agents):
                self.returns[e, i] += float(out.reward[agent][e])

        for s in self.slots:
            if s.state == "over" or self.env_over[s.env]:
                continue
            for agent in s.agents:
                if sources[(s.env, agent)] == "p":
                    s.stats.program_ticks += 1
                else:
                    s.stats.held_ticks += 1

        # 3. Check env termination/truncation, per-agent done, and horizon limit.
        ended_slots: List[Tuple[Slot, bool]] = []
        ended_envs: List[int] = []

        for e in range(n):
            if self.env_over[e]:
                continue
            self.env_final_info[e] = out.info[e]
            if bool(out.env_done[e]):
                inf = out.info[e]
                reason = "truncated" if inf.get("truncated") and not inf.get("terminated") else "terminated"
                ended_slots.extend(self.end_env(e, reason))
                ended_envs.append(e)
                continue
            for s in self.slots:
                if s.env == e and s.state != "over" and all(bool(out.agent_done[a][e]) for a in s.agents):
                    res = self.end_slot(s, "agent_done")
                    if res is not None:
                        ended_slots.append(res)
            env_closed, more_slots = self.check_env_end(e)
            if env_closed:
                ended_slots.extend(more_slots)
                ended_envs.append(e)

        if self.T >= self.horizon_ticks:
            for e in range(n):
                if not self.env_over[e]:
                    ended_slots.extend(self.end_env(e, "horizon"))
                    ended_envs.append(e)

        # 4. Deliver peer messages whose delivery tick has arrived.
        while self._messages and self._messages[0][0] <= self.T:
            _, _, idx, envelope = heapq.heappop(self._messages)
            self.slots[idx].inbox.append(envelope)

        return StepEvents(
            tick=T,
            sources=sources,
            rewards=out.reward,
            ended_slots=ended_slots,
            ended_envs=ended_envs,
        )
