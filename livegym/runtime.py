"""The runtime shell: ZeroMQ transport, subprocess lifecycle, LLM proxy, and logging.

All simulation clock, action queue, hold rule, messaging, and stepping logic
lives in `core.py` (`WorldCore`). This module wraps `WorldCore` with:
- a ZeroMQ ROUTER socket speaking PROTOCOL.md
- subprocess launching, CPU/wall timing (`psutil`), and timeouts
- the local LLM charging proxy (`LLMProxy`)
- JSONL tick/event logging and episode scoring (`Result`)
"""

from __future__ import annotations

import dataclasses
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import psutil
import zmq
from gymnasium import spaces

from . import PROTOCOL_VERSION
from .adapters import adapt
from .clocks import Clock, Wall, parse_clock
from .codec import jsonable, pack, unpack
from .core import Comms, HoldRule, Slot, SlotStats, WorldCore
from .proxy import LLMProxy


@dataclass
class _SlotProc:
    """Transport & OS-process state for a slot (kept out of WorldCore)."""

    identity: Optional[bytes] = None
    pid: Optional[int] = None
    popen: Optional[subprocess.Popen] = None
    released_wall: float = 0.0
    last_cpu: float = 0.0
    llm_charge: float = 0.0
    llm_wall: float = 0.0


@dataclass
class Result:
    episodes: List[dict]
    slots: List[dict]
    summary: dict
    log_path: Optional[str]

    def __repr__(self) -> str:
        return f"Result(summary={json.dumps(self.summary, indent=2)})"


def describe_space(s: spaces.Space) -> dict:
    if isinstance(s, spaces.Box):
        return {
            "type": "box",
            "shape": list(s.shape),
            "dtype": str(s.dtype),
            "low": jsonable(s.low),
            "high": jsonable(s.high),
        }
    if isinstance(s, spaces.Discrete):
        return {"type": "discrete", "n": int(s.n), "start": int(s.start)}
    if isinstance(s, spaces.MultiDiscrete):
        return {"type": "multi_discrete", "nvec": jsonable(s.nvec)}
    if isinstance(s, spaces.MultiBinary):
        return {"type": "multi_binary", "shape": list(s.shape)}
    if isinstance(s, spaces.Dict):
        return {"type": "dict", "spaces": {k: describe_space(v) for k, v in s.spaces.items()}}
    if isinstance(s, spaces.Tuple):
        return {"type": "tuple", "spaces": [describe_space(v) for v in s.spaces]}
    return {"type": type(s).__name__, "repr": repr(s)}


def _proc_tree_cpu(proc: psutil.Process) -> float:
    total = 0.0
    try:
        for child in [proc] + proc.children(recursive=True):
            try:
                times = child.cpu_times()
                total += times.user + times.system
            except psutil.Error:
                pass
    except psutil.Error:
        pass
    return total


def resolve_program(program: Union[str, Sequence[str]]) -> Tuple[List[str], Optional[str]]:
    """Resolve a folder (`run` or `main.py`), a `.py` file, or a command."""
    if not isinstance(program, str):
        return list(program), None
    path = Path(program)
    if path.is_dir():
        run_bin = path / "run"
        if run_bin.exists():
            return [str(run_bin.resolve())], str(path.resolve())
        main_py = path / "main.py"
        if main_py.exists():
            return [sys.executable, str(main_py.resolve())], str(path.resolve())
        raise FileNotFoundError(f"{program}: expected an executable `run` or a main.py")
    if path.suffix == ".py":
        if not path.exists():
            raise FileNotFoundError(f"program not found: {program}")
        return [sys.executable, str(path.resolve())], str(path.resolve().parent)
    return shlex.split(program), None


class LiveEnv:
    """Wrap an env so the world doesn't wait for the agent.

    env: gymnasium Env / VectorEnv, a batched env (ManiSkill style), or a
        pettingzoo ParallelEnv.
    clock: Paused() | Charged(...) | Wall(...) or "paused" | "charged" |
        "charged-cpu" | "charged-tokens" | "wall" | "wall:2".
    hold: what an empty action queue means: "last" (repeat last action),
        "zero" (neutral action), or a function (agent, env_index, last, space).
    horizon_s: episode time limit in env seconds. Default: the env's
        max_episode_steps * dt if known, else 60 s.
    group_agents: one program controls every agent in an env (act(robot=...)),
        instead of one program per agent.
    comms: Comms(...) for messages between programs in the same env.
    llm_token_budget: max output tokens per program through the proxy.
    max_call_wall_s: a program that computes longer than this between two
        calls (real seconds) is stopped.
    """

    def __init__(
        self,
        env: Any,
        clock: Union[str, Clock, None] = "charged",
        hold: HoldRule = "last",
        horizon_s: Optional[float] = None,
        dt: Optional[float] = None,
        seed: Optional[int] = None,
        instruction: str = "",
        group_agents: bool = False,
        comms: Optional[Comms] = None,
        llm_upstreams: Optional[Dict[str, str]] = None,
        llm_token_budget: Optional[int] = None,
        max_call_wall_s: float = 600.0,
        connect_timeout_s: float = 120.0,
        log_path: Optional[str] = None,
        log_ticks: bool = True,
        endpoint: Optional[str] = None,
        verbose: bool = False,
    ):
        self.raw_env = env
        self.env = adapt(env, dt)
        self.dt = self.env.dt
        self.clock = parse_clock(clock)
        self.hold = hold
        self.seed = seed
        self.instruction = instruction
        self.comms = comms or Comms()
        self.llm_upstreams = llm_upstreams
        self.llm_token_budget = llm_token_budget
        self.max_call_wall_s = max_call_wall_s
        self.connect_timeout_s = connect_timeout_s
        self.log_path = log_path
        self.log_ticks = log_ticks
        self.endpoint_req = endpoint
        self.verbose = verbose

        if horizon_s is None:
            spec = getattr(env, "spec", None)
            steps = getattr(spec, "max_episode_steps", None) if spec else None
            horizon_s = steps * self.dt if steps else 60.0
        self.horizon_s = float(horizon_s)

        self.core = WorldCore(
            self.env,
            horizon_s=self.horizon_s,
            hold=hold,
            group_agents=group_agents,
            comms=self.comms,
        )
        self.slots = self.core.slots
        self._procs: Dict[str, _SlotProc] = {}
        self._by_ident: Dict[bytes, Slot] = {}
        self._lock = threading.Lock()
        self.overruns = 0

    @property
    def num_programs(self) -> int:
        return len(self.slots)

    def run(
        self,
        program: Union[str, Sequence[str], None] = None,
        program_env: Optional[Dict[str, str]] = None,
        out_dir: Optional[str] = None,
    ) -> Result:
        """Run one episode per env index."""
        self._setup(out_dir)
        try:
            self._start_programs(program, program_env or {})
            if isinstance(self.clock, Wall):
                self._loop_wall()
            else:
                self._loop_sync()
        finally:
            self._teardown()
        return self._result()

    # Setup & teardown

    def _setup(self, out_dir: Optional[str]) -> None:
        self.out_dir = Path(out_dir or tempfile.mkdtemp(prefix="livegym-"))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.log_path is None:
            self.log_path = str(self.out_dir / "log.jsonl")
        self._log = open(self.log_path, "w")

        self.core.reset(seed=self.seed)
        self._procs = {s.key: _SlotProc() for s in self.slots}
        self._by_ident = {}
        self.overruns = 0

        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.ROUTER)
        self.sock.setsockopt(zmq.LINGER, 0)
        if self.endpoint_req:
            self.sock.bind(self.endpoint_req)
            self.endpoint = self.endpoint_req
        else:
            port = self.sock.bind_to_random_port("tcp://127.0.0.1")
            self.endpoint = f"tcp://127.0.0.1:{port}"

        self.proxy = LLMProxy(self._on_llm_charge, self._llm_allowed, self.llm_upstreams).start()
        self._t_connect = time.monotonic()

        self._event({
            "event": "start",
            "endpoint": self.endpoint,
            "clock": jsonable(dataclasses.asdict(self.clock)),
            "clock_name": self.clock.name,
            "dt": self.dt,
            "horizon_s": self.horizon_s,
            "num_envs": self.env.num_envs,
            "agents": self.env.agents,
            "slots": [s.key for s in self.slots],
            "hold": self.hold if isinstance(self.hold, str) else "custom",
        })
        if self.verbose:
            print(
                f"[livegym] {self.endpoint}  clock={self.clock.name}  dt={self.dt}  slots={len(self.slots)}",
                file=sys.stderr,
            )

    def _start_programs(self, program: Union[str, Sequence[str], None], extra_env: Dict[str, str]) -> None:
        if program is None:
            return
        cmd, cwd = resolve_program(program)
        for s in self.slots:
            env = dict(os.environ, **extra_env)
            env.update(self.proxy.env_for(s.key))
            env.update({"LIVEGYM_ENDPOINT": self.endpoint, "LIVEGYM_SLOT": s.key})
            if self.verbose:
                self._procs[s.key].popen = subprocess.Popen(cmd, cwd=cwd, env=env)
            else:
                with open(self.out_dir / f"{s.key}.log", "w") as out:
                    self._procs[s.key].popen = subprocess.Popen(
                        cmd, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT,
                    )

    def _teardown(self) -> None:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and any(
            p.popen and p.popen.poll() is None for p in self._procs.values()
        ):
            self._recv(0.05)  # keep answering "over" so programs can exit cleanly

        for proc in self._procs.values():
            if proc.popen and proc.popen.poll() is None:
                proc.popen.terminate()
                try:
                    proc.popen.wait(2)
                except subprocess.TimeoutExpired:
                    proc.popen.kill()

        self.proxy.stop()
        self.sock.close(0)
        self.ctx.term()
        self._event({"event": "end", "summary": self._summary()})
        self._log.close()
        try:
            self.env.close()
        except Exception:
            pass

    # Transport & logging helpers

    def _event(self, rec: dict) -> None:
        self._log.write(json.dumps(rec) + "\n")

    def _send(self, slot: Slot, payload: dict) -> None:
        proc = self._procs[slot.key]
        if proc.identity is None:
            return
        payload.setdefault("over", slot.state == "over")
        payload.setdefault("now", slot.clock)
        self.sock.send_multipart([proc.identity, b"", pack(payload)])
        if slot.state != "over":
            slot.state = "running"
            proc.released_wall = time.monotonic()
        slot.pending = None

    def _send_raw(self, ident: bytes, payload: dict) -> None:
        self.sock.send_multipart([ident, b"", pack(payload)])

    def _spec(self, slot: Slot) -> dict:
        return {
            "protocol": PROTOCOL_VERSION,
            "slot": slot.key,
            "name": slot.name,
            "env_index": slot.env,
            "controls": list(slot.agents),
            "peers": [s.name for s in self.slots if s.env == slot.env and s is not slot],
            "dt": self.dt,
            "horizon_s": self.horizon_s,
            "clock": self.clock.name,
            "hold": self.hold if isinstance(self.hold, str) else "custom",
            "instruction": self.instruction,
            "action_space": {a: describe_space(self.env.action_space(a)) for a in slot.agents},
            "observation_space": {a: describe_space(self.env.observation_space(a)) for a in slot.agents},
            "comms": {
                "latency_s": self.comms.latency_s,
                "bandwidth_Bps": self.comms.bandwidth_Bps,
                "loss": self.comms.loss,
            },
        }

    # LLM proxy callbacks (called from proxy worker threads)

    def _on_llm_charge(self, key: str, latency_s: float, tokens: int) -> None:
        slot = self.core.by_key.get(key)
        if slot is None:
            return
        cost = self.clock.llm.charge(latency_s, tokens) if self.clock.llm else 0.0
        proc = self._procs[key]
        with self._lock:
            proc.llm_charge += cost
            proc.llm_wall += latency_s
            slot.stats.llm_calls += 1
            slot.stats.output_tokens += tokens

    def _llm_allowed(self, key: str) -> bool:
        slot = self.core.by_key.get(key)
        if slot is None or slot.state == "over":
            return False
        return self.llm_token_budget is None or slot.stats.output_tokens < self.llm_token_budget

    # Request handling

    def _recv(self, timeout_s: float) -> bool:
        if not self.sock.poll(int(max(0.0, timeout_s) * 1000)):
            return False
        while True:
            try:
                frames = self.sock.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                return True
            ident = frames[0]
            msg = unpack(frames[-1])
            try:
                self._on_request(ident, msg)
            except Exception as exc:
                slot = self._by_ident.get(ident)
                err = {"error": f"{type(exc).__name__}: {exc}"}
                if slot is not None:
                    self._send(slot, err)
                else:
                    self._send_raw(ident, err)

    def _on_request(self, ident: bytes, msg: dict) -> None:
        if msg.get("op") == "hello":
            self._hello(ident, msg)
            return
        slot = self._by_ident.get(ident)
        if slot is None:
            self._send_raw(ident, {"error": "say hello first"})
            return
        if slot.state == "over":
            self._send(slot, {"over": True, "reason": slot.over_reason})
            return

        slot.stats.calls += 1
        if not isinstance(self.clock, Wall):
            self._charge(slot)

        slot.pending = msg
        slot.state = "blocked"
        if isinstance(self.clock, Wall):
            slot.clock = self.core.T * self.dt
            self._serve(slot)

    def _hello(self, ident: bytes, msg: dict) -> None:
        if msg.get("version") != PROTOCOL_VERSION:
            self._send_raw(ident, {"error": f"protocol {msg.get('version')} != runtime {PROTOCOL_VERSION}"})
            return
        key = msg.get("slot")
        slot = self.core.by_key.get(key) if key else next((s for s in self.slots if s.state == "unbound"), None)
        if slot is None or slot.state != "unbound":
            self._send_raw(ident, {"error": f"no free slot ({key!r})"})
            return

        proc = self._procs[slot.key]
        proc.identity = ident
        proc.pid = msg.get("pid")
        self._by_ident[ident] = slot
        try:
            proc.last_cpu = _proc_tree_cpu(psutil.Process(proc.pid)) if proc.pid else 0.0
        except psutil.Error:
            proc.last_cpu = 0.0
        with self._lock:
            proc.llm_charge = 0.0
            proc.llm_wall = 0.0

        slot.state = "running"
        self._event({"event": "hello", "slot": slot.key, "pid": proc.pid})
        self._send(slot, {"spec": self._spec(slot), "env": self.proxy.env_for(slot.key)})

    def _charge(self, slot: Slot) -> None:
        """Measure compute + LLM cost since the last reply and bill `slot`."""
        proc = self._procs[slot.key]
        with self._lock:
            llm = proc.llm_charge
            llm_wall = proc.llm_wall
            proc.llm_charge = 0.0
            proc.llm_wall = 0.0

        compute = 0.0
        mode = getattr(self.clock, "compute", "none")
        if mode == "wall":
            compute = max(0.0, time.monotonic() - proc.released_wall - llm_wall)
        elif mode == "cpu" and proc.pid:
            try:
                cpu = _proc_tree_cpu(psutil.Process(proc.pid))
                compute = max(0.0, cpu - proc.last_cpu)
                proc.last_cpu = cpu
            except psutil.Error:
                pass
        compute *= getattr(self.clock, "compute_scale", 0.0)
        self.core.charge(slot, compute, llm)

    def _serve(self, slot: Slot) -> None:
        msg = slot.pending
        op = msg.get("op")
        T = self.core.T
        t = T * self.dt
        slot.clock = max(slot.clock, t)

        if op == "observe":
            self._send(slot, {"t": t, "tick": T, "obs": self.core.slot_obs(slot)})
        elif op == "act":
            self._send(slot, self.core.queue_action(slot, msg))
        elif op == "wait":
            reply = self.core.enter_wait(slot, msg)
            if reply is not None:
                self._send(slot, reply)
        elif op == "now":
            self._send(slot, {})
        elif op == "describe":
            self._send(slot, {"spec": self._spec(slot)})
        elif op == "send":
            self._send(slot, self.core.schedule_message(slot, msg))
        elif op == "recv":
            self._send(slot, self.core.recv_messages(slot))
        elif op == "finish":
            self._finish_slot(slot, "finished: " + str(msg.get("reason", "")))
        else:
            self._send(slot, {"error": f"unknown op {op!r}"})

    # Lifecycle & stepping notifications

    def _notify_ended_slot(self, slot: Slot, needs_reply: bool) -> None:
        self._event({"event": "slot_over", "slot": slot.key, "reason": slot.over_reason, "t": self.core.T * self.dt})
        if needs_reply:
            self._send(slot, {"over": True, "reason": slot.over_reason})
        proc = self._procs[slot.key]
        if proc.popen is not None and slot.over_reason.startswith("timeout"):
            proc.popen.kill()

    def _notify_ended_env(self, e: int) -> None:
        self._event({
            "event": "env_over",
            "env": e,
            "reason": self.core.env_reason[e],
            "t": self.core.T * self.dt,
            "return": self.core.returns[e].tolist(),
            "info": jsonable(self.core.env_final_info[e]),
        })

    def _finish_slot(self, slot: Slot, reason: str) -> None:
        ended = self.core.end_slot(slot, reason)
        if ended is not None:
            self._notify_ended_slot(*ended)
        env_closed, more_slots = self.core.check_env_end(slot.env)
        for s, needs_reply in more_slots:
            self._notify_ended_slot(s, needs_reply)
        if env_closed:
            self._notify_ended_env(slot.env)

    def _step(self) -> None:
        events = self.core.step()
        if self.log_ticks:
            n = self.env.num_envs
            agents = self.env.agents
            self._event({
                "tick": events.tick,
                "src": "".join(events.sources[(e, a)] for e in range(n) for a in agents),
                "r": [round(float(events.rewards[a][e]), 6) for e in range(n) for a in agents],
            })
        for slot, needs_reply in events.ended_slots:
            self._notify_ended_slot(slot, needs_reply)
        for e in events.ended_envs:
            self._notify_ended_env(e)

    def _check_programs(self) -> None:
        now = time.monotonic()
        for slot in self.slots:
            if slot.state == "over":
                continue
            proc = self._procs[slot.key]
            if slot.state == "unbound":
                timed_out = now - self._t_connect > self.connect_timeout_s
                exited = proc.popen is not None and proc.popen.poll() is not None
                if timed_out or exited:
                    self._finish_slot(slot, "never_connected")
                continue

            dead = (
                (proc.popen is not None and proc.popen.poll() is not None)
                or (proc.popen is None and proc.pid and not psutil.pid_exists(proc.pid))
            )
            if dead:
                self._finish_slot(slot, "exited")
            elif slot.state == "running" and now - proc.released_wall > self.max_call_wall_s:
                self._finish_slot(slot, "timeout: computed too long between calls")

    # Main loops

    def _serve_ready(self) -> bool:
        ready = self.core.ready_blocked_slots()
        for slot in ready:
            self._serve(slot)
        return bool(ready)

    def _wake_waiters(self) -> bool:
        woken = self.core.wake_waiters()
        for slot in woken:
            self._send(slot, {})
        return bool(woken)

    def _loop_sync(self) -> None:
        last_check = 0.0
        while not self.core.all_over():
            if any(s.state in ("unbound", "running") for s in self.slots):
                self._recv(0.02)
                if time.monotonic() - last_check > 0.1:
                    self._check_programs()
                    last_check = time.monotonic()
                continue
            if self._serve_ready() or self._wake_waiters():
                continue
            self._step()

    def _loop_wall(self) -> None:
        while any(s.state == "unbound" for s in self.slots):
            self._recv(0.02)
            self._check_programs()
        period = self.dt * self.clock.slowdown
        next_t = time.monotonic() + period
        while not self.core.all_over():
            self._recv(next_t - time.monotonic())
            self._check_programs()
            if time.monotonic() >= next_t:
                self._step()
                self._wake_waiters()
                next_t += period
                if time.monotonic() > next_t:
                    self.overruns += 1
                    next_t = time.monotonic() + period

    # Results

    def _episodes(self) -> List[dict]:
        episodes = []
        for e in range(self.env.num_envs):
            info = self.core.env_final_info[e] or {}
            succ = info.get("success", info.get("is_success"))
            end_tick = self.core.env_end_tick[e]
            episodes.append({
                "env": e,
                "reason": self.core.env_reason[e],
                "t_end": None if end_tick is None else end_tick * self.dt,
                "return": {a: float(self.core.returns[e, i]) for i, a in enumerate(self.env.agents)},
                "success": None if succ is None else bool(np.asarray(succ).reshape(-1)[0]),
            })
        return episodes

    def _slot_rows(self) -> List[dict]:
        return [{"slot": s.key, "reason": s.over_reason, **s.stats.__dict__} for s in self.slots]

    def _summary(self) -> dict:
        eps = self._episodes()
        rows = self._slot_rows()
        succ = [e["success"] for e in eps if e["success"] is not None]
        prog = sum(r["program_ticks"] for r in rows)
        held = sum(r["held_ticks"] for r in rows)
        return {
            "clock": self.clock.name,
            "episodes": len(eps),
            "success_rate": float(np.mean(succ)) if succ else None,
            "mean_return": float(np.mean([sum(e["return"].values()) for e in eps])),
            "mean_time_s": float(np.mean([e["t_end"] or 0.0 for e in eps])),
            "held_fraction": held / max(1, prog + held),
            "compute_s": sum(r["compute_s"] for r in rows),
            "llm_s": sum(r["llm_s"] for r in rows),
            "output_tokens": sum(r["output_tokens"] for r in rows),
            "dropped_ticks": sum(r["dropped_rows"] for r in rows),
            "wall_overruns": self.overruns,
        }

    def _result(self) -> Result:
        return Result(self._episodes(), self._slot_rows(), self._summary(), self.log_path)


def wrap(env: Any, **kwargs: Any) -> LiveEnv:
    """livegym.wrap(env, clock="charged", hold="last", ...) -> LiveEnv"""
    return LiveEnv(env, **kwargs)


def score(result: Result) -> dict:
    return result.summary
