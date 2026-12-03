"""Environment adapters unifying single, vector, GPU-batched, and multi-agent envs.

Every adapter exposes the same interface:
    num_envs, agents, dt
    action_space(agent), observation_space(agent)  # unbatched per-agent spaces
    reset(seed) -> {agent: batched_obs}
    step(actions) -> StepOut                       # actions: {agent: batched}
    close()

Single-agent envs use agent id "agent". Observations always have a leading
`num_envs` axis, even when `num_envs == 1`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.vector.utils import concatenate, create_empty_array

from .codec import index_batch, to_numpy

SINGLE = "agent"


@dataclass
class StepOut:
    obs: Dict[str, Any]                 # agent -> batched obs
    reward: Dict[str, np.ndarray]       # agent -> (num_envs,)
    agent_done: Dict[str, np.ndarray]   # agent -> (num_envs,) bool
    env_done: np.ndarray                # (num_envs,) bool
    info: List[Dict[str, Any]]          # per-env info dicts


def neutral_action(space: spaces.Space) -> Any:
    """Return a neutral ('do nothing') action valid for `space`."""
    if isinstance(space, spaces.Box):
        zeros = np.zeros(space.shape, dtype=space.dtype)
        return np.clip(zeros, space.low, space.high).astype(space.dtype)
    if isinstance(space, spaces.Discrete):
        return int(space.start)
    if isinstance(space, spaces.MultiDiscrete):
        if hasattr(space, "start"):
            return np.array(space.start, dtype=space.dtype).copy()
        return np.zeros(space.shape, dtype=space.dtype)
    if isinstance(space, spaces.MultiBinary):
        return np.zeros(space.shape, dtype=space.dtype)
    if isinstance(space, spaces.Dict):
        return {k: neutral_action(s) for k, s in space.spaces.items()}
    if isinstance(space, spaces.Tuple):
        return tuple(neutral_action(s) for s in space.spaces)
    return space.sample()


def coerce_action(space: spaces.Space, action: Any) -> Any:
    """Validate shape/dtype for one action from the wire and clip Box actions."""
    if isinstance(space, spaces.Box):
        arr = np.asarray(action, dtype=space.dtype)
        if arr.size != int(np.prod(space.shape)):
            raise ValueError(f"action has {arr.size} values, space {space} needs shape {space.shape}")
        arr = arr.reshape(space.shape)
        return np.clip(arr, space.low, space.high).astype(space.dtype)
    if isinstance(space, spaces.Discrete):
        val = int(np.asarray(action).reshape(-1)[0])
        if not space.contains(val):
            raise ValueError(f"action {val} not in {space}")
        return val
    if isinstance(space, (spaces.MultiDiscrete, spaces.MultiBinary)):
        arr = np.asarray(action, dtype=space.dtype).reshape(space.shape)
        if not space.contains(arr):
            raise ValueError(f"action {arr} not in {space}")
        return arr
    if isinstance(space, spaces.Dict):
        return {k: coerce_action(s, action[k]) for k, s in space.spaces.items()}
    if isinstance(space, spaces.Tuple):
        return tuple(coerce_action(s, v) for s, v in zip(space.spaces, action))
    return action


def stack_actions(space: spaces.Space, items: List[Any]) -> Any:
    out = create_empty_array(space, n=len(items))
    return concatenate(space, items, out)


def add_batch_axis(x: Any) -> Any:
    x = to_numpy(x)
    if isinstance(x, dict):
        return {k: add_batch_axis(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(add_batch_axis(v) for v in x)
    return np.asarray(x)[None]


def split_vector_info(info: Dict[str, Any], n: int) -> List[Dict[str, Any]]:
    """Convert Gymnasium vector info (`{key: array, _key: mask}`) into per-env dicts."""
    out: List[Dict[str, Any]] = [{} for _ in range(n)]
    for k, v in (info or {}).items():
        if k.startswith("_"):
            continue
        v = to_numpy(v)
        mask = to_numpy(info.get("_" + k, None))
        if isinstance(v, dict):
            sub = split_vector_info(v, n)
            for i in range(n):
                if sub[i]:
                    out[i][k] = sub[i]
            continue
        try:
            arr = np.asarray(v)
            if arr.ndim >= 1 and arr.shape[0] == n:
                for i in range(n):
                    if mask is None or bool(np.asarray(mask)[i]):
                        out[i][k] = arr[i]
                continue
        except Exception:
            pass
        for i in range(n):
            out[i][k] = v
    return out


def detect_dt(env: Any, default: Optional[float]) -> float:
    """Infer an env's control period (seconds), falling back to 0.05 s with a warning."""
    if default is not None:
        return float(default)
    unwrapped = getattr(env, "unwrapped", env)
    for attr in ("dt", "control_timestep"):
        val = getattr(unwrapped, attr, None)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    freq = getattr(unwrapped, "control_freq", None)  # ManiSkill
    if isinstance(freq, (int, float)) and freq > 0:
        return 1.0 / float(freq)
    meta = getattr(env, "metadata", None) or {}
    fps = meta.get("render_fps")
    if isinstance(fps, (int, float)) and fps > 0:
        return 1.0 / float(fps)
    warnings.warn("livegym: could not detect the env's control period; using dt=0.05 s. Pass dt=... to wrap().")
    return 0.05


class GymSingle:
    """Adapter for a plain single-agent `gymnasium.Env`."""

    def __init__(self, env: gym.Env, dt: Optional[float] = None):
        self.env = env
        self.num_envs = 1
        self.agents = [SINGLE]
        self.dt = detect_dt(env, dt)

    def action_space(self, agent: str) -> spaces.Space:
        return self.env.action_space

    def observation_space(self, agent: str) -> spaces.Space:
        return self.env.observation_space

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        obs, _ = self.env.reset(seed=seed)
        return {SINGLE: add_batch_axis(obs)}

    def step(self, actions: Dict[str, Any]) -> StepOut:
        action = index_batch(actions[SINGLE], 0)
        obs, reward, term, trunc, info = self.env.step(action)
        done = np.array([bool(term) or bool(trunc)])
        return StepOut(
            obs={SINGLE: add_batch_axis(obs)},
            reward={SINGLE: np.array([float(reward)])},
            agent_done={SINGLE: done},
            env_done=done,
            info=[dict(to_numpy(info) or {}, terminated=bool(term), truncated=bool(trunc))],
        )

    def close(self) -> None:
        self.env.close()


class GymVector:
    """Adapter for `gymnasium.vector.VectorEnv` (SyncVectorEnv, AsyncVectorEnv, etc.)."""

    def __init__(self, env: gym.vector.VectorEnv, dt: Optional[float] = None):
        self.env = env
        self.num_envs = int(env.num_envs)
        self.agents = [SINGLE]
        self.dt = detect_dt(env, dt)

    def action_space(self, agent: str) -> spaces.Space:
        return self.env.single_action_space

    def observation_space(self, agent: str) -> spaces.Space:
        return self.env.single_observation_space

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        obs, _ = self.env.reset(seed=seed)
        return {SINGLE: to_numpy(obs)}

    def step(self, actions: Dict[str, Any]) -> StepOut:
        obs, reward, term, trunc, info = self.env.step(actions[SINGLE])
        term_arr = np.asarray(to_numpy(term), bool)
        trunc_arr = np.asarray(to_numpy(trunc), bool)
        done = term_arr | trunc_arr

        infos = split_vector_info(info, self.num_envs)
        for i in range(self.num_envs):
            infos[i]["terminated"] = bool(term_arr[i])
            infos[i]["truncated"] = bool(trunc_arr[i])

        return StepOut(
            obs={SINGLE: to_numpy(obs)},
            reward={SINGLE: np.asarray(to_numpy(reward), float).reshape(self.num_envs)},
            agent_done={SINGLE: done},
            env_done=done,
            info=infos,
        )

    def close(self) -> None:
        self.env.close()


class GymBatched(GymVector):
    """Adapter for internally batched `gym.Env` implementations (ManiSkill, Isaac Lab)."""

    def __init__(self, env: gym.Env, dt: Optional[float] = None):
        self.env = env
        self.num_envs = int(getattr(env.unwrapped, "num_envs"))
        self.agents = [SINGLE]
        self.dt = detect_dt(env, dt)

    def action_space(self, agent: str) -> spaces.Space:
        space = (
            getattr(self.env, "single_action_space", None)
            or getattr(self.env.unwrapped, "single_action_space", None)
        )
        if space is not None:
            return space
        batched = self.env.action_space
        if isinstance(batched, spaces.Box) and batched.shape and batched.shape[0] == self.num_envs:
            return spaces.Box(low=batched.low[0], high=batched.high[0], dtype=batched.dtype)
        return batched

    def observation_space(self, agent: str) -> spaces.Space:
        space = (
            getattr(self.env, "single_observation_space", None)
            or getattr(self.env.unwrapped, "single_observation_space", None)
        )
        return space if space is not None else self.env.observation_space


class PettingZooParallel:
    """Adapter for PettingZoo `ParallelEnv` multi-agent environments."""

    def __init__(self, env: Any, dt: Optional[float] = None):
        self.env = env
        self.num_envs = 1
        self.agents = list(env.possible_agents)
        self.dt = detect_dt(env, dt)
        self._live: set = set()
        self._last_obs: Dict[str, Any] = {}

    def action_space(self, agent: str) -> spaces.Space:
        return self.env.action_space(agent)

    def observation_space(self, agent: str) -> spaces.Space:
        return self.env.observation_space(agent)

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        obs, _ = self.env.reset(seed=seed)
        self._live = set(self.env.agents)
        self._last_obs = {a: add_batch_axis(obs[a]) for a in obs}
        return dict(self._last_obs)

    def step(self, actions: Dict[str, Any]) -> StepOut:
        acts = {a: index_batch(actions[a], 0) for a in self.env.agents}
        obs, rew, term, trunc, info = self.env.step(acts)
        for a in obs:
            self._last_obs[a] = add_batch_axis(obs[a])

        agent_done: Dict[str, np.ndarray] = {}
        for a in self.agents:
            gone = bool(term.get(a, False)) or bool(trunc.get(a, False)) or a not in self.env.agents
            agent_done[a] = np.array([gone or a not in self._live])

        self._live = set(self.env.agents)
        env_done = np.array([len(self.env.agents) == 0])
        return StepOut(
            obs=dict(self._last_obs),
            reward={a: np.array([float(rew.get(a, 0.0))]) for a in self.agents},
            agent_done=agent_done,
            env_done=env_done,
            info=[{"agents": {a: to_numpy(info.get(a, {})) for a in self.agents}}],
        )

    def close(self) -> None:
        self.env.close()


def adapt(env: Any, dt: Optional[float] = None) -> Any:
    """Wrap `env` in the matching livegym adapter."""
    if isinstance(env, (GymSingle, GymVector, PettingZooParallel)):
        return env
    if isinstance(env, gym.vector.VectorEnv):
        return GymVector(env, dt)
    if hasattr(env, "possible_agents") and callable(getattr(env, "action_space", None)):
        return PettingZooParallel(env, dt)
    if isinstance(env, gym.Env):
        n = getattr(env.unwrapped, "num_envs", 1)
        if isinstance(n, int) and n > 1:
            return GymBatched(env, dt)
        return GymSingle(env, dt)
    raise TypeError(f"livegym does not know how to wrap {type(env)!r}")
