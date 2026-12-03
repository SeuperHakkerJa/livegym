"""Command-line interface for livegym.

    livegym run     --env CartPole-v1 --program ./prog --clock charged [-n 8]
    livegym serve   --env CartPole-v1 --clock paused        # attach programs manually
    livegym report  runs/x/log.jsonl                        # summary + ASCII timeline
    livegym harbor init my-task --env CartPole-v1           # scaffold Harbor task

Supported env ids:
    CartPole-v1                       gymnasium.make (vectorized with -n)
    maniskill:PickCube-v1             ManiSkill, batched with -n
    pettingzoo:mpe.simple_spread_v3   PettingZoo parallel_env
    py:my_pkg.envs:make_env           custom Python factory
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from .clocks import parse_clock
from .runtime import Comms, LiveEnv


def make_env(
    env_id: str,
    num_envs: int = 1,
    vector: str = "sync",
    kwargs: Optional[Dict[str, Any]] = None,
) -> Any:
    kwargs = dict(kwargs or {})
    kind, _, rest = env_id.partition(":")
    if not rest:
        kind = "gym"
        rest = env_id

    if kind == "gym":
        import gymnasium as gym
        if num_envs > 1:
            mode = "async" if vector == "async" else "sync"
            return gym.make_vec(rest, num_envs=num_envs, vectorization_mode=mode, **kwargs)
        return gym.make(rest, **kwargs)

    if kind == "maniskill":
        import gymnasium as gym
        importlib.import_module("mani_skill.envs")
        return gym.make(rest, num_envs=num_envs, **kwargs)

    if kind == "pettingzoo":
        mod = importlib.import_module(f"pettingzoo.{rest}")
        return mod.parallel_env(**kwargs)

    if kind == "py":
        mod_name, _, fn = rest.partition(":")
        factory = getattr(importlib.import_module(mod_name), fn or "make_env")
        return factory(num_envs=num_envs, **kwargs) if num_envs > 1 else factory(**kwargs)

    raise SystemExit(f"unknown env kind {kind!r} in {env_id!r}")


def _add_env_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--env", required=True, help="env id (see livegym --help)")
    parser.add_argument("-n", "--num-envs", type=int, default=1, help="parallel envs (one program each)")
    parser.add_argument("--vector", choices=["sync", "async"], default="sync", help="gymnasium vectorization")
    parser.add_argument("--env-kwargs", default="{}", help="JSON kwargs for the env factory")
    parser.add_argument(
        "--clock",
        default="charged",
        help="paused | charged | charged-cpu | charged-tokens | wall | wall:<slowdown>",
    )
    parser.add_argument("--hold", default="last", choices=["last", "zero"], help="action when queue is empty")
    parser.add_argument("--horizon", type=float, default=None, help="episode limit in env seconds")
    parser.add_argument("--dt", type=float, default=None, help="override the env's control period")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--instruction", default="", help="task text shown to programs in rt.spec")
    parser.add_argument("--group-agents", action="store_true", help="one program per env controls all agents")
    parser.add_argument("--latency", type=float, default=0.0, help="message latency between programs (s)")
    parser.add_argument("--bandwidth", type=float, default=None, help="message bandwidth (bytes/s)")
    parser.add_argument("--loss", type=float, default=0.0, help="message loss probability")
    parser.add_argument(
        "--llm-upstream",
        action="append",
        default=[],
        metavar="NAME=URL",
        help="extra proxy upstream, e.g. local=http://localhost:8000",
    )
    parser.add_argument("--token-budget", type=int, default=None, help="max LLM output tokens per program")
    parser.add_argument("--max-call", type=float, default=600.0, help="max real seconds between two calls")
    parser.add_argument("--out", default=None, help="output folder (log.jsonl, program logs, result.json)")
    parser.add_argument("-v", "--verbose", action="store_true", help="show program output")


def _build_live_env(args: argparse.Namespace, endpoint: Optional[str] = None) -> LiveEnv:
    env = make_env(args.env, args.num_envs, args.vector, json.loads(args.env_kwargs))
    upstreams = dict(u.split("=", 1) for u in args.llm_upstream)
    return LiveEnv(
        env,
        clock=parse_clock(args.clock),
        hold=args.hold,
        horizon_s=args.horizon,
        dt=args.dt,
        seed=args.seed,
        instruction=args.instruction,
        group_agents=args.group_agents,
        comms=Comms(args.latency, args.bandwidth, args.loss),
        llm_upstreams=upstreams or None,
        llm_token_budget=args.token_budget,
        max_call_wall_s=args.max_call,
        endpoint=endpoint,
        connect_timeout_s=getattr(args, "connect_timeout", 120.0),
        verbose=args.verbose,
    )


def cmd_run(args: argparse.Namespace) -> None:
    live = _build_live_env(args)
    res = live.run(args.program, out_dir=args.out)
    full = {"summary": res.summary, "episodes": res.episodes, "slots": res.slots, "log": res.log_path}
    if args.out:
        Path(args.out, "result.json").write_text(json.dumps(full, indent=2))
    print(json.dumps(full if args.full else res.summary, indent=2))


def cmd_serve(args: argparse.Namespace) -> None:
    args.connect_timeout = args.wait
    live = _build_live_env(args, endpoint=args.endpoint)
    slot_names = ", ".join(s.key for s in live.slots)
    print(
        f"livegym: waiting for {live.num_programs} program(s)\n"
        f"  export LIVEGYM_ENDPOINT={args.endpoint}\n"
        f"  slots: {slot_names}",
        file=sys.stderr,
    )
    res = live.run(None, out_dir=args.out)
    print(json.dumps(res.summary, indent=2))


def _shade_bin(chars: list) -> str:
    if not chars or all(c == " " for c in chars):
        return " "
    acting = chars.count("p")
    held = chars.count("h")
    frac = acting / max(1, acting + held)
    if frac >= 0.75:
        return "#"
    if frac >= 0.25:
        return "+"
    return "."


def cmd_report(args: argparse.Namespace) -> None:
    start = None
    ticks = []
    events = []
    summary = None

    with open(args.log) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("event") == "start":
                start = rec
            elif rec.get("event") == "end":
                summary = rec["summary"]
            elif "event" in rec:
                events.append(rec)
            else:
                ticks.append(rec)

    if start is None:
        raise SystemExit("not a livegym log")

    width = args.width
    cols = [(e, ag) for e in range(start["num_envs"]) for ag in start["agents"]]
    print(f"clock={start['clock_name']}  dt={start['dt']}  horizon={start['horizon_s']}s  ticks={len(ticks)}")
    print("timeline  (# program acting, + mixed, . robot coasting on held actions)")

    for j, (e, ag) in enumerate(cols[: args.max_rows]):
        chars = [t["src"][j] if j < len(t["src"]) else " " for t in ticks]
        end = next((ev["t"] for ev in events if ev.get("event") == "env_over" and ev["env"] == e), None)
        if end is not None:
            last = int(round(end / start["dt"]))
            chars = [c if i < last else " " for i, c in enumerate(chars)]
        bins = [chars[i * len(chars) // width : (i + 1) * len(chars) // width] for i in range(width)] if chars else []
        bar = "".join(_shade_bin(b) for b in bins)
        print(f"  e{e}.{ag:<10} |{bar}|")

    for ev in events:
        if ev.get("event") == "env_over":
            print(f"  env {ev['env']}: {ev['reason']} at t={ev['t']:.2f}s  return={ev['return']}")
    if summary:
        print(json.dumps(summary, indent=2))


def cmd_harbor_init(args: argparse.Namespace) -> None:
    src = Path(__file__).parent / "harbor_template"
    dst = Path(args.dir)
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} exists and is not empty")
    shutil.copytree(src, dst, dirs_exist_ok=True)

    env_args = f"--num-envs {args.num_envs} " if args.num_envs > 1 else ""
    if args.env_kwargs != "{}":
        env_args += f"--env-kwargs '{args.env_kwargs}' "

    substitutions = {
        "{{task_name}}": args.name or dst.name,
        "{{env_id}}": args.env,
        "{{clock}}": args.clock,
        "{{seed}}": str(args.seed),
        "{{instruction}}": args.instruction or f"Control the robot in `{args.env}` to complete its task.",
        "{{extra_pip}}": " ".join(args.pip),
        "{{env_args}}": env_args,
    }
    for path in dst.rglob("*"):
        if path.is_file():
            text = path.read_text()
            for placeholder, value in substitutions.items():
                text = text.replace(placeholder, value)
            path.write_text(text)

    print(f"Harbor task written to {dst}/  (check environment/Dockerfile installs what {args.env} needs)")


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="livegym",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="run a program against a live env")
    _add_env_args(run_p)
    run_p.add_argument("--program", required=True, help="folder with `run`/main.py, a .py file, or a command")
    run_p.add_argument("--full", action="store_true", help="print per-episode and per-program results too")
    run_p.set_defaults(fn=cmd_run)

    serve_p = sub.add_parser("serve", help="start a live env and wait for programs to connect")
    _add_env_args(serve_p)
    serve_p.add_argument("--endpoint", default="tcp://127.0.0.1:5555")
    serve_p.add_argument("--wait", type=float, default=3600.0, help="seconds to wait for programs to connect")
    serve_p.set_defaults(fn=cmd_serve)

    report_p = sub.add_parser("report", help="summarize a log.jsonl")
    report_p.add_argument("log")
    report_p.add_argument("--width", type=int, default=60)
    report_p.add_argument("--max-rows", type=int, default=16)
    report_p.set_defaults(fn=cmd_report)

    harbor_p = sub.add_parser("harbor", help="Harbor integration")
    harbor_sub = harbor_p.add_subparsers(dest="hcmd", required=True)
    init_p = harbor_sub.add_parser("init", help="write a Harbor task folder")
    init_p.add_argument("dir")
    init_p.add_argument("--env", required=True)
    init_p.add_argument("--name", default=None)
    init_p.add_argument("--clock", default="charged")
    init_p.add_argument("--seed", type=int, default=0)
    init_p.add_argument("-n", "--num-envs", type=int, default=1)
    init_p.add_argument("--env-kwargs", default="{}")
    init_p.add_argument("--instruction", default="")
    init_p.add_argument("--pip", action="append", default=[], help="extra pip packages for the image")
    init_p.set_defaults(fn=cmd_harbor_init)

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
