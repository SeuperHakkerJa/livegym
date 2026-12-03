"""livegym: wrap any Gym env so the world doesn't wait for your agent.

Harness side:
    env = livegym.wrap(gym.make("CartPole-v1"), clock="charged")
    result = env.run("./my_program")

Program side:
    rt = livegym.connect()
    while not rt.over:
        rt.act(plan(rt.observe().data))
        rt.wait(new_obs=True)
"""

PROTOCOL_VERSION = 1
__version__ = "0.1.1"

from .clocks import Charged, Measured, Paused, TokenRate, Wall, parse_clock  # noqa: E402
from .runtime import Comms, LiveEnv, Result, score, wrap  # noqa: E402
from .client import Ack, LivegymError, Message, Observation, RobotTerminal, connect  # noqa: E402

__all__ = [
    "wrap", "connect", "score", "LiveEnv", "RobotTerminal", "Result", "Comms",
    "Paused", "Charged", "Wall", "Measured", "TokenRate", "parse_clock",
    "Observation", "Ack", "Message", "LivegymError", "PROTOCOL_VERSION",
]
