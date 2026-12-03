"""A classic Gym-style policy, run as a livegym program."""
import time, os
import livegym

def policy(obs):
    # simple stabilizer: push toward the side the pole is falling
    x, xd, th, thd = obs
    return int(th + 0.5 * thd > 0)

rt = livegym.connect()
think = float(os.environ.get("THINK_S", "0"))   # simulate a slow brain
while not rt.over:
    obs = rt.observe()
    if rt.over: break
    if think: time.sleep(think)
    rt.act(policy(obs.data))
    rt.wait(new_obs=True)
