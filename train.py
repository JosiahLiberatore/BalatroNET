"""A2C + GAE on full Balatro runs, with an adaptive blind-target curriculum.

    python train.py                  resume from runs/ckpt_run.pkl if it exists
    python train.py fresh            start a new run
    python train.py --curriculum     use the target-scale curriculum (off by default)
    python train.py --steps 100000   number of updates (default 20000)
    python train.py --move-alpha 0.5 --move-beta 1.0   the MOVE streak penalty
    python train.py --grad-chunks 8  split the grad pass (GPU memory only)
    python train.py --deck plasma --stake gold   the deck and the stake of every run
                                     (default Red Deck, White Stake; one run per deck)
    python train.py --stakes white:0.3,red:0.7   a mix of stakes (see STAKES below)
    python train.py --entropy 0.02   the entropy bonus (default 0.01)
    python train.py --gpus 2         the number of GPUs (default: all; see MULTI-GPU below)
    python train.py --envs 2048      the number of envs, the sum over all GPUs (default 1024)

EPISODE  = one full run (8 antes, the shop included). Envs AUTO-RESET: each
           update steps every env T more steps and a finished run restarts at
           once, so no scan step is wasted on a padded tail.
REWARD   = two streams, each with its own value head (agent.N_VALUES):
           WIN    BLIND_REWARD for a cleared blind that is further in the run than each
                  blind cleared before (position 1 = ante 1 Small .. 24 = ante 8 Boss), so
                  an ante that comes back (Hieroglyph, Petroglyph) pays nothing a second
                  time and a skipped blind pays nothing; + WIN_BONUS for the run's win
                  (the ante 8 boss gives both). A won run gives at most 24 x BLIND_REWARD
                  + WIN_BONUS.
           MONEY  cashout $ per cleared blind (env_step's contract), plus the MOVE
                  streak penalty (see MOVE_ALPHA); x REWARD_SCALE for the learner only.
           The logged $/run is the env's cashout alone.
           --blind-reward / --win-bonus set the win stream; --win-weight / --money-weight
           set how much each stream's advantage moves the policy (default 1 and 0.25).
           The money-only reward of the runs before 2026-11-20: --win-weight 0 --money-weight 1.
ADVANTAGE= GAE(gamma, lambda) per stream on its value head; bootstrap from the value of
           the carried state at the end of the segment, cut at run ends. Each stream's
           advantage is normalized over the batch on its own, then the policy gets
           WIN_WEIGHT x win + MONEY_WEIGHT x money.
STAKES   = the stake curriculum, by hand. --stakes gives each stake a weight; a new run
           takes its stake at random with these weights (the obs has the stake). A resume
           with no --stake / --stakes keeps the checkpoint's mix; with one it changes the
           mix (a promotion), on the same weights. --entropy is free on a resume too (a
           higher bonus for a time after a promotion). The start prints both; the log
           line ends with the win rate of each stake in the mix (win_rate_<stake> in
           tensorboard).
MULTI-GPU: with 2 or more GPUs each GPU steps N_ENVS / GPUs envs and gives the grad of its
           part of the batch; the mean of these grads is the full-batch grad, and one Adam
           step uses it. The advantage normalization uses the statistics of the full batch.
           One GPU uses train_step, with no change. A checkpoint has no GPU count: a resume
           can use a different one.
CURRICULUM: OFF by default: target_scale stays 1.0, the real game.
           With --curriculum, target_scale multiplies every blind target
           (env.blind_target), starting at SCALE_START. The clear rate (blinds
           cleared / blinds ended) moves it: above CLEAR_HI the scale rises,
           below CLEAR_LO it falls. New runs read the current scale at reset.
"""

import datetime
import os
import pickle
import sys

import jax
import jax.numpy as jnp

from env import (reset, env_step, tree_where, STAGE_LOST, STAGE_WON, STAGE_SHOP, STAGE_SELECT,
                 STAGE_CASHOUT)
from agent import (init_params, act, masked_logits, log_prob_entropy, is_move, OBS_DIM,
                   A_PLAY, A_BUY, A_SELL, A_MOVE_JOKER, A_REROLL, A_OPEN, A_USE, A_SELL_CONS,
                   A_PICK, A_SKIP, A_REDEEM, N_ACTIONS, V_WIN, V_MONEY)
from items import BACK_NAMES, STAKE_NAMES, N_BACKS, N_STAKES, B_RED

# --- config -----------------------------------------------------------------------
N_ENVS        = 1024        # the sum over all GPUs (--envs)
T             = 64          # env steps per env per update
GAMMA         = 0.995
LAMBDA        = 0.95
LEARNT_RATE   = 3e-4
B1_RATE       = 0.9
B2_RATE       = 0.999
VF_COEF       = 0.5
ENTROPY_BETA  = 0.01
MAX_GRAD_NORM = 0.5
REWARD_SCALE  = 0.1         # cashout $ -> value-head units

# The win stream (learner only; --blind-reward, --win-bonus) and the weight of each
# stream's normalized advantage in the policy gradient (--win-weight, --money-weight).
BLIND_REWARD  = 1.0         # a cleared blind further in the run than each one before
WIN_BONUS     = 10.0        # the run's win, on top of the last blind's BLIND_REWARD
WIN_WEIGHT    = 1.0
MONEY_WEIGHT  = 0.25

# MOVE streak penalty (learner reward only; the env's money never changes):
# the k-th MOVE in a row gets -MOVE_BETA * (1 - MOVE_ALPHA ** (k - 1)) $.
# k = 1 is free, then -0.50, -0.75, -0.88, ... -> -MOVE_BETA. Any non-MOVE
# action sets k back to 0. Set from --move-alpha / --move-beta.
MOVE_ALPHA    = 0.5
MOVE_BETA     = 1.0         # $ per move at full strength

SCALE_START   = 0.02        # ante-1 small blind = 6 chips: one card clears it
SCALE_MAX     = 1.0
SCALE_UP      = 1.10
SCALE_DOWN    = 1 / 1.05
CLEAR_HI      = 0.92        # EMA clear rate above this -> harder
CLEAR_LO      = 0.80        # below this -> easier
CLEAR_EMA     = 0.95
SCALE_COOLDOWN = 25         # updates between two scale changes

DECK, HAND = 52, 8
BACK          = B_RED       # the deck of every run (items.BACK_NAMES; --deck); not in the obs
STAKE         = 1           # the highest stake of the mix: 1 White .. 8 Gold (items.STAKE_NAMES)
STAKE_P       = (1.0,) + (0.0,) * (N_STAKES - 1)   # the weight of each stake, sum 1 (--stake / --stakes)


def stake_name(k):
    return STAKE_NAMES[k - 1].split()[0].lower()


def new_run(key, scale):
    """A new run at a stake drawn with the weights STAKE_P."""
    logits = jnp.log(jnp.array(STAKE_P, jnp.float32))
    stake = 1 + jax.random.categorical(jax.random.fold_in(key, 7), logits)
    return reset(key, DECK, HAND, scale, stake=stake, back=BACK)


def parse_deck(name):
    """'plasma' / 'Plasma Deck' / '13' -> the back index."""
    names = [n.lower().removesuffix(" deck") for n in BACK_NAMES]
    s = name.strip().lower().removesuffix(" deck").removesuffix("deck").strip()
    if s.isdigit() and int(s) < N_BACKS:
        return int(s)
    if s not in names:
        raise ValueError(f"unknown deck {name!r}; one of: {', '.join(names)}")
    return names.index(s)


def parse_stake(name):
    """'gold' / 'Gold Stake' / '8' -> the stake 1 .. 8."""
    names = [n.lower().removesuffix(" stake") for n in STAKE_NAMES]
    s = name.strip().lower().removesuffix(" stake").removesuffix("stake").strip()
    if s.isdigit() and 1 <= int(s) <= N_STAKES:
        return int(s)
    if s not in names:
        raise ValueError(f"unknown stake {name!r}; one of: {', '.join(names)} or 1 .. {N_STAKES}")
    return names.index(s) + 1


def parse_stakes(text):
    """'white:0.3,red:0.7' (or 'red') -> the N_STAKES weights, normalized to sum 1."""
    w = [0.0] * N_STAKES
    for part in text.split(","):
        name, _, x = part.partition(":")
        x = float(x) if x else 1.0
        if x < 0:
            raise ValueError(f"negative weight in --stakes: {part!r}")
        w[parse_stake(name) - 1] += x
    if sum(w) <= 0:
        raise ValueError("--stakes: all weights are 0")
    return tuple(x / sum(w) for x in w)


def stakes_text(p):
    return ", ".join(f"{stake_name(k + 1)} {x:.0%}" for k, x in enumerate(p) if x > 0)


# --- rollout ----------------------------------------------------------------------
def init_carry(key, scale, n=None):
    """env states + per-env running run stats, all leading axis n (default N_ENVS)."""
    n = N_ENVS if n is None else n
    keys = jax.random.split(key, n)
    states = jax.vmap(lambda k: new_run(k, scale))(keys)
    zeros = jnp.zeros(n)
    return {"state": states, "ret": zeros, "buys": zeros, "steps": zeros,
            "streak": zeros, "pen": zeros, "best": zeros}


def move_penalty(streak):
    """$ penalty of the streak-th MOVE in a row (streak >= 1); 0 for streak 0."""
    return jnp.where(streak > 0, -MOVE_BETA * (1.0 - MOVE_ALPHA ** jnp.maximum(streak - 1, 0)), 0.0)


def env_step_auto(params, state, run, key, scale):
    """One policy step on one env; a finished run resets in place.
    run = the per-env running stats (ret, buys, steps, streak, pen, best);
    best = the highest position of a blind that this run cleared (0 = none)."""
    k_act, k_reset = jax.random.split(key)
    action, st = act(params, state, k_act)
    a, sel = st.a, st.sel
    nxt, reward, done = env_step(state, action)
    reward = reward.astype(jnp.float32)

    # a won round: the cash-out screen (or the win) is new; its $ can be 0
    cleared = ((state.game_stage != STAGE_CASHOUT)
               & ((nxt.game_stage == STAGE_CASHOUT) | (nxt.game_stage == STAGE_WON)))
    won = nxt.game_stage == STAGE_WON
    # the blind in play before the step: 1 = ante 1 Small .. 24 = ante 8 Boss
    pos = (3 * (state.ante - 1) + state.blind_index + 1).astype(jnp.float32)
    further = cleared & (pos > run["best"])
    best = jnp.where(cleared, jnp.maximum(run["best"], pos), run["best"])
    r_win = BLIND_REWARD * further + WIN_BONUS * won

    moved = is_move(a)
    streak = jnp.where(moved, run["streak"] + 1, 0.0)
    pen = move_penalty(streak)
    run = {"ret": run["ret"] + reward, "buys": run["buys"] + ((a >= A_BUY) & (a < A_SELL)),
           "steps": run["steps"] + 1, "streak": streak, "pen": run["pen"] + pen, "best": best}
    finished = {"done": done, "ret": run["ret"], "ante": nxt.ante.astype(jnp.float32),
                "stake": state.stake, "won": won, "buys": run["buys"], "steps": run["steps"],
                "pen": run["pen"], "cleared": cleared, "further": further,
                "failed": done & (nxt.game_stage == STAGE_LOST),
                "in_shop": state.game_stage == STAGE_SHOP,
                "sell": (a >= A_SELL) & (a < A_MOVE_JOKER), "move": moved,   # joker + card moves
                "streak": streak, "reroll": a == A_REROLL,
                "use": (a >= A_USE) & (a < A_SELL_CONS), "pack": (a == A_OPEN) | (a == A_OPEN + 1),
                "play": a == A_PLAY, "play_cards": sel.sum() * (a == A_PLAY),
                "skip_blind": (a == A_SKIP) & (state.game_stage == STAGE_SELECT), "redeem": a >= A_REDEEM}
    fresh = new_run(k_reset, scale)
    nxt = tree_where(done, fresh, nxt)
    keep = ~done
    traj = {"obs": st.obs, "legal": st.legal, "hand_valid": state.hand_valid, "mmask": st.mmask,
            "a": a, "picks": st.picks, "src": st.src, "dst": st.dst, "lo": st.lo, "hi": st.hi,
            # (N_VALUES,): agent.V_WIN, agent.V_MONEY
            "reward": jnp.stack([r_win, (reward + pen) * REWARD_SCALE]), "done": done, "value": st.value}
    return nxt, jax.tree.map(lambda x: x * keep, run), traj, finished


def rollout(params, carry, key, scale):
    """T steps on every env of the carry. -> (carry, traj [T, N], finished [T, N],
    last_value [N, N_VALUES])"""
    n = carry["ret"].shape[0]

    def step(c, k):
        ks = jax.random.split(k, n)
        run = {n: c[n] for n in ("ret", "buys", "steps", "streak", "pen", "best")}
        s, run, traj, fin = jax.vmap(env_step_auto, in_axes=(None, 0, 0, 0, None))(
            params, c["state"], run, ks, scale)
        return {"state": s, **run}, (traj, fin)

    carry, (traj, fin) = jax.lax.scan(step, carry, jax.random.split(key, T))
    _, last = jax.vmap(act, in_axes=(None, 0, 0))(params, carry["state"], jax.random.split(key, n))
    last_value = last.value
    return carry, traj, fin, last_value


def gae(reward, value, done, last_value):
    """Generalized advantage estimation, scanned backward over T, each reward stream on its
    own. reward / value [T, N, N_VALUES], done [T, N], last_value [N, N_VALUES]."""
    def back(next_adv_value, x):
        next_adv, next_value = next_adv_value
        r, v, d = x
        nonterminal = 1.0 - d
        delta = r + GAMMA * next_value * nonterminal - v
        adv = delta + GAMMA * LAMBDA * nonterminal * next_adv
        return (adv, v), adv
    _, adv = jax.lax.scan(back, (jnp.zeros_like(last_value), last_value),
                          (reward, value, done.astype(jnp.float32)[..., None]), reverse=True)
    return adv, adv + value


# --- update -----------------------------------------------------------------------
def loss_fn(params, batch):
    hd = jax.vmap(masked_logits, in_axes=(None, 0, 0, 0, 0, 0))(
        params, batch["obs"], batch["legal"], batch["hand_valid"], batch["mmask"], batch["src"])
    logp, ent = jax.vmap(log_prob_entropy, in_axes=(None, 0, 0, 0, 0, 0, 0, 0, 0))(
        params, hd, batch["a"], batch["picks"], batch["src"], batch["dst"], batch["hand_valid"],
        batch["lo"], batch["hi"])
    value = hd.value
    adv = batch["adv"]               # normalized and the streams combined in batch_grads
    pg_loss = -(logp * adv).mean()
    v_loss = 0.5 * ((value - batch["ret"]) ** 2).sum(-1).mean()     # the sum of the heads' losses
    entropy = ent.mean()
    loss = pg_loss + VF_COEF * v_loss - ENTROPY_BETA * entropy
    return loss, {"pg_loss": pg_loss, "v_loss": v_loss, "entropy": entropy}


GRAD_CHUNKS = 8   # equal slices of the batch; the mean of their grads = the full-batch grad (--grad-chunks)


def batch_grads(params, batch, axis_name=None):
    """value_and_grad of loss_fn over the full batch, one chunk at a time (GPU memory).

    Every loss term is a mean over the batch and the chunks are equal, so the mean of
    the chunk losses / grads equals the full-batch loss / grad. The advantage
    normalization needs full-batch statistics, so it runs here, before the split:
    each stream on its own (a stream with no reward gives 0), then the weighted sum.
    With axis_name (inside pmap) the batch is one GPU's equal part: the statistics are
    then the mean over the GPUs, which equals the statistics of the full batch.
    """
    adv = batch["adv"]                                             # [B, N_VALUES]
    if axis_name is None:
        mean, std = adv.mean(0), adv.std(0)
    else:
        mean = jax.lax.pmean(adv.mean(0), axis_name)
        std = jnp.sqrt(jax.lax.pmean(((adv - mean) ** 2).mean(0), axis_name))
    adv = (adv - mean) / (std + 1e-8)
    batch = {**batch, "adv": adv @ jnp.array([WIN_WEIGHT, MONEY_WEIGHT], jnp.float32)}
    chunks = jax.tree.map(lambda x: x.reshape((GRAD_CHUNKS, -1) + x.shape[1:]), batch)

    def one(acc, c):
        (loss, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(params, c)
        return jax.tree.map(jnp.add, acc, (loss, aux, g)), None

    zero = jax.tree.map(jnp.zeros_like, (jnp.float32(0),
                                         {"pg_loss": jnp.float32(0), "v_loss": jnp.float32(0),
                                          "entropy": jnp.float32(0)}, params))
    tot, _ = jax.lax.scan(one, zero, chunks)
    loss, aux, grads = jax.tree.map(lambda x: x / GRAD_CHUNKS, tot)
    return (loss, aux), grads


def collect(params, carry, key, scale):
    """Rollout + GAE on the envs of the carry.
    -> (carry, batch [T * N], finished [T, N], ret [T, N, N_VALUES], value [T, N, N_VALUES])"""
    carry, traj, fin, last_value = rollout(params, carry, key, scale)
    adv, ret = gae(traj["reward"], traj["value"], traj["done"], last_value)
    flat = lambda x: x.reshape((-1,) + x.shape[2:])
    batch = {k: flat(traj[k]) for k in ("obs", "legal", "hand_valid", "mmask", "a", "picks", "src", "dst",
                                         "lo", "hi")}
    batch["adv"], batch["ret"] = flat(adv), flat(ret)
    return carry, batch, fin, ret, traj["value"]


def adam_step(params, m, v, t, grads):
    """-> (params, m, v, t, grad_norm)"""
    # global-norm clip, then hand-rolled Adam (same update as v0.1)
    grad_norm = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree.leaves(grads)))
    grads = jax.tree.map(lambda g: g * jnp.minimum(1.0, MAX_GRAD_NORM / (grad_norm + 1e-8)), grads)
    t = t + 1
    b1, b2 = B1_RATE, B2_RATE
    m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m, grads)
    v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g ** 2, v, grads)
    params = jax.tree.map(lambda p, m, v: p - LEARNT_RATE * (m / (1 - b1 ** t)) /
                          (jnp.sqrt(v / (1 - b2 ** t)) + 1e-8), params, m, v)
    return params, m, v, t, grad_norm


def run_metrics(loss, aux, grad_norm, fin, ret, value):
    """Instrumentation: nothing here feeds the update. fin / ret / value [T, N]."""
    d = fin["done"]
    n_done = d.sum()
    per_run = lambda x: jnp.where(d, x, 0).sum() / jnp.maximum(n_done, 1)
    per_run_sum = lambda x: x.sum() / jnp.maximum(n_done, 1)      # events in the segment / runs ended in it
    n_cleared, n_failed = fin["cleared"].sum(), fin["failed"].sum()
    ev = 1 - (ret - value).var((0, 1)) / (ret.var((0, 1)) + 1e-8)     # per value head
    metrics = {
        "loss": loss, **aux, "grad_norm": grad_norm,
        "explained_var": ev[V_MONEY], "explained_var_win": ev[V_WIN],
        "runs_finished": n_done,
        "run_return": per_run(fin["ret"]),
        "run_ante": per_run(fin["ante"]),
        "run_steps": per_run(fin["steps"]),
        "run_buys": per_run(fin["buys"]),
        "run_move_penalty": per_run(fin["pen"]),          # $ the learner lost to MOVE streaks per run
        "move_streak_max": fin["streak"].max(),
        "win_rate": per_run(fin["won"].astype(jnp.float32)),
        "blinds_cleared": n_cleared,
        "blinds_failed": n_failed,
        "clear_rate": n_cleared / jnp.maximum(n_cleared + n_failed, 1),
        "shop_step_frac": fin["in_shop"].mean(),
        "sell_frac": fin["sell"].mean(),
        "move_frac": fin["move"].mean(),
        "reroll_frac": fin["reroll"].mean(),
        "use_frac": fin["use"].mean(),                    # USE a Tarot / Planet
        "open_frac": fin["pack"].mean(),                  # OPEN a pack
        "run_skips": per_run_sum(fin["skip_blind"]),       # blinds skipped (for the tag) per run
        "run_redeems": per_run_sum(fin["redeem"]),         # vouchers redeemed per run
        "play_cards": fin["play_cards"].sum() / jnp.maximum(fin["play"].sum(), 1),   # cards per PLAY
    }
    for k in [k + 1 for k, x in enumerate(STAKE_P) if x > 0]:       # per stake of the mix; nan = no run ended
        dk = d & (fin["stake"] == k)
        metrics[f"win_rate_{stake_name(k)}"] = jnp.where(
            dk.any(), (dk & fin["won"]).sum() / jnp.maximum(dk.sum(), 1), jnp.nan)
    return metrics


@jax.jit
def train_step(params, m, v, t, carry, key, scale):
    """One update on one device."""
    carry, batch, fin, ret, value = collect(params, carry, key, scale)
    (loss, aux), grads = batch_grads(params, batch)
    params, m, v, t, grad_norm = adam_step(params, m, v, t, grads)
    return params, m, v, t, carry, run_metrics(loss, aux, grad_norm, fin, ret, value)


# --- multi-GPU ----------------------------------------------------------------------
GPU_AXIS = "gpu"


def device_step(params, carry, key, scale):
    """One GPU's part of an update (inside pmap): its rollout and its grad, then the mean
    of loss / grads over the GPUs."""
    carry, batch, fin, ret, value = collect(params, carry, key, scale)
    (loss, aux), grads = batch_grads(params, batch, axis_name=GPU_AXIS)
    loss, aux, grads = jax.lax.pmean((loss, aux, grads), GPU_AXIS)
    return carry, loss, aux, grads, fin, ret, value


def split_carry(carry, n_dev):
    """carry [N, ...] -> [n_dev, N / n_dev, ...]: one equal group of envs per GPU."""
    return jax.tree.map(lambda x: x.reshape((n_dev, -1) + x.shape[1:]), carry)


def make_multi_step(devices):
    """train_step for 2 or more devices; same signature, the carry from split_carry.
    The weights and Adam's state stay as one copy on the default device; the carry
    stays on the devices."""
    n_dev = len(devices)
    pstep = jax.pmap(device_step, axis_name=GPU_AXIS, in_axes=(None, 0, 0, None), devices=devices)

    @jax.jit
    def finish(params, m, v, t, loss, aux, grads, fin, ret, value):
        first = lambda tree: jax.tree.map(lambda x: x[0], tree)      # equal on each GPU after pmean
        # [n_dev, T, n, ...] -> [T, n_dev * n, ...]
        join = lambda x: jnp.moveaxis(x, 0, 1).reshape((x.shape[1], -1) + x.shape[3:])
        params, m, v, t, grad_norm = adam_step(params, m, v, t, first(grads))
        metrics = run_metrics(first(loss), first(aux), grad_norm, jax.tree.map(join, fin),
                              join(ret), join(value))
        return params, m, v, t, metrics

    def step(params, m, v, t, carry, key, scale):
        carry, *out = pstep(params, carry, jax.random.split(key, n_dev), scale)
        params, m, v, t, metrics = finish(params, m, v, t, *jax.device_get(out))
        return params, m, v, t, carry, metrics

    return step


# --- checkpointing ------------------------------------------------------------------
# A resumable run needs more than params: Adam's m/v/t, the carried RNG key, the
# step counter, the curriculum scale, and the tensorboard run_dir. The env carry
# is NOT saved: a resume starts every env on a fresh run.
CKPT_EVERY = 500
RUNS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
CKPT_PATH = os.path.join(RUNS_ROOT, "ckpt_run.pkl")
PARAMS_PATH = os.path.join(RUNS_ROOT, "params_run.pkl")


def save_params(params, path=PARAMS_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(jax.device_get(params), f)


def load_params(path=PARAMS_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_ckpt(params, m, v, t, key, step, run_dir, scale, clear_ema, curriculum, move_cfg=(MOVE_ALPHA, MOVE_BETA),
              game=None, reward_cfg=None, stakes=None, entropy=None, path=CKPT_PATH):
    ckpt = {"params": jax.device_get(params), "m": jax.device_get(m), "v": jax.device_get(v),
            "t": jax.device_get(t),
            "key_data": jax.device_get(jax.random.key_data(key)),   # typed keys don't pickle
            "step": step, "run_dir": run_dir, "scale": scale, "clear_ema": clear_ema,
            "curriculum": curriculum, "move_cfg": tuple(move_cfg),
            "game": tuple(game) if game is not None else (BACK, STAKE),     # (back, the highest stake)
            "stakes": tuple(stakes) if stakes is not None else tuple(STAKE_P),   # the weight of each stake
            "entropy": ENTROPY_BETA if entropy is None else entropy,
            # (blind reward, win bonus, win weight, money weight)
            "reward_cfg": tuple(reward_cfg) if reward_cfg is not None
                          else (BLIND_REWARD, WIN_BONUS, WIN_WEIGHT, MONEY_WEIGHT),
            "obs_dim": OBS_DIM, "n_actions": N_ACTIONS}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(ckpt, f)
    os.replace(tmp, path)   # atomic: a crash mid-save never corrupts the old ckpt


def load_ckpt(path=CKPT_PATH):
    with open(path, "rb") as f:
        ckpt = pickle.load(f)
    ckpt["key"] = jax.random.wrap_key_data(jnp.asarray(ckpt.pop("key_data")))
    return ckpt


def next_scale(scale, clear_ema, since_change):
    """The curriculum rule (host side, plain Python). -> (scale, changed)"""
    if since_change < SCALE_COOLDOWN:
        return scale, False
    if clear_ema > CLEAR_HI and scale < SCALE_MAX:
        return min(scale * SCALE_UP, SCALE_MAX), True
    if clear_ema < CLEAR_LO and scale > SCALE_START:
        return max(scale * SCALE_DOWN, SCALE_START), True
    return scale, False


if __name__ == "__main__":
    import argparse
    from tensorboardX import SummaryWriter

    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", choices=["fresh"], help="fresh = ignore the checkpoint")
    ap.add_argument("--curriculum", action="store_true",
                    help="start blind targets at SCALE_START and raise them with the clear rate")
    ap.add_argument("--steps", type=int, default=20000, help="total updates")
    ap.add_argument("--move-alpha", type=float, default=MOVE_ALPHA,
                    help="MOVE streak decay: the k-th move in a row costs beta * (1 - alpha^(k-1))")
    ap.add_argument("--move-beta", type=float, default=MOVE_BETA,
                    help="MOVE streak penalty at full strength, in $ (0 = moves are free)")
    ap.add_argument("--blind-reward", type=float, default=BLIND_REWARD,
                    help="the win stream: the reward of a cleared blind further in the run than each one before")
    ap.add_argument("--win-bonus", type=float, default=WIN_BONUS,
                    help="the win stream: the reward of the run's win, on top of its last blind")
    ap.add_argument("--win-weight", type=float, default=WIN_WEIGHT,
                    help="the weight of the win stream's advantage in the policy gradient")
    ap.add_argument("--money-weight", type=float, default=MONEY_WEIGHT,
                    help="the weight of the money stream's advantage (money only: --win-weight 0 --money-weight 1)")
    ap.add_argument("--grad-chunks", type=int, default=GRAD_CHUNKS,
                    help="split the grad pass into this many equal chunks (GPU memory only; same grad)")
    ap.add_argument("--deck", default="red",
                    help="the deck of every run: red, blue, ..., plasma, erratic, or 0 .. 14 (items.BACK_NAMES)")
    ap.add_argument("--stake", default=None,
                    help="the stake of every run: white .. gold, or 1 .. 8 (items.STAKE_NAMES); "
                         "default white, or the checkpoint's mix on a resume")
    ap.add_argument("--stakes", default=None,
                    help="a mix of stakes with weights, e.g. white:0.3,red:0.7 (each new run draws its stake)")
    ap.add_argument("--entropy", type=float, default=None,
                    help=f"the entropy bonus (default {ENTROPY_BETA}, or the checkpoint's on a resume)")
    ap.add_argument("--gpus", type=int, default=None,
                    help="the number of devices to train on (default: all that JAX finds)")
    ap.add_argument("--envs", type=int, default=N_ENVS,
                    help="the number of envs, the sum over all devices")
    args = ap.parse_args()
    if args.stake is not None and args.stakes is not None:
        sys.exit("pass --stake or --stakes, not both")
    try:
        BACK = parse_deck(args.deck)                       # read when train_step traces
        given = args.stakes if args.stakes is not None else args.stake
        stakes = parse_stakes(given) if given is not None else None    # None: the checkpoint's, else White
    except ValueError as e:
        sys.exit(str(e))
    entropy = args.entropy
    GRAD_CHUNKS = args.grad_chunks   # read when train_step traces
    N_ENVS = args.envs
    devices = jax.local_devices()
    if args.gpus is not None:
        if not 1 <= args.gpus <= len(devices):
            sys.exit(f"--gpus {args.gpus}: JAX finds {len(devices)} device(s)")
        devices = devices[:args.gpus]
    n_dev = len(devices)
    if N_ENVS % n_dev or (N_ENVS // n_dev * T) % GRAD_CHUNKS:
        sys.exit(f"--envs {N_ENVS} must divide by the {n_dev} device(s), and one device's "
                 f"{N_ENVS // n_dev} x {T} steps by --grad-chunks {GRAD_CHUNKS}")
    curriculum = args.curriculum
    MOVE_ALPHA, MOVE_BETA = args.move_alpha, args.move_beta   # read when train_step traces
    move_cfg = (MOVE_ALPHA, MOVE_BETA)
    # read when train_step traces
    BLIND_REWARD, WIN_BONUS, WIN_WEIGHT, MONEY_WEIGHT = (args.blind_reward, args.win_bonus,
                                                         args.win_weight, args.money_weight)
    reward_cfg = (BLIND_REWARD, WIN_BONUS, WIN_WEIGHT, MONEY_WEIGHT)

    key = jax.random.key(42)
    key, init_key = jax.random.split(key)
    params = init_params(init_key)
    m = jax.tree.map(jnp.zeros_like, params)
    v = jax.tree.map(jnp.zeros_like, params)
    t = jnp.float32(0.0)
    start_step, scale, clear_ema = 0, SCALE_START if curriculum else 1.0, 0.0
    now = datetime.datetime.now()
    changes, run_dir = [], None                    # run_dir: the checkpoint's on a resume

    if args.mode != "fresh" and os.path.exists(CKPT_PATH):
        ckpt = load_ckpt()
        if (ckpt.get("obs_dim") != OBS_DIM or ckpt.get("n_actions") != N_ACTIONS
                or set(ckpt["params"]) != set(init_params(jax.random.key(0)))):
            sys.exit(f"{CKPT_PATH} was saved for a different obs/action layout; "
                     f"run `python train.py fresh`.")
        if ckpt.get("curriculum", True) != curriculum:
            sys.exit(f"{CKPT_PATH} was saved with curriculum={ckpt.get('curriculum', True)}; "
                     f"pass the same setting or run `python train.py fresh`.")
        if tuple(ckpt.get("move_cfg", (None, None))) != move_cfg:
            sys.exit(f"{CKPT_PATH} was saved with (move_alpha, move_beta)={ckpt.get('move_cfg')}; "
                     f"pass the same values or run `python train.py fresh`.")
        shapes = lambda p: [tuple(x.shape) for x in jax.tree.leaves(p)]
        if shapes(ckpt["params"]) != shapes(params):
            sys.exit(f"{CKPT_PATH} was saved for another model (the value heads, or the size: "
                     f"BNET_TOK_D / BNET_LAYERS); run `python train.py fresh`.")
        if tuple(ckpt.get("reward_cfg", ())) != reward_cfg:
            sys.exit(f"{CKPT_PATH} was saved with (blind reward, win bonus, win weight, money weight)="
                     f"{ckpt.get('reward_cfg', 'the money-only reward')}; pass the same values or run "
                     f"`python train.py fresh`.")
        old = tuple(ckpt.get("game", (B_RED, 1)))      # a ckpt from before --deck / --stake: Red, White
        if old[0] != BACK:
            sys.exit(f"{CKPT_PATH} was saved for {BACK_NAMES[old[0]]}; "
                     f"pass the same --deck or run `python train.py fresh`.")
        # the mix and the entropy bonus may change on a resume (a promotion); no value = the saved one
        old_stakes = tuple(ckpt.get("stakes", tuple(float(k == old[1] - 1) for k in range(N_STAKES))))
        old_entropy = ckpt.get("entropy", ENTROPY_BETA)
        stakes = old_stakes if stakes is None else stakes
        entropy = old_entropy if entropy is None else entropy
        if stakes != old_stakes:
            changes.append(f"stakes: {stakes_text(old_stakes)} -> {stakes_text(stakes)}")
        if entropy != old_entropy:
            changes.append(f"entropy bonus: {old_entropy:g} -> {entropy:g}")
        params, m, v, t = ckpt["params"], ckpt["m"], ckpt["v"], ckpt["t"]
        key, start_step, run_dir = ckpt["key"], ckpt["step"], ckpt["run_dir"]
        scale, clear_ema = ckpt["scale"], ckpt["clear_ema"]
        print(f"RESUMING from step {start_step} at scale {scale:.3f}  ({CKPT_PATH})")
        print("(run `python train.py fresh` to start over instead)")
        for c in changes:
            print(f"CHANGED at step {start_step}: {c}")

    # read when train_step traces
    STAKE_P = stakes if stakes is not None else STAKE_P
    STAKE = max(k + 1 for k, x in enumerate(STAKE_P) if x > 0)
    ENTROPY_BETA = entropy if entropy is not None else ENTROPY_BETA
    game = (BACK, STAKE)
    mix = [stake_name(k + 1) for k, x in enumerate(STAKE_P) if x > 0]
    if run_dir is None:
        tag = ("curr" if curriculum else "real") + f"-{BACK_NAMES[BACK].split()[0].lower()}-s{STAKE}"
        run_dir = os.path.join(RUNS_ROOT, f"{now:%Y%m%d-%H%M%S}-{tag}")

    STEPS = args.steps
    writer = SummaryWriter(run_dir)
    print(f"devices {devices}   envs {N_ENVS} x T {T} = {N_ENVS * T} steps/update"
          + (f"   ({N_ENVS // n_dev} envs per device)" if n_dev > 1 else ""))
    print(f"curriculum {'ON' if curriculum else 'OFF (real blind targets)'}   updates {STEPS}   "
          f"move streak penalty alpha {MOVE_ALPHA} beta ${MOVE_BETA}")
    print(f"reward: win stream {BLIND_REWARD:g} per new blind position + {WIN_BONUS:g} for the win (weight {WIN_WEIGHT:g}), "
          f"money stream (weight {MONEY_WEIGHT:g})")
    print(f"game {BACK_NAMES[BACK]}   stakes {stakes_text(STAKE_P)}   entropy bonus {ENTROPY_BETA:g}")
    print(f"logging to {run_dir}\nview with:  tensorboard --logdir {RUNS_ROOT}")

    key, ck = jax.random.split(key)
    carry = init_carry(ck, scale)
    if n_dev > 1:
        carry, train_step = split_carry(carry, n_dev), make_multi_step(devices)
    completed, since_change = start_step, SCALE_COOLDOWN
    t0 = datetime.datetime.now()
    try:
        for step in range(start_step, STEPS):
            key, subkey = jax.random.split(key)
            params, m, v, t, carry, metrics = train_step(params, m, v, t, carry, subkey,
                                                         jnp.float32(scale))
            metrics = {k: float(x) for k, x in metrics.items()}
            if metrics["blinds_cleared"] + metrics["blinds_failed"] > 0:
                clear_ema = CLEAR_EMA * clear_ema + (1 - CLEAR_EMA) * metrics["clear_rate"]
            if curriculum:
                scale, changed = next_scale(scale, clear_ema, since_change)
                since_change = 0 if changed else since_change + 1
            metrics["target_scale"], metrics["clear_ema"] = scale, clear_ema
            for name, value in metrics.items():
                if value == value:                   # not nan (a stake with no run ended in this update)
                    writer.add_scalar(name, value, step)
            completed = step + 1
            if step % 10 == 0:
                rate = (step - start_step + 1) * N_ENVS * T / (datetime.datetime.now() - t0).total_seconds()
                print(f"step {step:5d}  $/run {metrics['run_return']:6.1f}  ante {metrics['run_ante']:4.2f}  "
                      f"win {metrics['win_rate']:5.1%}  clear {clear_ema:5.1%}  scale {scale:.3f}  "
                      f"buys {metrics['run_buys']:4.1f}  ent {metrics['entropy']:5.2f}  "
                      f"ev {metrics['explained_var_win']:5.2f}/{metrics['explained_var']:5.2f}  move {metrics['move_frac']:4.0%} "
                      f"cards {metrics['play_cards']:3.1f} "
                      f"pen {metrics['run_move_penalty']:5.1f}  use {metrics['use_frac']:4.1%} "
                      f"open {metrics['open_frac']:4.1%}  {rate / 1e3:5.0f}k st/s"
                      + ("".join(f"  {n} {metrics['win_rate_' + n]:5.1%}" for n in mix) if len(mix) > 1 else ""))
            if completed % CKPT_EVERY == 0:
                save_ckpt(params, m, v, t, key, completed, run_dir, scale, clear_ema, curriculum, move_cfg, game,
                          reward_cfg, STAKE_P, ENTROPY_BETA)
                save_params(params)
    except KeyboardInterrupt:
        print(f"\ninterrupted -- saving checkpoint at step {completed}")

    writer.close()
    save_ckpt(params, m, v, t, key, completed, run_dir, scale, clear_ema, curriculum, move_cfg, game,
              reward_cfg, STAKE_P, ENTROPY_BETA)
    save_params(params)
    resume = ("python train.py" + (" --curriculum" if curriculum else "")
              + f" --steps {STEPS} --move-alpha {MOVE_ALPHA} --move-beta {MOVE_BETA}"
              + f" --deck {BACK} --stakes " + ",".join(f"{stake_name(k + 1)}:{x:g}" for k, x in enumerate(STAKE_P) if x > 0)
              + f" --entropy {ENTROPY_BETA:g}"
              + f" --blind-reward {BLIND_REWARD:g} --win-bonus {WIN_BONUS:g}"
              + f" --win-weight {WIN_WEIGHT:g} --money-weight {MONEY_WEIGHT:g}")
    print(f"stopped at step {completed}/{STEPS}. resume with:  {resume}")
    print("inspect with:  python debug_agent.py")
