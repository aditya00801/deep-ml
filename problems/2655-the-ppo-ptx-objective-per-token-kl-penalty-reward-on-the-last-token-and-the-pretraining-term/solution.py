
import numpy as np


def token_rewards(score, logp_rl, logp_sft, beta=0.02):
    rewards = []

    for i in range(len(logp_rl)):
        reward = -beta * (logp_rl[i] - logp_sft[i])

        if i == len(logp_rl) - 1:
            reward += score

        rewards.append(round(float(reward), 6))

    return rewards


def ppo_ptx_objective(scores, logp_rl, logp_sft, pretrain_logp, beta=0.02, gamma=27.8):
    log_ratios = [
        sum(rl) - sum(sft)
        for rl, sft in zip(logp_rl, logp_sft)
    ]

    mean_log_ratio = np.mean(log_ratios)

    rl_term = np.mean([
        score - beta * ratio
        for score, ratio in zip(scores, log_ratios)
    ])

    ptx_term = (
        np.mean([sum(seq) for seq in pretrain_logp])
        if pretrain_logp else 0.0
    )

    objective = rl_term + gamma * ptx_term

    return {
        "mean_log_ratio": round(float(mean_log_ratio), 4),
        "rl_term": round(float(rl_term), 4),
        "ptx_term": round(float(ptx_term), 4),
        "objective": round(float(objective), 4)
    }


def rlhf_settings(iteration, n_episodes=256000):
    batch = 512
    minibatch = 64
    inner_epochs = 1

    iterations = n_episodes // batch
    minibatches = batch // minibatch

    lr_scale = min(1.0, 0.1 + 0.09 * iteration)

    return {
        "batch": batch,
        "minibatch": minibatch,
        "minibatches": minibatches,
        "inner_epochs": inner_epochs,
        "iterations": iterations,
        "gradient_steps": iterations * minibatches * inner_epochs,
        "beta": 0.02,
        "gamma": 27.8,
        "clip": 0.2,
        "ema_decay": 0.992,
        "pretrain_per_minibatch": 512,
        "pretrain_total": 8 * n_episodes,
        "lr_scale": round(lr_scale, 10)
    }


def ema_update(ema, params, decay=0.992):
    return [
        round(float(decay * e + (1 - decay) * p), 6)
        for e, p in zip(ema, params)
    ]
