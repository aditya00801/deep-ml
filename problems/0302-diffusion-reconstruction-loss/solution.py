import numpy as np

def diffusion_loss(x_0, t, beta_start, beta_end, num_timesteps, noise, predicted_noise):
    x_0 = np.asarray(x_0, dtype=float)
    noise = np.asarray(noise, dtype=float)
    predicted_noise = np.asarray(predicted_noise, dtype=float)

    betas = np.linspace(beta_start, beta_end, num_timesteps)
    alpha_bar_t = np.cumprod(1.0 - betas)[t - 1]  # t is 1-indexed

    # forward process: add the true noise
    x_t = np.sqrt(alpha_bar_t) * x_0 + np.sqrt(1.0 - alpha_bar_t) * noise

    # invert it using the predicted noise
    x_0_hat = (x_t - np.sqrt(1.0 - alpha_bar_t) * predicted_noise) / np.sqrt(alpha_bar_t)

    mse = np.mean((x_0 - x_0_hat) ** 2)
    return round(float(mse), 4)