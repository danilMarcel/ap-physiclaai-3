import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data = np.load("dataset/demo/episode_0000.npz")
obs = data["obs"]
actions = data["actions"]

print("obs.shape:", obs.shape)
print("actions.shape:", actions.shape)
print("dtype obs:", obs.dtype)
print("success:", data["success"])
print("dones[-1]:", data["dones"][-1])

steps = [0, 10, 20, min(27, len(obs) - 1)]
fig, axes = plt.subplots(1, len(steps), figsize=(12, 3))
for ax, step in zip(axes, steps):
    ax.imshow(obs[step])
    ax.set_title(f"step {step}")
    ax.axis("off")
    print(f"step {step} action:", np.round(actions[step], 3))

plt.tight_layout()
plt.savefig("episode_frames.png")
print("Saved episode_frames.png")
