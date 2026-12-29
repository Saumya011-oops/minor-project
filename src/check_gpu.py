"""Confirm TensorFlow sees the Apple M2 GPU (via tensorflow-metal) before training."""
import tensorflow as tf

print("TF:", tf.__version__)
gpus = tf.config.list_physical_devices("GPU")
print("GPUs:", gpus)

if not gpus:
    raise SystemExit(
        "No GPU detected. tensorflow-metal is not active. "
        "Fix the environment before training (see MILESTONE_1_TASK.md §1)."
    )

# Tiny op forced onto the GPU to prove it actually executes there.
with tf.device("/GPU:0"):
    a = tf.random.normal((1000, 1000))
    b = tf.matmul(a, a)
print("Matmul on GPU OK, result shape:", b.shape)
print("STATUS: M2 GPU active and usable for training.")
