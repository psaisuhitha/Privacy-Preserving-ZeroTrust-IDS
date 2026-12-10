import tensorflow as tf
from lnn_model import SimpleLiquidLayer

# Create a test input with 70 features
x = tf.random.normal((8, 70))

# Create a liquid layer with 64 units
liquid = SimpleLiquidLayer(
    units=64,
    initial_tau=0.5,
    steps=3
)

# Run the layer
output = liquid(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Trainable parameters:", liquid.count_params())
print("Initial effective tau:", 
      (tf.nn.softplus(liquid.raw_tau) + 0.1).numpy()[:3])