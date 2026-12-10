import tensorflow as tf
from tensorflow.keras import layers, Model
 
 
class SimpleLiquidLayer(layers.Layer):
    """Liquid layer with learnable time constants and recurrent updates."""
 
    def __init__(self, units, initial_tau=0.5, steps=3, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.initial_tau = initial_tau
        self.steps = steps
 
    def build(self, input_shape):
        input_dim = int(input_shape[-1])
 
        self.W_in = self.add_weight(
            name="W_in",
            shape=(input_dim, self.units),
            initializer="glorot_uniform",
            trainable=True
        )
 
        self.W_rec = self.add_weight(
            name="W_rec",
            shape=(self.units, self.units),
            initializer="orthogonal",
            trainable=True
        )
 
        self.bias = self.add_weight(
            name="bias",
            shape=(self.units,),
            initializer="zeros",
            trainable=True
        )
 
        tau_target = max(self.initial_tau - 0.1, 1e-6)
        raw_tau = tf.math.log(tf.math.expm1(tau_target))
 
        self.raw_tau = self.add_weight(
            name="raw_tau",
            shape=(self.units,),
            initializer=tf.keras.initializers.Constant(
                float(raw_tau.numpy())
            ),
            trainable=True
        )
 
        super().build(input_shape)
 
    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
 
        state = tf.zeros(
            (batch_size, self.units),
            dtype=inputs.dtype
        )
 
        tau = tf.nn.softplus(self.raw_tau) + 0.1
        tau = tf.cast(tau, inputs.dtype)
 
        for _ in range(self.steps):
            candidate = tf.nn.tanh(
                tf.matmul(inputs, self.W_in)
                + tf.matmul(state, self.W_rec)
                + self.bias
            )
            state = state + (candidate - state) / tau
 
        return state
 
    def get_config(self):
        config = super().get_config()
        config.update({
            "units": self.units,
            "initial_tau": self.initial_tau,
            "steps": self.steps
        })
        return config
 
    
def build_lnn_model(input_features=70, norm="batch", use_dropout=True, use_l2=True):
    """
    Your base-paper LNN.  With the default arguments this is IDENTICAL to the
    original model (BatchNorm + dropout + L2, 89,474 parameters).
 
    norm="layer" replaces BatchNormalization by LayerNormalization.  This is the
    ONLY change needed for DP-SGD: BatchNorm normalises with statistics of the
    whole batch, so one record's output/gradient depends on other records and
    per-record gradient clipping (the basis of DP-SGD) is no longer valid.
    use_dropout / use_l2 exist only for ablations; keep True to match the paper.
    """
    if norm not in ("batch", "layer"):
        raise ValueError("norm must be 'batch' or 'layer'")
 
    reg = tf.keras.regularizers.l2(0.001) if use_l2 else None
 
    def normalise(x, name):
        if norm == "batch":
            return layers.BatchNormalization(name=name)(x)
        return layers.LayerNormalization(name=name.replace("bn_", "ln_"))(x)
 
    def dropout(x, rate, name):
        return layers.Dropout(rate, name=name)(x) if use_dropout else x
 
    inputs = layers.Input(shape=(input_features,), name="network_features")
 
    # Feature extraction block 1
    x = layers.Dense(256, activation="relu", kernel_regularizer=reg, name="dense_256")(inputs)
    x = normalise(x, "bn_256")
    x = dropout(x, 0.4, "dropout_256")
 
    # Feature extraction block 2
    x = layers.Dense(128, activation="relu", kernel_regularizer=reg, name="dense_128")(x)
    x = normalise(x, "bn_128")
    x = dropout(x, 0.4, "dropout_128")
 
    # First liquid layer: 128 inputs -> 64 units
    liquid_64 = SimpleLiquidLayer(units=64, initial_tau=0.5, steps=3, name="liquid_64")(x)
    liquid_64_drop = dropout(liquid_64, 0.5, "liquid_dropout_64")
 
    # Second liquid layer: 64 inputs -> 32 units
    liquid_32 = SimpleLiquidLayer(units=32, initial_tau=1.0, steps=3, name="liquid_32")(liquid_64_drop)
    liquid_32_drop = dropout(liquid_32, 0.5, "liquid_dropout_32")
 
    # Combine both liquid representations
    combined = layers.Concatenate(name="liquid_concatenation")([liquid_64_drop, liquid_32_drop])
 
    # Classification head
    x = layers.Dense(128, activation="relu", kernel_regularizer=reg, name="classifier_dense_128")(combined)
    x = normalise(x, "classifier_bn_128")
    x = dropout(x, 0.6, "classifier_dropout_128")
 
    x = layers.Dense(64, activation="relu", kernel_regularizer=reg, name="classifier_dense_64")(x)
    x = dropout(x, 0.5, "classifier_dropout_64")
 
    outputs = layers.Dense(2, activation="softmax", name="classification_output")(x)
 
    return Model(inputs=inputs, outputs=outputs, name="CICIDS_LNN")
