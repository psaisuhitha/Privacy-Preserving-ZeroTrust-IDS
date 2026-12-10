from lnn_model import build_lnn_model

model = build_lnn_model(input_features=70)

model.summary()

print("\nTotal parameters:", model.count_params())
print("Output shape:", model.output_shape)