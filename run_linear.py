import torch
import torch.nn as nn

input_tensor = torch.rand(3)
linear_layer = nn.Linear(3, 2)
print("Input Tensor:")
print(input_tensor)

output_tensor = linear_layer(input_tensor)
print("Output Tensor:")
print(output_tensor)

print("Weights:")
print(linear_layer.weight)
print("Bias:")
print(linear_layer.bias)
