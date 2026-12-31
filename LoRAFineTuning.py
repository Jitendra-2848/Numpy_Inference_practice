import torch
import torch.nn as nn
import torch.nn.functional as F

class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, rank=2, alpha=4):
        super().__init__()

        # The original, pretrained layer (here randomly initialized for demonstration)
        self.base = nn.Linear(in_features, out_features)
        self.base.requires_grad_(False)

        # Small trainable adapter matrices
        self.A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(out_features, rank))

        self.scale = alpha / rank

    def forward(self, x):
        original_output = self.base(x)

        # Apply the adapter: x -> A -> B
        adapter_output = F.linear(F.linear(x, self.A), self.B)

        return original_output + self.scale * adapter_output


layer = LoRALinear(in_features=4, out_features=3)

# Only train parameters that require gradients (the adapters)
optimizer = torch.optim.Adam(
    (p for p in layer.parameters() if p.requires_grad),
    lr=0.01,
)

# A tiny made-up training example
x = torch.randn(5, 4)          # 5 examples, 4 input values each
target = torch.randn(5, 3)     # desired output for each example

prediction = layer(x)
loss = F.mse_loss(prediction, target)

optimizer.zero_grad()
loss.backward()
optimizer.step()

print("Prediction shape:", prediction.shape)
print(loss)
print("Loss:", loss.item())

for name, parameter in layer.named_parameters():
    print(name, "trainable:", parameter.requires_grad, "shape:", tuple(parameter.shape))
