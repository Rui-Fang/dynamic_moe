#!/usr/bin/env python3

import torch
import torch.nn as nn
import numpy as np
import time
from config import Config

class TransformerLayer(nn.Module):
    def __init__(self, d_model=512, nhead=8):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.linear1 = nn.Linear(d_model, 2048)
        self.linear2 = nn.Linear(2048, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        attn_out, _ = self.self_attn(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.linear2(torch.relu(self.linear1(x)))
        x = self.norm2(x + self.dropout(ff_out))
        return x


class TorchModelShardingManager:
    def __init__(self, num_layers=6, d_model=512, nhead=8):
        self.num_layers = num_layers
        self.d_model = d_model
        self.nhead = nhead

        self.cpu_layers = []
        self.gpu_layer = TransformerLayer(self.d_model, self.nhead).cuda()

        self._setup_cpu_layers()

    def _setup_cpu_layers(self):
        print("Setting up model layers in CPU memory...")

        for i in range(self.num_layers):
            layer = TransformerLayer(self.d_model, self.nhead)
            self.cpu_layers.append(layer)

        print(f"Created {self.num_layers} layers")

    def load_layer_to_gpu(self, layer_idx):
        if layer_idx >= self.num_layers:
            raise ValueError(
                f"Layer index {layer_idx} exceeds num_layers {self.num_layers}"
            )

        print(f"Loading layer {layer_idx} parameters to GPU...")

        cpu_layer = self.cpu_layers[layer_idx]

        # Copy parameters from CPU layer to GPU layer
        with torch.no_grad():
            gpu_params = list(self.gpu_layer.parameters())
            cpu_params = list(cpu_layer.parameters())

            for gpu_param, cpu_param in zip(gpu_params, cpu_params):
                gpu_param.copy_(cpu_param.cuda())

        print(f"Layer {layer_idx} parameters loaded to GPU")
        return self.gpu_layer

    def inference_with_sharding(self, input_tensor):
        print("Starting sharded inference...")

        x = input_tensor

        for layer_idx in range(self.num_layers):
            print(f"Processing layer {layer_idx}/{self.num_layers - 1}")

            self.load_layer_to_gpu(layer_idx)

            with torch.no_grad():
                x = self.gpu_layer(x)
            print(x[0][0][0])
            print(f"Layer {layer_idx} processing complete")

        print("Sharded inference complete")
        return x

    def cleanup(self):
        print("Cleanup complete")


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    print("PyTorch Model Sharding Example")
    print("=" * 40)
    args = Config()

    manager = TorchModelShardingManager(num_layers=args.num_layers, d_model=args.d_model)

    input_tensor = torch.randn(args.batch_size, args.seq_len, args.d_model, device="cuda")
    print(f"Input shape: {input_tensor.shape}")
    gq = torch.tensor([1.3149,  1.5378, -0.0741,  1.5090, -1.2391], device="cuda").view(1, 1, 5)
    try:
        begin_time = time.time()
        output = manager.inference_with_sharding(input_tensor)
        end_time = time.time()
        print(f"Inference time: {end_time - begin_time:.2f} seconds")
        print(f"Output shape: {output.shape}")
        print(f"Output sample: {output[0, 0, :5]}")
        print(f"Correct: {torch.allclose(output[0, 0, :5], gq, atol=1e-4)}")
        

    except Exception as e:
        print(f"Error during inference: {e}")

    finally:
        manager.cleanup()
        print("PyTorch sharding example complete")
