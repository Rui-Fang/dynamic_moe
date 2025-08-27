#!/usr/bin/env python3

import os
import ctypes
import torch
import torch.nn as nn
import numpy as np
import time
import nixl._utils as nixl_utils
from nixl._api import nixl_agent, nixl_agent_config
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


def get_layer_param_info(layer):
    """Get parameter information for direct memory operations"""
    param_info = []
    total_size = 0

    for name, param in layer.named_parameters():
        param_bytes = param.numel() * param.element_size()
        param_info.append(
            {
                "name": name,
                "shape": param.shape,
                "dtype": param.dtype,
                "size_bytes": param_bytes,
                "offset": total_size,
            }
        )
        total_size += param_bytes

    return param_info, total_size


def copy_params_to_memory(layer, memory_addr):
    """Copy layer parameters directly to memory address"""
    offset = 0
    for param in layer.parameters():
        param_data = param.detach().cpu().numpy().tobytes()
        ctypes.memmove(memory_addr + offset, param_data, len(param_data))
        offset += len(param_data)


class ModelShardingManager:
    def __init__(self, num_layers=6, d_model=512, nhead=8):
        self.num_layers = num_layers
        self.d_model = d_model
        self.nhead = nhead

        agent_config = nixl_agent_config(backends=["UCX"])
        self.storage_agent = nixl_agent("storage", agent_config)
        self.compute_agent = nixl_agent("compute", agent_config)

        self.cpu_addrs = []
        self.layer_sizes = []
        self.param_infos = []

        self.gpu_layer = TransformerLayer(self.d_model, self.nhead).cuda()

        self._setup_cpu_layers()
        self._setup_nixl_registration()
        self._register_gpu_parameters()  # Pre-register GPU parameters

    def _register_gpu_parameters(self):
        """Pre-register GPU layer parameters for reuse"""
        print("Pre-registering GPU layer parameters...")

        gpu_addrs = []
        gpu_strings = []

        for i, param in enumerate(self.gpu_layer.parameters()):
            param_size = param.numel() * param.element_size()
            gpu_param_addr = param.data_ptr()

            gpu_addrs.append((gpu_param_addr, param_size, 0))
            gpu_strings.append((gpu_param_addr, param_size, 0, f"gpu_param_{i}"))

        self.gpu_reg_descs = self.compute_agent.get_reg_descs(
            gpu_strings, "VRAM", is_sorted=True
        )
        self.gpu_xfer_descs = self.compute_agent.get_xfer_descs(
            gpu_addrs, "VRAM", is_sorted=True
        )

        assert (
            self.compute_agent.register_memory(self.gpu_reg_descs, is_sorted=True)
            is not None
        )
        print("GPU parameters pre-registered successfully")

    def _setup_cpu_layers(self):
        """Create and store model layer parameters in CPU memory"""
        print("Setting up model layer parameters in CPU memory...")

        for i in range(self.num_layers):
            # Create temporary layer to get parameters
            temp_layer = TransformerLayer(self.d_model, self.nhead)
            param_info, total_size = get_layer_param_info(temp_layer)

            # Allocate CPU memory for parameters
            cpu_addr = nixl_utils.malloc_passthru(total_size)

            # Copy parameters directly to memory
            copy_params_to_memory(temp_layer, cpu_addr)

            self.cpu_addrs.append(cpu_addr)
            self.layer_sizes.append(total_size)
            self.param_infos.append(param_info)

        print(
            f"Created {self.num_layers} layers, total size: {sum(self.layer_sizes)} bytes"
        )

    def _setup_nixl_registration(self):
        """Register CPU memory with NIXL"""
        print("Registering CPU memory with NIXL...")

        cpu_strings = []
        for i, (addr, size) in enumerate(zip(self.cpu_addrs, self.layer_sizes)):
            cpu_strings.append((addr, size, 0, f"layer_{i}"))

        self.cpu_reg_descs = self.storage_agent.get_reg_descs(
            cpu_strings, "DRAM", is_sorted=True
        )
        assert self.storage_agent.register_memory(self.cpu_reg_descs) is not None

        meta = self.storage_agent.get_agent_metadata()
        self.remote_name = self.compute_agent.add_remote_agent(meta)
        print(f"Storage agent registered as: {self.remote_name}")

    def load_layer_to_gpu(self, layer_idx):
        """Load layer parameters using pre-registered GPU descriptors"""
        if layer_idx >= self.num_layers:
            raise ValueError(
                f"Layer index {layer_idx} exceeds num_layers {self.num_layers}"
            )

        print(f"Loading layer {layer_idx} parameters to pre-registered GPU memory...")

        cpu_addrs = []
        for info in self.param_infos[layer_idx]:
            cpu_param_addr = self.cpu_addrs[layer_idx] + info["offset"]
            cpu_addrs.append((cpu_param_addr, info["size_bytes"], 0))

        cpu_xfer_descs = self.storage_agent.get_xfer_descs(
            cpu_addrs, "DRAM", is_sorted=True
        )

        xfer_handle = self.compute_agent.initialize_xfer(
            "READ",
            self.gpu_xfer_descs,  # Reuse pre-registered descriptors
            cpu_xfer_descs,
            self.remote_name,
            f"layer_{layer_idx}".encode(),
        )

        if not xfer_handle:
            raise RuntimeError("Failed to create transfer handle")

        state = self.compute_agent.transfer(xfer_handle)
        assert state != "ERR"

        target_done = False
        compute_done = False

        while not compute_done or not target_done:
            if not compute_done:
                state = self.compute_agent.check_xfer_state(xfer_handle)
                if state == "ERR":
                    raise RuntimeError("Transfer failed")
                elif state == "DONE":
                    compute_done = True

            if not target_done:
                if self.storage_agent.check_remote_xfer_done(
                    "compute", f"layer_{layer_idx}".encode()
                ):
                    target_done = True

        self.compute_agent.release_xfer_handle(xfer_handle)
        torch.cuda.synchronize()
        print(f"Layer {layer_idx} parameters loaded to GPU")
        return self.gpu_layer

    def inference_with_sharding(self, input_tensor):
        """Perform inference with layer-by-layer parameter loading"""
        print("Starting sharded inference...")

        x = input_tensor

        for layer_idx in range(self.num_layers):
            print(f"Processing layer {layer_idx}/{self.num_layers - 1}")

            # Load current layer parameters
            self.load_layer_to_gpu(layer_idx)

            # Forward pass through GPU layer with updated parameters
            with torch.no_grad():
                x = self.gpu_layer(x)
            torch.cuda.synchronize()
            # time.sleep(0.05)  # Simulate processing time
            print(f"Layer {layer_idx} processing complete")

        print("Sharded inference complete")
        return x

    def cleanup(self):
        """Clean up allocated memory and NIXL resources"""
        print("Cleaning up resources...")

        self.storage_agent.deregister_memory(self.cpu_reg_descs)
        self.compute_agent.deregister_memory(
            self.gpu_reg_descs
        )  # Deregister GPU params
        self.compute_agent.remove_remote_agent("storage")

        for addr in self.cpu_addrs:
            nixl_utils.free_passthru(addr)

        print("Cleanup complete")


if __name__ == "__main__":
    # Fix random
    torch.manual_seed(42)
    np.random.seed(42)

    print("Model Sharding with NIXL Example")
    print("=" * 40)

    args = Config()

    print(f"Using NIXL Plugins from: {os.environ.get('NIXL_PLUGIN_DIR', 'Not set')}")

    manager = ModelShardingManager(args.num_layers, args.d_model, nhead=8)

    input_tensor = torch.randn(args.batch_size, args.seq_len, args.d_model, device="cuda")
    print(f"Input shape: {input_tensor.shape}")

    try:
        begin_time = time.time()
        output = manager.inference_with_sharding(input_tensor)
        end_time = time.time()
        print(f"Inference time: {end_time - begin_time:.2f} seconds")
        print(f"Output shape: {output.shape}")
        print(f"Output sample: {output[0, 0, :5]}")

    except Exception as e:
        print(f"Error during inference: {e}")

    finally:
        manager.cleanup()
        print("Model sharding example complete")
