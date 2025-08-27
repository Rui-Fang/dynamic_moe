import gc
import time
import uuid
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from loguru import logger


class BaseTransferEngine(ABC):
    """Base class for transfer engines"""

    def __init__(self, device: torch.device):
        self.device = device

    @abstractmethod
    def transfer_to_gpu(
        self, expert_id: int, expert_data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Transfer expert data to GPU"""
        pass

    @abstractmethod
    def transfer_to_cpu(
        self, expert_id: int, expert_data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Transfer expert data to CPU"""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if transfer engine is available"""
        pass


class TorchTransferEngine(BaseTransferEngine):
    """Simple torch.device() based transfer engine"""

    def __init__(self, device: torch.device, max_loaded_experts: int = 4):
        super().__init__(device)
        self.max_loaded_experts = max_loaded_experts
        self.loaded_experts = {}  # expert_id -> expert_data on GPU

        logger.info(f"Initialized Torch transfer engine on device={device}")

    def transfer_to_gpu(
        self, expert_id: int, expert_data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Transfer expert parameters to GPU using torch.to()"""
        start_time = time.time()

        gpu_data = {
            name: tensor.to(self.device, non_blocking=True)
            for name, tensor in expert_data.items()
        }

        # Synchronize to ensure transfer is complete
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        transfer_time = time.time() - start_time
        total_size = sum(t.numel() * t.element_size() for t in expert_data.values())

        logger.debug(
            f"Torch transfer to GPU: expert {expert_id}, "
            f"size={total_size/1e6:.1f}MB, time={transfer_time:.3f}s"
        )

        # Clear cache if needed
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return gpu_data

    def transfer_to_cpu(
        self, expert_id: int, expert_data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Transfer expert parameters to CPU using torch.to()"""
        start_time = time.time()

        cpu_data = {
            name: tensor.to("cpu", non_blocking=True)
            for name, tensor in expert_data.items()
        }

        # Synchronize to ensure transfer is complete
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        transfer_time = time.time() - start_time
        total_size = sum(t.numel() * t.element_size() for t in expert_data.values())

        logger.debug(
            f"Torch transfer to CPU: expert {expert_id}, "
            f"size={total_size/1e6:.1f}MB, time={transfer_time:.3f}s"
        )

        return cpu_data

    def is_available(self) -> bool:
        """Torch engine is always available"""
        return True

    def register_expert(self, expert_id: int, expert_data: Dict[str, torch.Tensor]):
        """Register expert data (keep on CPU by default)"""
        # Ensure expert data is on CPU
        cpu_data = self.transfer_to_cpu(expert_id, expert_data)
        self.loaded_experts[expert_id] = cpu_data
        logger.debug(f"Registered expert {expert_id}")

    def load_expert(self, expert_id: int) -> Dict[str, torch.Tensor]:
        """Load expert to GPU"""
        if expert_id not in self.loaded_experts:
            raise ValueError(f"Expert {expert_id} not registered")

        cpu_data = self.loaded_experts[expert_id]
        gpu_data = self.transfer_to_gpu(expert_id, cpu_data)
        return gpu_data

    def is_loaded(self, expert_id: int) -> bool:
        """Check if expert is registered"""
        return expert_id in self.loaded_experts


class NixlTransferEngineBase(BaseTransferEngine):
    """Base class for NIXL-based transfer engines"""

    def __init__(self, device: torch.device):
        super().__init__(device)
        self.nixl_available = self._check_nixl_availability()

        if self.nixl_available:
            self._initialize_nixl()
        else:
            logger.warning("NIXL not available, falling back to Torch engine")

    def _check_nixl_availability(self) -> bool:
        """Check if NIXL is available"""
        try:
            import nixl._api
            import nixl._utils

            return True
        except ImportError:
            return False

    def _initialize_nixl(self):
        """Initialize NIXL agents"""
        from nixl._api import nixl_agent, nixl_agent_config

        # Create agents for CPU and GPU transfers
        agent_config = nixl_agent_config(backends=["UCX"])
        self.cpu_agent = nixl_agent(f"cpu_{uuid.uuid4()}", agent_config)
        self.gpu_agent = nixl_agent(f"gpu_{uuid.uuid4()}", agent_config)

        # Setup agent connection
        meta = self.cpu_agent.get_agent_metadata()
        self.remote_name = self.gpu_agent.add_remote_agent(meta)

        logger.info("NIXL agents initialized successfully")

    def is_available(self) -> bool:
        """Check if NIXL engine is available"""
        return self.nixl_available


class NixlTransferEngine(NixlTransferEngineBase):
    """
    Full NIXL-based transfer engine implementation
    Note: This is a simplified version, actual NIXL usage is different and more complex.
    """

    def __init__(self, device: torch.device, max_loaded_experts: int = 4):
        super().__init__(device)
        self.max_loaded_experts = max_loaded_experts
        self.registered_experts = {}  # expert_id -> cpu_memory_info
        self.gpu_memory_info = {}  # expert_id -> gpu_memory_info

        if not self.nixl_available:
            # Fallback to torch engine
            self.fallback_engine = TorchTransferEngine(device, max_loaded_experts)

    def transfer_to_gpu(
        self, expert_id: int, expert_data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Transfer expert to GPU using NIXL"""
        if not self.nixl_available:
            return self.fallback_engine.transfer_to_gpu(expert_id, expert_data)

        start_time = time.time()

        raise NotImplementedError("NIXL transfer_to_gpu not implemented")

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        transfer_time = time.time() - start_time
        total_size = sum(t.numel() * t.element_size() for t in expert_data.values())

        logger.debug(
            f"NIXL transfer to GPU: expert {expert_id}, "
            f"size={total_size/1e6:.1f}MB, time={transfer_time:.3f}s"
        )

        return

    def transfer_to_cpu(
        self, expert_id: int, expert_data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Transfer expert to CPU using NIXL"""
        if not self.nixl_available:
            return self.fallback_engine.transfer_to_cpu(expert_id, expert_data)

        start_time = time.time()

        # For now, use torch as NIXL implementation would be more complex
        cpu_data = {
            name: tensor.to("cpu", non_blocking=True)
            for name, tensor in expert_data.items()
        }

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        transfer_time = time.time() - start_time
        total_size = sum(t.numel() * t.element_size() for t in expert_data.values())

        logger.debug(
            f"NIXL transfer to CPU: expert {expert_id}, "
            f"size={total_size/1e6:.1f}MB, time={transfer_time:.3f}s"
        )

        return cpu_data

    def register_expert(self, expert_id: int, expert_data: Dict[str, torch.Tensor]):
        """Register expert with NIXL memory management"""
        if not self.nixl_available:
            return self.fallback_engine.register_expert(expert_id, expert_data)

        # Ensure data is on CPU for registration
        cpu_data = self.transfer_to_cpu(expert_id, expert_data)
        self.registered_experts[expert_id] = cpu_data

        logger.debug(f"Registered expert {expert_id} with NIXL")

    def load_expert(self, expert_id: int) -> Dict[str, torch.Tensor]:
        """Load expert to GPU"""
        if not self.nixl_available:
            return self.fallback_engine.load_expert(expert_id)

        if expert_id not in self.registered_experts:
            raise ValueError(f"Expert {expert_id} not registered")

        cpu_data = self.registered_experts[expert_id]
        gpu_data = self.transfer_to_gpu(expert_id, cpu_data)
        return gpu_data

    def is_loaded(self, expert_id: int) -> bool:
        """Check if expert is registered"""
        if not self.nixl_available:
            return self.fallback_engine.is_loaded(expert_id)

        return expert_id in self.registered_experts


def create_transfer_engine(
    device: torch.device, max_loaded_experts: int = 4, prefer_nixl: bool = False
) -> BaseTransferEngine:
    """Factory function to create the best available transfer engine"""

    if prefer_nixl:
        nixl_engine = NixlTransferEngine(device, max_loaded_experts)
        if nixl_engine.is_available():
            logger.info("Using NIXL transfer engine")
            return nixl_engine
        else:
            logger.info("NIXL not available, using Torch transfer engine")

    return TorchTransferEngine(device, max_loaded_experts)
