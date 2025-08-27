"""
Expert Manager for MoE Model
============================

Manages expert lifecycle, loading, and caching for MoE models with dynamic loading.
"""

import gc
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
from loguru import logger

from .cache_manager import LRUCacheManager
from .transfer_engine import BaseTransferEngine, create_transfer_engine


class ExpertManager:
    """Manages expert loading and caching for MoE models"""

    def __init__(
        self, device: torch.device, max_loaded_experts: int = 4, use_nixl: bool = False
    ):
        """
        Args:
            device: Target device for expert computation
            max_loaded_experts: Maximum number of experts to keep in GPU memory
            use_nixl: Whether to prefer NIXL for transfers
        """
        self.device = device
        self.max_loaded_experts = max_loaded_experts

        # Initialize transfer engine
        self.transfer_engine = create_transfer_engine(
            device=device, max_loaded_experts=max_loaded_experts, prefer_nixl=use_nixl
        )

        # Initialize cache manager
        self.cache = LRUCacheManager(max_loaded_experts, device)

        # Expert storage
        self.expert_templates = {}  # expert_id -> template parameters (CPU)
        self.expert_metadata = {}  # expert_id -> metadata (shape, dtype info)

        # Threading for async operations
        self._lock = threading.RLock()
        self._loading_experts = set()  # Currently loading expert IDs

        logger.info(
            f"Initialized ExpertManager with {max_loaded_experts} max experts on {device}"
        )

    def register_expert(
        self, expert_id: int, expert_params: Dict[str, torch.Tensor]
    ) -> None:
        """Register an expert's parameters for dynamic loading"""
        with self._lock:
            # Store expert template on CPU
            cpu_params = {
                name: param.detach().cpu().clone()
                for name, param in expert_params.items()
            }

            self.expert_templates[expert_id] = cpu_params

            # Store metadata for quick access
            self.expert_metadata[expert_id] = {
                name: {
                    "shape": param.shape,
                    "dtype": param.dtype,
                    "size_bytes": param.numel() * param.element_size(),
                }
                for name, param in cpu_params.items()
            }

            # Register with transfer engine
            self.transfer_engine.register_expert(expert_id, cpu_params)

            logger.debug(f"Registered expert {expert_id}")

    def get_expert(self, expert_id: int) -> Dict[str, torch.Tensor]:
        """Get expert parameters, loading to GPU if necessary"""
        with self._lock:
            if expert_id not in self.expert_templates:
                raise ValueError(f"Expert {expert_id} not registered")

            # Check cache first
            cached_params = self.cache.get(expert_id)
            if cached_params is not None:
                return cached_params

            # Load expert to GPU
            return self._load_expert_to_gpu(expert_id)

    def _load_expert_to_gpu(self, expert_id: int) -> Dict[str, torch.Tensor]:
        """Internal method to load expert to GPU"""
        if expert_id in self._loading_experts:
            # Another thread is loading this expert, wait
            while expert_id in self._loading_experts:
                time.sleep(0.001)
            # Check cache again after waiting
            cached_params = self.cache.get(expert_id)
            if cached_params is not None:
                return cached_params

        try:
            self._loading_experts.add(expert_id)

            # Load expert using transfer engine
            gpu_params = self.transfer_engine.load_expert(expert_id)

            # Add to cache
            self.cache.put(expert_id, gpu_params)

            logger.debug(f"Loaded expert {expert_id} to GPU")
            return gpu_params

        finally:
            self._loading_experts.discard(expert_id)

    def preload_experts(self, expert_ids: List[int]) -> None:
        """Preload multiple experts asynchronously"""

        def preload_worker():
            for expert_id in expert_ids:
                if not self.cache.contains(expert_id):
                    try:
                        self.get_expert(expert_id)
                    except Exception as e:
                        logger.warning(f"Failed to preload expert {expert_id}: {e}")

        thread = threading.Thread(target=preload_worker, daemon=True)
        thread.start()
        logger.debug(f"Started preloading experts: {expert_ids}")

    def evict_expert(self, expert_id: int) -> bool:
        """Manually evict an expert from GPU cache"""
        with self._lock:
            return self.cache.remove(expert_id)

    def is_expert_loaded(self, expert_id: int) -> bool:
        """Check if expert is currently loaded in GPU cache"""
        return self.cache.contains(expert_id)

    def get_loaded_experts(self) -> Set[int]:
        """Get set of currently loaded expert IDs"""
        return set(self.cache.cache.keys())

    def get_stats(self) -> Dict[str, Any]:
        """Get manager statistics"""
        cache_stats = self.cache.get_stats()

        return {
            "registered_experts": len(self.expert_templates),
            "loading_experts": len(self._loading_experts),
            "cache_stats": cache_stats,
            "transfer_engine": type(self.transfer_engine).__name__,
        }

    def clear_cache(self) -> None:
        """Clear all cached experts"""
        with self._lock:
            self.cache.clear()
            logger.info("Cleared expert cache")

    def get_expert_info(self, expert_id: int) -> Optional[Dict[str, Any]]:
        """Get information about a specific expert"""
        if expert_id not in self.expert_metadata:
            return None

        return {
            "expert_id": expert_id,
            "metadata": self.expert_metadata[expert_id],
            "is_loaded": self.is_expert_loaded(expert_id),
            "total_params": sum(
                (
                    info["shape"].numel()
                    if hasattr(info["shape"], "numel")
                    else torch.tensor(info["shape"]).numel()
                )
                for info in self.expert_metadata[expert_id].values()
            ),
            "total_size_mb": sum(
                info["size_bytes"] for info in self.expert_metadata[expert_id].values()
            )
            / 1e6,
        }
