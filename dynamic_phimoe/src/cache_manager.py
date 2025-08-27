"""
Cache Manager for MoE Expert Loading
====================================

Implements LRU cache management for GPU-loaded experts to prevent memory overflow.
"""

import gc
import time
from collections import OrderedDict
from typing import Dict, Optional, Set, Any
import torch
from loguru import logger

import time
from collections import OrderedDict
from typing import Dict, Optional, Set, Any
import torch
from loguru import logger


class LRUCacheManager:
    """LRU Cache manager for GPU-loaded experts"""

    def __init__(self, max_size: int, device: torch.device):
        """
        Args:
            max_size: Maximum number of experts to keep in GPU memory
            device: Target GPU device
        """
        self.max_size = max_size
        self.device = device
        self.cache = OrderedDict()  # expert_id -> expert_data
        self.access_times = {}  # expert_id -> last_access_time
        self.memory_usage = 0  # Total memory usage in bytes

        logger.info(
            f"Initialized LRU cache with max_size={max_size} on device={device}"
        )

    def get(self, expert_id: int) -> Optional[Dict[str, torch.Tensor]]:
        """Get expert from cache, updating access time"""
        if expert_id in self.cache:
            # Move to end (most recently used)
            expert_data = self.cache.pop(expert_id)
            self.cache[expert_id] = expert_data
            self.access_times[expert_id] = time.time()

            logger.debug(f"Cache hit for expert {expert_id}")
            return expert_data

        logger.debug(f"Cache miss for expert {expert_id}")
        return None

    def put(self, expert_id: int, expert_data: Dict[str, torch.Tensor]) -> None:
        """Add expert to cache, evicting if necessary"""
        # Calculate memory size
        expert_size = sum(
            tensor.numel() * tensor.element_size() for tensor in expert_data.values()
        )

        # Remove if already exists
        if expert_id in self.cache:
            self.remove(expert_id)

        # Evict least recently used items if cache is full
        while len(self.cache) >= self.max_size:
            self._evict_lru()

        # Add new expert
        self.cache[expert_id] = expert_data
        self.access_times[expert_id] = time.time()
        self.memory_usage += expert_size

        logger.debug(
            f"Cached expert {expert_id}, memory usage: {self.memory_usage / 1e6:.1f}MB"
        )

    def remove(self, expert_id: int) -> bool:
        """Remove expert from cache"""
        if expert_id in self.cache:
            expert_data = self.cache.pop(expert_id)
            self.access_times.pop(expert_id)

            # Calculate and subtract memory usage
            expert_size = sum(
                tensor.numel() * tensor.element_size()
                for tensor in expert_data.values()
            )
            self.memory_usage -= expert_size

            # Move tensors to CPU and clear GPU memory
            for tensor in expert_data.values():
                if tensor.is_cuda:
                    tensor.cpu()

            # Force garbage collection and clear GPU cache
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            logger.debug(f"Removed expert {expert_id} from cache")
            return True
        return False

    def _evict_lru(self) -> None:
        """Evict least recently used expert"""
        if not self.cache:
            return

        # Get least recently used expert (first in OrderedDict)
        lru_expert_id = next(iter(self.cache))
        self.remove(lru_expert_id)
        logger.debug(f"Evicted LRU expert {lru_expert_id}")

    def contains(self, expert_id: int) -> bool:
        """Check if expert is in cache"""
        return expert_id in self.cache

    def clear(self) -> None:
        """Clear all cached experts"""
        # Move all tensors to CPU first
        for expert_data in self.cache.values():
            for tensor in expert_data.values():
                if tensor.is_cuda:
                    tensor.cpu()

        self.cache.clear()
        self.access_times.clear()
        self.memory_usage = 0

        # Force garbage collection and clear GPU cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("Cleared all cached experts")

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return {
            "size": len(self.cache),
            "max_size": self.max_size,
            "memory_usage_mb": self.memory_usage / 1e6,
            "cached_experts": list(self.cache.keys()),
        }
