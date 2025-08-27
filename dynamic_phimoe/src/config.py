from dataclasses import dataclass


@dataclass
class Config:
    """Configuration class for MoE model"""

    def __init__(self):
        self.base_model_name = "microsoft/Phi-tiny-MoE-instruct"
        self.per_layer_max_loaded = 16

        # Transfer configuration
        self.use_nixl = False
        self.prefer_nixl = False

        # Logging
        self.log_level = "INFO"
