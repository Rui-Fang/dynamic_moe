from dataclasses import dataclass, field


@dataclass
class Config:
    """Configuration for the simple test."""

    num_layers: int = field(
        default=10, metadata={"help": "Number of transformer layers."}
    )
    d_model: int = field(default=2048, metadata={"help": "Dimension of the model."})
    nhead: int = field(default=8, metadata={"help": "Number of attention heads."})
    batch_size: int = field(default=2048, metadata={"help": "Batch size for training."})
    seq_len: int = field(
        default=128, metadata={"help": "Sequence length for input data."}
    )
