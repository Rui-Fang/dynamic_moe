import sys

import torch
from loguru import logger
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from .config import Config
from .dynamic_inject import enable_dynamic_moe, get_dynamic_moe_stats

# Set up logger
logger.remove()

logger.add(
    sys.stderr,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> |\
        <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}\
            </cyan> - <level>{message}</level>",
    level="INFO",
    colorize=True,
)


def main():
    args = Config()
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_name,
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        torch_dtype="auto",
        trust_remote_code=True,
    )

    enable_dynamic_moe(model, per_layer_max_loaded=16, prefer_nixl=False)

    tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-tiny-MoE-instruct")

    messages = [
        {"role": "user", "content": "Who is the president of the United States?"},
    ]

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
    )

    generation_args = {
        "max_new_tokens": 100,
        "return_full_text": False,
        "do_sample": False,
    }

    output = pipe(messages, **generation_args)
    logger.info(f"Output: {output}")
    try:
        stats = get_dynamic_moe_stats(model)
        logger.info(f"Dynamic MoE stats: {stats}")

    except RuntimeError as e:
        logger.error(f"Error getting dynamic MoE stats: {e}")
        return
    # 'layers': [{'layer': 0, 'num_experts': 16, 'usage': [7, 15, 14, 6, 6, 3, 9, 6, 16, 16, 15, 16, 11, 5, 11, 11]}, {'layer': 1, 'num_experts': 16, 'usage': [17, 11, 11, 12, 14, 7, 18, 8, 10, 8, 8, 5, 8, 4, 19, 8]}, {'layer': 2, 'num_experts': 16, 'usage': [10, 13, 18, 5, 6, 14, 13, 8, 14, 1, 16, 7, 16, 5, 11, 11]}, {'layer': 3, 'num_experts': 16, 'usage': [2, 12, 9, 13, 19, 8, 17, 10, 12, 10, 3, 15, 4, 18, 9, 4]}, {'layer': 4, 'num_experts': 16, 'usage': [12, 17, 6, 16, 6, 4, 16, 3, 15, 16, 10, 18, 0, 6, 10, 10]}, {'layer': 5, 'num_experts': 16, 'usage': [21, 6, 4, 2, 15, 14, 13, 16, 4, 6, 11, 4, 10, 20, 16, 4]}, {'layer': 6, 'num_experts': 16, 'usage': [1, 22, 1, 22, 7, 26, 6, 16, 1, 11, 8, 13, 9, 15, 0, 8]}, {'layer': 7, 'num_experts': 16, 'usage': [1, 14, 16, 6, 7, 5, 12, 10, 15, 6, 13, 16, 21, 1, 13, 10]}, {'layer': 8, 'num_experts': 16, 'usage': [6, 7, 13, 8, 16, 20, 25, 14, 0, 1, 14, 7, 6, 11, 17, 1]}, {'layer': 9, 'num_experts': 16, 'usage': [27, 0, 4, 6, 7, 11, 14, 7, 0, 2, 28, 13, 8, 5, 20, 14]}, {'layer': 10, 'num_experts': 16, 'usage': [7, 11, 13, 10, 3, 0, 38, 2, 10, 1, 37, 0, 16, 0, 0, 14]}, {'layer': 11, 'num_experts': 16, 'usage': [10, 1, 7, 2, 4, 6, 11, 26, 24, 0, 4, 17, 31, 7, 3, 12]}, {'layer': 12, 'num_experts': 16, 'usage': [13, 20, 13, 5, 6, 2, 0, 0, 15, 10, 5, 14, 15, 11, 7, 29]}, {'layer': 13, 'num_experts': 16, 'usage': [10, 3, 8, 5, 6, 20, 13, 0, 0, 58, 0, 4, 4, 8, 20, 7]}, {'layer': 14, 'num_experts': 16, 'usage': [18, 4, 6, 4, 16, 1, 8, 4, 4, 21, 21, 15, 10, 12, 8, 16]}, {'layer': 15, 'num_experts': 16, 'usage': [2, 11, 12, 13, 1, 20, 0, 8, 2, 5, 9, 6, 4, 52, 20, 1]}, {'layer': 16, 'num_experts': 16, 'usage': [51, 2, 11, 5, 4, 11, 1, 9, 8, 13, 9, 7, 8, 18, 6, 5]}, {'layer': 17, 'num_experts': 16, 'usage': [8, 6, 36, 29, 3, 5, 10, 17, 11, 2, 1, 3, 2, 6, 12, 14]}, {'layer': 18, 'num_experts': 16, 'usage': [13, 3, 7, 4, 11, 8, 0, 2, 1, 0, 7, 9, 11, 22, 27, 42]}, {'layer': 19, 'num_experts': 16, 'usage': [12, 0, 0, 39, 5, 9, 2, 7, 2, 5, 3, 3, 35, 39, 3, 0]}, {'layer': 20, 'num_experts': 16, 'usage': [0, 2, 8, 11, 8, 2, 8, 1, 5, 3, 6, 16, 36, 46, 12, 2]}, {'layer': 21, 'num_experts': 16, 'usage': [8, 22, 5, 24, 6, 8, 10, 3, 3, 27, 11, 1, 15, 6, 15, 5]}, {'layer': 22, 'num_experts': 16, 'usage': [11, 2, 0, 8, 12, 15, 16, 0, 4, 22, 15, 4, 19, 15, 18, 6]}, {'layer': 23, 'num_experts': 16, 'usage': [7, 11, 14, 2, 1, 5, 0, 11, 15, 14, 30, 3, 13, 17, 24, 0]}, {'layer': 24, 'num_experts': 16, 'usage': [15, 2, 3, 18, 1, 10, 22, 0, 10, 10, 2, 32, 5, 8, 11, 16]}, {'layer': 25, 'num_experts': 16, 'usage': [11, 8, 48, 21, 13, 1, 7, 5, 7, 7, 4, 18, 1, 11, 0, 4]}, {'layer': 26, 'num_experts': 16, 'usage': [16, 3, 18, 13, 4, 8, 0, 0, 14, 28, 4, 15, 11, 7, 23, 2]}, {'layer': 27, 'num_experts': 16, 'usage': [3, 14, 7, 3, 12, 44, 1, 3, 9, 17, 14, 2, 1, 4, 5, 27]}, {'layer': 28, 'num_experts': 16, 'usage': [0, 3, 22, 18, 14, 5, 0, 5, 1, 13, 18, 14, 10, 13, 21, 12]}, {'layer': 29, 'num_experts': 16, 'usage': [33, 3, 1, 7, 16, 1, 4, 11, 14, 14, 26, 8, 8, 12, 8, 0]}, {'layer': 30, 'num_experts': 16, 'usage': [8, 3, 9, 6, 20, 11, 13, 7, 6, 12, 8, 11, 19, 11, 12, 12]}, {'layer': 31, 'num_experts': 16, 'usage': [10, 15, 2, 6, 3, 14, 16, 15, 37, 14, 2, 8, 3, 8, 1, 13]}]}
    # Plot the usage statistics
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    sns.set(style="whitegrid")
    layers = [layer["layer"] for layer in stats["layers"]]
    usage = [layer["usage"] for layer in stats["layers"]]
    num_experts = stats["layers"][0]["num_experts"]
    usage_array = np.array(usage)
    plt.figure(figsize=(12, 6))
    for i in range(num_experts):
        plt.plot(layers, usage_array[:, i], marker="o", label=f"Expert {i}")
    plt.title("Dynamic MoE Expert Usage per Layer")
    plt.xlabel("Layer")
    plt.ylabel("Usage Count")
    plt.xticks(layers)
    plt.legend(title="Experts", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.show()
    plt.savefig("dynamic_moe_usage.png")


if __name__ == "__main__":
    main()
