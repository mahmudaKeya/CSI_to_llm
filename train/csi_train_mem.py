# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
# Make it more memory efficient by monkey patching the LLaMA model with FlashAttn.

# Need to call this before importing transformers.
import os
# os.environ["TORCHDYNAMO_DISABLE"] = "1"
# print("🚫 TorchDynamo disabled:", os.environ.get("TORCHDYNAMO_DISABLE"))
from csi_llm.train.llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn

replace_llama_attn_with_flash_attn()

from csi_llm.train.train import train

# from train_test import train

if __name__ == "__main__":
    train()
