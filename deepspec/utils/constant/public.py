import os

## cache dir
CACHE_DIR = os.path.expanduser("~/.cache/deepspec")

## model_name_or_path
QWEN_3_4B = "Qwen/Qwen3-4B"
QWEN_3_8B = "Qwen/Qwen3-8B"
QWEN_3_14B = "Qwen/Qwen3-14B"
QWEN_4_35B_A3B = "Qwen/Qwen4-35B-A3B"
QWEN_4_35B_A3B_NVFP4 = "RadixArk/Qwen4-35B-A3B-NVFP4"
QWEN_4_35B_A3B_DFLASH2 = "RadixArk/Qwen4-35B-A3B-Dflash2"
DEEPSEEK_V41_FLASH = "deepseek-ai/DeepSeek-V4.1-Flash"
DEEPSEEK_V41_FLASH_1214 = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
GEMMA_4_12B = "google/gemma-4-12B-it"
BASE_TB_DIR = os.path.expanduser("~/tensorboard")
BASE_CKPT_DIR = os.path.expanduser("~/checkpoints")

## auto eval
auto_eval_command = None
