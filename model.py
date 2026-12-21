"""
LoRA Fine-Tune a Tiny Chat Model with Unsloth

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_base_model_and_tokenizer
from unsloth import FastLanguageModel
def load_base_model_and_tokenizer(model_name='unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit', max_seq_length=256):
    """Load a 4-bit quantized causal LM and its tokenizer via Unsloth.

    Returns:
        (model, tokenizer)
    """
    # TODO: call FastLanguageModel.from_pretrained with 4-bit loading and return (model, tokenizer)
    # pass
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = max_seq_length,
        load_in_4bit = True,  # 开启4bit加载，这里模型本身就是bnb 4bit版本，写上更规范
    )
    return model, tokenizer

# Step 2 - count_total_parameters
def count_total_parameters(model):
    """Return the total number of parameters in `model` as a Python int."""
    total = 0
    for p in model.parameters():
        total += p.numel()
    return total

# Step 3 - is_model_4bit_quantized
import bitsandbytes as bnb

def is_model_4bit_quantized(model):
    """Return True if any submodule of `model` is a bitsandbytes 4-bit linear layer."""
    for submodule in model.modules():
        if isinstance(submodule, bnb.nn.Linear4bit):
            return True
    return False

# Step 4 - ensure_pad_token
def ensure_pad_token(tokenizer):
    """Guarantee tokenizer.pad_token is not None; fall back to eos_token."""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

# Step 5 - get_lora_target_modules
def get_lora_target_modules():
    # attention projection + mlp projection
    return ["q_proj", "k_proj", "v_proj", "o_proj"]

# Step 6 - attach_lora_adapters
from unsloth import FastLanguageModel

def attach_lora_adapters(model, r=8, lora_alpha=16, target_modules=None):
    """Wrap the base model with LoRA adapters and return the PEFT model."""
    if target_modules is None:
        target_modules = get_lora_target_modules()

    peft_model = FastLanguageModel.get_peft_model(
        model,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=0,          # unsloth 常用 0，速度更快
        bias="none",
        random_state=3407,
        use_gradient_checkpointing="unsloth",
        target_modules=target_modules,
    )
    return peft_model

# Step 7 - count_trainable_parameters
def count_trainable_parameters(model):
    """Return the number of trainable parameters in `model`."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Step 8 - trainable_fraction
def trainable_fraction(trainable_count, total_count):
    """Return the fraction of parameters that are trainable."""
    if total_count == 0:
        return 0.0
    return trainable_count / total_count

# Step 9 - build_instruction_examples
def build_instruction_examples():
    """Return a small list of {'instruction', 'response'} dicts for SFT."""
    examples = [
        {
            "instruction": "解释什么是 Python 列表推导式",
            "response": "列表推导式是 Python 快速生成列表的简写方式，格式一般是 [表达式 for 变量 in 可迭代对象]。例如 [x*2 for x in range(5)] 会生成 [0, 2, 4, 6, 8]。"
        },
        {
            "instruction": "写一个函数计算两个数的和",
            "response": "```python\ndef add(a, b):\n    return a + b\n```"
        },
        {
            "instruction": "什么是机器学习？",
            "response": "机器学习是人工智能的一个分支，让计算机从数据里自动学习规律，而不是只依靠硬编码的规则，用来做预测、分类等任务。"
        }
    ]
    return examples

# Step 10 - format_instruction_example
def format_instruction_example(example):
    instruction = example.get("instruction", "")
    response = example.get("response", "")
    return f"### Instruction:\n{instruction}\n\n### Response:\n{response}"

# Step 11 - format_all_examples (not yet solved)
# TODO: implement

# Step 12 - build_text_dataset (not yet solved)
# TODO: implement

# Step 13 - tokenize_text (not yet solved)
# TODO: implement

# Step 14 - count_tokens (not yet solved)
# TODO: implement

# Step 15 - build_training_arguments (not yet solved)
# TODO: implement

# Step 16 - build_sft_trainer (not yet solved)
# TODO: implement

# Step 17 - run_sft_training (not yet solved)
# TODO: implement

# Step 18 - switch_to_inference_mode (not yet solved)
# TODO: implement

# Step 19 - build_chat_prompt (not yet solved)
# TODO: implement

# Step 20 - generate_reply (not yet solved)
# TODO: implement

