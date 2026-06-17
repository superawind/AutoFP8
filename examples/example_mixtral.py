from datasets import load_dataset
from transformers import AutoTokenizer

from auto_fp8 import AutoFP8ForCausalLM, BaseQuantizeConfig

pretrained_model_dir = "/workspace/zxd/agent3"
quantized_model_dir = "/code/zhaoxudong03/AutoFP8/results/Qwen1.5-7B--Instruct-v0.1-FP8"

tokenizer = AutoTokenizer.from_pretrained(pretrained_model_dir, use_fast=True)
tokenizer.pad_token = tokenizer.eos_token

ds = load_dataset("/code/zhaoxudong03/AutoFP8/datas/ultrachat_2k", split="train")
print(ds)
examples = [tokenizer.apply_chat_template(batch["messages"], tokenize=False) for batch in ds]
print(examples)
examples = tokenizer(examples, padding=True, truncation=True, return_tensors="pt").to("cuda")

print(examples)

# quantize_config = BaseQuantizeConfig(
#     quant_method="fp8",
#     activation_scheme="static",
#     ignore_patterns=["re:.*lm_head", "re:.*gate"],
# )

# model = AutoFP8ForCausalLM.from_pretrained(
#     pretrained_model_dir, quantize_config=quantize_config
# )
# model.quantize(examples)
# model.save_quantized(quantized_model_dir)
