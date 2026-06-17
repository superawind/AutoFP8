from datasets import load_dataset
from transformers import AutoTokenizer
import os
from auto_fp8 import AutoFP8ForCausalLM, BaseQuantizeConfig
import logging
logger = logging.getLogger()
logging.basicConfig(
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%d %H:%M:%S",
)

# /code/zhaoxudong03/GPTQModel/mytest_v2/data_qwen.json
os.environ['CUDA_VISIBLE_DEVICES'] = '3,4'
pretrained_model_dir = "/workspace/Qwen2.5-Coder-32B"
quantized_model_dir = "/workspace/data/data2136/zxd/Qwen2.5-Coder-32B-fp8-autofp8"

tokenizer = AutoTokenizer.from_pretrained(pretrained_model_dir, use_fast=True)
tokenizer.pad_token = tokenizer.eos_token

ds = load_dataset('json', data_files = ['/code/zhaoxudong03/GPTQModel/mytest_v2/data_qwen.json'], split='train')
# ds = ds.shuffle(seed=42).select(range(2048)) # 拼接过了
ds = ds.shuffle(seed=42)# 拼接过了
examples = [bs for bs in ds['text']]
examples = tokenizer(examples, padding=True, truncation=True, return_tensors="pt").to("cuda")
print(examples['input_ids'].shape)

quantize_config = BaseQuantizeConfig(
    quant_method="fp8",
    activation_scheme="dynamic",
    ignore_patterns=["re:.*lm_head"],
)

model = AutoFP8ForCausalLM.from_pretrained(
    pretrained_model_dir, quantize_config=quantize_config
)
model.quantize(examples)
model.save_quantized(quantized_model_dir)
