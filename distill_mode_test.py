# 测试微调模型的推理能力

from transformers import (  # Transformers：主流大模型（LLM）统一接口与权重仓库
    AutoModelForCausalLM,  # 根据模型名自动加载「因果语言模型」，用于自回归文本生成/续写
    AutoTokenizer,  # 根据模型名自动加载分词器；负责文本 ↔ token 的双向转换
)
import torch
from peft import PeftModel

# 微调模型
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
# 分词器
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
# 微调模型输出目录
OUTPUT_DIR = "./qwen2.5_0.5b_instruct_distilled_checkpoint"


# 第八步：测试微调模型
# 定义推理函数
def distill_model_test(model, tokenizer, question):
    # 定义推理函数
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": question},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.1)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


# 1. 准备测试问题
test_question = "三角形的底是8，高是3，求其面积是多少"
# 加载原始预训练模型
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.float16,
    low_cpu_mem_usage=False,
)
print(
    f"⚠️原始预训练模型回答：{distill_model_test(base_model, tokenizer, test_question)}"
)
# 加载训练好的LoRA增量权重模型
print("Loading LoRA adapters...")
distilled_model = PeftModel.from_pretrained(base_model, OUTPUT_DIR)
print("LoRA adapters loaded successfully")
print(
    f"🎉 微调模型回答：{distill_model_test(distilled_model, tokenizer, test_question)}"
)
