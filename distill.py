# 第四步：思维链蒸馏（核心步骤）

import torch  # 深度学习基础库：张量计算、自动求梯度、GPU 加速；训练/推理小模型的底座

from datasets import (  # HuggingFace Datasets：大规模数据集高效加载/切分/缓存，适合训练语料管理
    load_dataset,  # 按名称或本地文件构造数据集对象，支持 streaming、train/test 切分等
)

from transformers import (  # Transformers：主流大模型（LLM）统一接口与权重仓库
    AutoTokenizer,  # 根据模型名自动加载分词器；负责文本 ↔ token 的双向转换
    AutoModelForCausalLM,  # 根据模型名自动加载「因果语言模型」，用于自回归文本生成/续写
    TrainingArguments,  # 训练参数总控：batch 大小、学习率、epoch、日志/保存策略等
)

from trl import (  # TRL（Transformer Reinforcement Learning）：对话/SFT/对齐场景的高层训练封装
    SFTTrainer,  # Supervised Fine-Tuning 训练器：封装 Trainer + 特定 loss，简化指令微调/蒸馏代码
    DataCollatorForCompletionOnlyLM,  # 只对「答案部分」计算 loss 的数据整理器，适合指令 + 完成式数据
)

from peft import (  # PEFT：参数高效微调框架（如 LoRA），只训练少量参数以降低显存与成本
    LoraConfig,  # LoRA 配置对象：r、alpha、dropout、target modules 等，描述低秩适配的具体策略
)

# =============配置================
# 微调模型，来自huggingface的模型库
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
# 训练数据
DATA_FILE = "./data/thinking_and_answer_clear_result_data.json"
# 训练后模型，日志和检查点的存放位置
OUTPUT_DIR = "./qwen2.5_0.5b_instruct_distilled_checkpoint"

# 第一步：加载数据
dataset = load_dataset("json", data_files=DATA_FILE, split="train")
# 第二步：使用分词器
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
# 第三步：加载预训练模型
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.float16,
    low_cpu_mem_usage=False,
)
# 第四步：配置LoRA

peft_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=[
        "q_proj",
        "v_proj",
        "k_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)


# 第四步：格式化函数（只用 system+user 做 prompt，思维链+答案作为 completion）
def formatting_prompt_completion_func(batch):
    outputs = []
    for instruction, thinking, answer in zip(
        batch["instruction"], batch["thinking"], batch["output"]
    ):
        # 模型要学习的完整回答（思维链 + 最终答案）
        completion = "[思考过程]\n" + thinking + "\n\n[最终答案]\n" + answer

        # 只用 system + user 构造提示词
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": instruction},
        ]

        # 生成到 `<|im_start|>assistant\n` 为止的前缀
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        # 在最后一个 `<|im_start|>assistant\n` 后面接上我们想监督的 completion
        text = prompt + completion
        outputs.append(text)

    return outputs


# 第五步：核心步骤，指令微调SFT,我们的目的是让模型学会如何回答，所以此处掩盖掉用户问题的loss设置为-100
response_template = "<|im_start|>assistant\n"
collator = DataCollatorForCompletionOnlyLM(
    response_template, tokenizer=tokenizer
)
# 第六步：配置训练参数
traning_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    logging_steps=10,
    num_train_epochs=1,
    save_strategy="epoch",
    report_to="none",
)
# 第七步：开始训练
print("🚀 开始思维链蒸馏训练 (SFT)...")
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=traning_args,
    peft_config=peft_config,
    formatting_func=formatting_prompt_completion_func,
    data_collator=collator,
)
print("🚀 开始训练...")
trainer.train()
print(f"🎉 训练完成！保存适配器到 {OUTPUT_DIR}")

trainer.save_model(OUTPUT_DIR)
