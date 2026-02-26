# 白盒蒸馏
# 白盒蒸馏的特点是：蒸馏信号在模型内部，可以访问模型内部的权重和参数，从而可以进行更精细的蒸馏。
# 白盒蒸馏的优点是：蒸馏信号在模型内部，可以进行更精细的蒸馏，从而可以得到更好的蒸馏效果。
# 白盒蒸馏的缺点是：蒸馏信号在模型内部，需要访问模型内部的权重和参数，从而需要更多的计算资源。
# 白盒蒸馏的适用场景是：当教师模型和学生模型都是同一个模型时，可以进行白盒蒸馏。
# 白盒蒸馏的实现方式是：通过访问模型内部的权重和参数，从而可以进行更精细的蒸馏。

import sys
import os
from download_model_from_huggingface import (
    download_teacher_model_from_huggingface,
    download_student_model_from_huggingface,
)
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
)
from trl import DataCollatorForCompletionOnlyLM


# 第一步先去匹配老师模型和学生模型的词表大小是否对应同一个词表
TEACHER_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
STUDENT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

print(f"正在加载老师模型: {TEACHER_MODEL_ID}")
print(f"正在加载学生模型: {STUDENT_MODEL_ID}")
# 从本地加载分词器
teacher_tokenizer = AutoTokenizer.from_pretrained(
    TEACHER_MODEL_ID, trust_remote_code=True
)
student_tokenizer = AutoTokenizer.from_pretrained(
    STUDENT_MODEL_ID, trust_remote_code=True
)

# 确保pad_token存在
if teacher_tokenizer.pad_token is None:
    teacher_tokenizer.pad_token = teacher_tokenizer.eos_token
if student_tokenizer.pad_token is None:
    student_tokenizer.pad_token = student_tokenizer.eos_token

# 核心检查：白盒蒸馏要求老师的词汇表大小和学生模型的词汇表大对应同一个词表
if teacher_tokenizer.vocab_size != student_tokenizer.vocab_size:
    print(
        f"【错误】:老师的词表大小{teacher_tokenizer.vocab_size}和学生模型的词表大小{student_tokenizer.vocab_size}不对应同一个词表"
    )
    print("老师模型和学生模型的logits不能直接对齐，无法白盒蒸馏，退出！")
    # 退出程序
    sys.exit(1)
else:
    print(
        f"老师模型和学生模型的词表大小{teacher_tokenizer.vocab_size}对应同一个词表"
    )
    print("可以进行白盒蒸馏")

# 第二步去下载老师模型和学生模型
BASE_DIR = "./huggingface_models"
TEACHER_MODEL_PATH = os.path.join(BASE_DIR, "Qwen3-4B-Instruct-2507")
STUDENT_MODEL_PATH = os.path.join(BASE_DIR, "Qwen2.5-0.5B-Instruct")
download_teacher_model_from_huggingface(TEACHER_MODEL_PATH)
download_student_model_from_huggingface(STUDENT_MODEL_PATH)

# 第三步：核心蒸馏逻辑

# 训练超参数
MAX_LENGTH = 1024
# 温度
TEMPERATURE = 2.0
# 平衡系数：0.5份的努力去对齐标准答案，0.5份的努力去模仿老师的思考方式
ALPHA = 0.5
# 批量大小
BATCH_SIZE = 2
# 梯度累积步数，小批量训练时，需要累积梯度，然后一次性更新权重
GRADIENT_ACCUMULATION_STEPS = 4
# 训练轮数
EPOCHS = 3

# 重新验证老师模型和学生模型的词表大小是否对应同一个词表
# 此处因为上面已经验证过，所以这里不需要再验证

# 数据处理
DATA_FILE = "./data/thinking_and_answer_clear_result_data.json"
dataset = load_dataset("json", data_files=DATA_FILE, split="train")
print(f"加载训练数据完成，数据集大小为{len(dataset)}")


def process_func(example):
    # 1. 拼接文本
    combined_content = f"[思考过程]\\n{example['thinking']}\\n\\n[最终答案]\\n{example['output']}"
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": example["instruction"]
            + ("\\n" + example["input"] if example.get("input") else ""),
        },
        {"role": "assistant", "content": combined_content},
    ]
    # 2. 转字符串
    text = teacher_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    # 3. 转换为数字
    tokenized = teacher_tokenizer(text, max_length=MAX_LENGTH, truncation=True)
    return tokenized


print("处理数据中 (Tokenizing)...")
tokenized_dataset = dataset.map(
    process_func, remove_columns=dataset.column_names
)
# collator设置
response_template = "<|im_start|>assistant\n"
collator = DataCollatorForCompletionOnlyLM(
    response_template=response_template,
    tokenizer=teacher_tokenizer,
    mlm=False,
)

# 加载模型
# 老师模型不训练，可以是 FP16 甚至 Int4，没问题
print(f"加载老师模型: {TEACHER_MODEL_PATH}")
teacher_model = AutoModelForCausalLM.from_pretrained(
    TEACHER_MODEL_PATH,
    device_map="auto",
    dtype=torch.float16,
    trust_remote_code=True,
)
# 切换到评估模式
teacher_model.eval()
# 冻结老师模型的参数
for param in teacher_model.parameters():
    param.requires_grad = False

# 加载学生模型
# 学生模型必须用 float32 加载，或者不写 torch_dtype (默认就是 float32)
print(f"加载学生模型: {STUDENT_MODEL_PATH}")
student_model = AutoModelForCausalLM.from_pretrained(
    STUDENT_MODEL_PATH,
    device_map="auto",
    dtype=torch.float32,
    trust_remote_code=True,
)


# 自定义 Trainer (带维度对齐)
class KDTrainer(Trainer):

    def __init__(self, teacher_model, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        # 1. 学生前向,得到学生模型的logits
        student_outputs = model(**inputs)
        student_logits = student_outputs.logits
        # 2. 老师前向,得到老师模型的logits,不计算梯度
        with torch.no_grad():
            teacher_outputs = self.teacher_model(**inputs)
            teacher_logits = teacher_outputs.logits
        # 3. 维度对齐,解决学生模型和老师模型词表大小不一致的问题
        if student_logits.shape[-1] != teacher_logits.shape[-1]:
            min_dim = min(student_logits.shape[-1], teacher_logits.shape[-1])
            student_logits = student_logits[..., :min_dim]
            teacher_logits = teacher_logits[..., :min_dim]
        # 4. 计算 KD Loss
        # KL 散度：这是用来衡量两个概率分布（学生预测的分布 vs 老师预测的分布）有多大差异的数学工具。
        # 目标：让学生的概率分布尽可能趋近于老师的分布。
        # 问题1：为什么学生是 log_softmax 而老师是 softmax？
        # 这是 PyTorch nn.KLDivLoss 接口的特殊要求：
        #   输入（Input）：要求是 Log 概率（所以学生用 log_softmax）。
        #   目标（Target）：要求是普通概率（所以老师用 softmax）。
        # 问题2：为什么要乘以 (TEMPERATURE ** 2)？
        # 这是一个梯度补偿机制。当你把 Logits 除以T时，反向传播计算出来的梯度数值会缩小 1/T^2 倍。
        # 为了让 KD Loss 的梯度大小和 CE Loss 在同一个数量级，不让它变得太小而被忽略，所以人为乘回T^2
        loss_fct = torch.nn.KLDivLoss(reduction="batchmean")
        loss_kd = loss_fct(
            F.log_softmax(student_logits / TEMPERATURE, dim=-1),
            F.softmax(teacher_logits / TEMPERATURE, dim=-1),
        ) * (TEMPERATURE**2)
        # CE Loss让学生学会：这道题答案是 "12"。
        # KD Loss让学生学会：为什么老师在算出 "12" 之前，对 "10" 或 "15" 也有过一点点概率的侧重（可能是中间步骤的近似）。
        loss_ce = (
            student_outputs.loss
        )  # 普通的交叉熵损失，即答案的损失，让模型学会正确回答
        # 总损失 = ALPHA * CE Loss + (1 - ALPHA) * KD Loss
        # ALPHA = 0.5 表示 0.5 份的努力去对齐标准答案，0.5 份的努力去模仿老师的思考方式
        # 1 - ALPHA = 0.5 表示 0.5 份的努力去对齐标准答案，0.5 份的努力去模仿老师的思考方式
        # 所以总损失 = 0.5 * CE Loss + 0.5 * KD Loss
        # 所以总损失 = 0.5 * (CE Loss + KD Loss)
        # 所以总损失 = 0.5 * (CE Loss + KD Loss)
        total_loss = ALPHA * loss_ce + (1 - ALPHA) * loss_kd
        return (total_loss, student_outputs) if return_outputs else total_loss


# 训练

# 所谓混合精度就是计算时用高精度，存放到显存中的用低精度
training_args = TrainingArguments(
    output_dir="./white_qwen2.5_0.5b_instruct_distilled_checkpoint",  # 模型输出路径
    overwrite_output_dir=True,  # 是否覆盖输出目录
    num_train_epochs=EPOCHS,  # 训练轮数
    per_device_train_batch_size=BATCH_SIZE,  # 批量大小
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,  # 梯度累积步数
    learning_rate=2e-5,  # 学习率
    logging_steps=10,  # 日志打印频率
    save_strategy="epoch",  # 模型保存策略
    fp16=True,  # 开启混合精度,此时需要学生模型是 FP32， 省显存、提速度、防溢出。
    report_to="none",  # 报告工具集成
    remove_unused_columns=True,  # 删除不需要的列，节省显存
)
# 创建训练器
trainer = KDTrainer(
    teacher_model=teacher_model,  # 老师模型
    model=student_model,  # 学生模型
    args=training_args,  # 训练参数
    train_dataset=tokenized_dataset,  # 训练数据集
    data_collator=collator,  # 数据整理器
    tokenizer=teacher_tokenizer,  # 分词器
)

print(">>> 开始训练...")
# torch.cuda.empty_cache() # 清空显存，防止显存不足,如果在mps上训练，则不需要清空显存
trainer.train()
print(">>> 训练完成...")
print(">>> 保存模型...")
trainer.save_model(
    "./white_qwen2.5_0.5b_instruct_distilled_checkpoint/final_model"
)  # 这个地址，后续推理时需要用到
print(">>> 完成！")
