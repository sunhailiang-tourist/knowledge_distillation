# 第三步：验证微调数据（数据清洗）
import time
import json
import os
from model_api_config import qwen_api_config
from pydantic import BaseModel, Field
from dashscope import Generation
import dashscope
import ast

INPUT_FILE = "./data/math_questions_with_thinks_and_answer.json"
OUTPUT_FILE = "./data/error_with_thinks_and_answer.json"
CLEAR_DATA_FILE = "./data/thinking_and_answer_clear_result_data.json"
MODEL_NAME = "qwen-max"
BATCH_SIZE = 100
MODEL_API_KEY = qwen_api_config["API_KEY"]


# 数据结构
class ErrorItem(BaseModel):
    id: int = Field(description="题目id")
    reason: str = Field(
        description="简短解释为什么这道题是错的（例如：'计算错误，3+8应该是11，或'逻辑推导有误'）"
    )


class ReviewResult(BaseModel):
    ErrorItems: list[ErrorItem]


# 根据错误统计列表的id从records中删除错误的题目
def delete_error_records(error_records, records):
    for error_record in error_records:
        for record in records:
            if record["original_id"] == error_record["id"]:
                records.remove(record)
    return records


# 核心功能函数,注意只返回错误的题目
def process_batch_with_retry(batch_data, batch_index, max_retries=3):
    # 构造当前批次的Prompt
    batch_content_str = ""
    for item in batch_data:
        record_str = (
            f"ID: {item['original_id']}\n"
            f"Question: {item['data'].get('instruction')}\n"
            f"Thinking: {item['data'].get('thinking')}\n"
            f"Answer: {item['data'].get('output')}\n"
            f"==============\n"
        )
        batch_content_str += record_str
    # 构造Prompt
    prompt = (
        "你是一位资深的小学数学老师，请仔细检查以下数学题的题目即【instruction】，思考过程即【thinking】和最终答案【output】是否正确。"
        "任务要求:\n"
        "1. 如果题目完全正确，即题意，思考过程，答案都正确，忽略它\n"
        "2. 如果有错，请记录其id,并用简短的中文说明错误原因，例如：'题目错误，计算错误，3+8应该是11'，'逻辑推导有误'，'答案错误:正确答案是11'等\n"
        "3. 在检查过程中要求仔细阅读题目，思考过程，答案，不要漏掉任何一步，否则可能会漏掉错误。\n"
        "4. 经过严谨的阅读与审核，也不要将原本是正确的题目误判为错误的题目。\n"
        "3. 严格按照定义的JSON格式返回结果\n"
        "\n"
        "以下是本批次待检查的题目：\n"
        f"{batch_content_str}"
        "输出格式必须是一个对象数组,每个对象包含'id'和'reason'两个字段"
        "例如: [{'id': 1, 'reason': '计算错误，3+8应该是11'}, {'id': 2, 'reason': '逻辑推导有误'},{'id': 3, 'reason': '答案错误，正确答案是11'}]"
    )
    # 初始等待时间5s
    wait_time = 5
    for attempt in range(max_retries):
        try:
            response = Generation.call(
                model=MODEL_NAME,
                prompt=prompt,
                temperature=0.1,
            )
            print("模型返回的数据", response)
            if response.output and hasattr(response.output, "text"):
                text_content = response.output.text
                print("模型返回的文本内容", text_content)
                text_content = (
                    text_content.replace("```json", "")
                    .replace("```", "")
                    .strip()
                )
                # 模型可能返回 Python 字面量格式（单引号），用 literal_eval；标准 JSON 用 loads
                try:
                    review_result = json.loads(text_content)
                    print("模型返回的JSON内容", review_result)
                except json.JSONDecodeError:
                    review_result = ast.literal_eval(text_content)
                    print("模型返回的Python字面量内容", review_result)
                return review_result
            else:
                print(f"⚠️ 第{batch_index}批次返回无法解析，正在重试...")
        except Exception as e:
            print(
                f"⚠️第{batch_index}批数据发生错误（尝试：{attempt+1}/{max_retries}）:{e}"
            )
            if "503" in str(e) or "429" in str(e):
                print(f"======服务器繁忙，休息{wait_time}======")
                time.sleep(wait_time)
                # 指数退避
                wait_time *= 2
            else:
                time.sleep(2)
    print(f"第{batch_index}批数据，彻底失败，跳过这批数据")
    return []


def main():
    dashscope.api_key = MODEL_API_KEY
    dashscope.base_http_api_url = "https://dashscope.aliyuncs.com/api/v1"
    # 读取数据
    if not os.path.exists(INPUT_FILE):
        print(f"找不到文件{INPUT_FILE}")
        return
    print(f"正在读取文件{INPUT_FILE}")
    # 数据结构存储为：{"original_id":1,data:{}}
    records = []
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for index, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            # 解析json,绑定原始id
            try:
                json_obj = json.loads(line)
                record = {"original_id": index, "data": json_obj}
                records.append(record)
            except:
                continue
    total_count = len(records)
    print(f"总共读取了{total_count}条数据")
    print(
        f"开始处理数据，每批数据{BATCH_SIZE}条，共需要处理{total_count//BATCH_SIZE}批"
    )
    # 处理数据
    error_records = []
    for i in range(0, total_count, BATCH_SIZE):
        batch = records[i : i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        print(
            f"正在处理第{batch_num}批数据(ID:{batch[0]['original_id']}-{batch[-1]['original_id']})"
        )
        # 调用处理函数，该函数只返回错误的题目
        batch_error_records = process_batch_with_retry(batch, batch_num)
        if batch_error_records:
            print(
                f"第{batch_num}批数据有{len(batch_error_records)}个错误，添加到错误记录中"
            )
            # 将错误的题目添加到错误记录中
            error_records.extend(batch_error_records)
        else:
            print(f"第{batch_num}批数据没有错误...")
        time.sleep(5)
    # 最终汇总与数据保存
    print("-" * 40)
    error_records.sort(key=lambda x: x["id"])  # 按id排序
    if not error_records:
        print("🎆检查完成，没有发现错误数据")
    else:
        print(f"🎆检查完成，发现{len(error_records)}个错误数据")
        # 转化为字典列表
        save_data = [item for item in error_records]
        # 保存错误数据
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)
        print(f"数据清洗发现的错误数据已经全部存储到{OUTPUT_FILE}")
        # 根据错误统计列表的id从records中删除错误的题目
        records = delete_error_records(error_records, records)
        print(f"删除错误数据后，剩余{len(records)}条数据")
        # 保存剩余数据
        with open(CLEAR_DATA_FILE, "w", encoding="utf-8") as f:
            for record in records:
                json.dump(record["data"], f, ensure_ascii=False)
                f.write("\n")
        print(f"剩余符合要求的数据已经全部存储到{INPUT_FILE}")


if __name__ == "__main__":
    main()
