# 第二步：获取大模型的思考过程和答案
import requests
import json
import os

OLLAMA_BASE_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_MODEL = "qwen3:4b"

# 输入文件
INPUT_FILE = "./data/math_questions.json"
# 输出文件
OUTPUT_FILE = "./data/math_questions_with_thinks_and_answer.json"


# 蒸馏数据
# 调用ollama模型获取思维链和答案，蒸馏数据
def distill_knowledge_local(question):
    # 调用ollama模型获取思维链和答案
    prompt = f"""你是一位精通小学数学的，严格的数学老师。请解决下面的数学问题.
    问题:{question}
    请严格按照以下JSON格式输出，禁止输出标注JSON之外的任何内容
    {{
        "instruction": "{question}",
        "thinking":"这里写下详细的、分步骤的推理过程，先分析再计算"
        "output":"这里写下精简答案（只写结果）"
    }}
    """
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "num_ctx": 4096,
            "temperature": 0.1,
        },
    }
    try:
        response = requests.post(OLLAMA_BASE_URL, json=payload, timeout=60)
        response.raise_for_status()
        content = response.json().get("thinking", "")
        print("模型响应内容:", content)
        if "thinking" in content:

            content_json = json.loads(content)
            # 清洗以下数据，防止带```json
            raw_text = (
                content_json.get("thinking", "")
                .replace("```json", "")
                .replace("```", "")
                .strip()
            )
            # 清洗后的数据赋值给content_json
            content_json["thinking"] = raw_text

            print("清洗后的数据:", content_json)
            try:

                print("能走到这里不:", content_json)
                # 检查一下必要字段是否存在，不在的话返回None
                if (
                    "instruction" not in content_json
                    or "thinking" not in content_json
                    or "output" not in content_json
                ):
                    print(f"调用ollama模型获取思维链和答案失败: {raw_text}")
                    return None
                return content_json

            except json.JSONDecodeError:
                print(f"调用ollama模型获取思维链和答案失败: {raw_text[:50]}")
                return None
        return None
    except Exception as e:
        print(f"API请求失败,请求参数: {payload},错误信息: {e}")
        return None


def main():
    # 读取输入文件，先判断是否存在
    if not os.path.exists(INPUT_FILE):
        print(f"输入文件不存在: {INPUT_FILE}")
        return
    print(f"正在读取: {INPUT_FILE}...")
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        source_data = json.load(f)
        question_list = source_data.get("questions", source_data)
    total = len(question_list)
    print(f"总加载了{total}道题目，正在准备处理...")

    success_count = 0
    # 打开输出文件，处理一条记录就写入一条记录，防止数据丢失
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for index, question in enumerate(question_list):
            question_content = question.get("content", "")
            question_grade = question.get("grade", "")
            if not question_content:
                print(f"第{index+1}道题目内容为空，跳过")
                continue
            # 打印正在思考的题目
            print(f"[{index+1}/{total}] 正在思考: {question_content[:20]}...")
            # 调用模型获取思维链和答案
            result_json = distill_knowledge_local(question_content)
            print("模型最终产出的数据:", result_json)

            if result_json:
                final_entry = {
                    "grade": question_grade,
                    "instruction": result_json.get(
                        "instruction", question_content
                    ),
                    "input": "",
                    "thinking": result_json.get("thinking", ""),
                    "output": result_json.get("output", ""),
                }
                # 写入输出文件
                json.dump(final_entry, f, ensure_ascii=False)
                f.write("\n")
                f.flush()
                success_count += 1
                print(f"完成，思考：{result_json.get('thinking', '')[:50]}...")
            else:
                print(f"第{index+1}道题目处理失败，跳过")

    print(
        f"处理完成，成功处理了{success_count}道题目，失败了{total-success_count}道题目"
    )
    print(f"输出文件: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
