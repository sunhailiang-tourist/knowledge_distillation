# 第一步：先获取微调的数据
# 通过gemini获取1000到数学题
# conda install google-genai
import ast
import json
import time
from pydantic import BaseModel, Field

# from google import genai
# from google.genai import types
from model_api_config import gemini_api_config, qwen_api_config
from dashscope import Generation
import dashscope


# 定义模具
class SimpleQuestion(BaseModel):
    grade: str = Field(description="年级,如'4年级'")
    content: str = Field(description="数学题目的具体内容,不包含答案")


# 主程序
def main():
    dashscope.api_key = qwen_api_config["API_KEY"]
    TOTAL_QUESTIONS = gemini_api_config["TOTAL_QUESTIONS"]
    BATCH_SIZE = gemini_api_config["BATCH_SIZE"]
    # client = genai.Client(api_key=gemini_api_config["API_KEY"])
    questions = []
    print(f"开始获取数学题目,总共需要获取{TOTAL_QUESTIONS}道题目")
    while len(questions) < TOTAL_QUESTIONS:
        # 计算剩多少道题目
        need_questions = TOTAL_QUESTIONS - len(questions)
        current_batch_size = min(need_questions, BATCH_SIZE)
        # 当前进度
        print(
            f"当前进度: {len(questions)}/{TOTAL_QUESTIONS}, 还需要获取{need_questions}道题目"
        )
        # 提示词
        prompt = (
            f"请给我{current_batch_size}道小学4到6年级的数学题"
            "要求:\n"
            "1.只要题目，绝对不要答案，也不要选项"
            "2.题目类型包含计算，应用题，几何"
            "3.题目描述要清晰"
            "4.题目内容要完整，信息完整，不要有缺失"
            "5.题目内容要符合小学4到6年级的数学知识"
            "6.题目内容不要重复，不要出现相同的题目"
            "输出格式必须是一个对象数组,每个对象包含'grade'和'content'两个字段"
            "例如: [{'grade': '4年级', 'content': '1+1=?'}, {'grade': '5年级', 'content': '2+2=?'}]"
        )
        try:
            # response = client.models.generate_content(
            #     model="gemini-2.0-flash",
            #     contents=prompt,
            #     config=types.GenerateContentConfig(
            #         response_mime_type="application/json",
            #         response_schema=list[SimpleQuestion],
            #         temperature=0.7,
            #     ),
            # )
            # if response.parsed:
            #     for item in response.parsed:
            #         questions.append(item.model_dump())
            response = Generation.call(
                model="qwen-max",  # 也可用 qwen-plus、qwen-turbo（更便宜但能力略弱）
                prompt=prompt,
                temperature=0.7,
            )
            if response.output and hasattr(response.output, "text"):
                text_content = response.output.text
                # 模型可能返回 Python 字面量格式（单引号），用 literal_eval；标准 JSON 用 loads
                try:
                    questions_list = json.loads(text_content)
                except json.JSONDecodeError:
                    questions_list = ast.literal_eval(text_content)
                print("响应数据", len(questions_list), "道题目")
                for item in questions_list:
                    questions.append(
                        item if isinstance(item, dict) else dict(item)
                    )
                print(questions)

        except Exception as e:
            print(f"获取题目失败: {e}")
            time.sleep(5)
            continue
    # 构成json数据结构
    res_json = {
        "questions": questions,
    }
    # 保存到文件
    with open(gemini_api_config["OUTPUT_FILE"], "w") as f:
        json.dump(res_json, f, ensure_ascii=False, indent=2)
    print(
        f"题目获取完成,总共获取{len(questions)}道题目",
        f"保存到文件: {gemini_api_config['OUTPUT_FILE']}",
    )


if __name__ == "__main__":
    main()
