
from pathlib import Path
from dotenv import dotenv_values
from openai import OpenAI

# 从本地 .env 读取配置，不输出 API Key
cfg = dotenv_values(Path(__file__).with_name(".env"))

api_key = cfg.get("DEEPSEEK_API_KEY")
base_url = cfg.get("DEEPSEEK_BASE_URL")
model = cfg.get("DEEPSEEK_MODEL")

assert api_key, "API Key 未配置"
assert base_url, "API 地址未配置"
assert model == "glm-5.3-flash", "模型名称不正确"

print("API 地址:", base_url)
print("目标模型:", model)

try:
    with OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=60,
        max_retries=0,
    ) as client:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": "Reply with only the word OK."
                }
            ],
            max_tokens=256,
        )

    print("\n========== API TEST ==========")
    print("Status: SUCCESS")
    print("Model:", response.model)
    print("Response:", response.choices[0].message.content)
    print("Finish reason:", response.choices[0].finish_reason)

    if response.usage:
        print("Prompt tokens:", response.usage.prompt_tokens)
        print("Completion tokens:", response.usage.completion_tokens)
        print("Total tokens:", response.usage.total_tokens)

    print("==============================")

except Exception as e:
    print("\n========== API TEST FAILED ==========")
    print("Error type:", type(e).__name__)
    print("HTTP status:", getattr(e, "status_code", None))
    print("Error:", str(e)[:300])
    print("=====================================")
