import replicate
import dotenv

dotenv.load_dotenv()


def llm_call(system_prompt, input_text, model_name="openai/gpt-5", reasoning_effort="low"):
    output =replicate.run(
        model_name,
        input={
            "prompt": input_text,
            "messages": [],
            "verbosity": "high",
            "image_input": [],
            "system_prompt": system_prompt,
            "reasoning_effort": reasoning_effort,
            "max_completion_tokens": 8192
        },
    )
    return "".join(output)
