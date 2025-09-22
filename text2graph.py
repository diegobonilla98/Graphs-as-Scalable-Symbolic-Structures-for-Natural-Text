from llm_answer_to_graph import llm_json_to_gephi_files
from llm_call import llm_call


with open("text_to_graph_system_prompt.txt", "r", encoding="utf-8") as f:
    text_to_graph_system_prompt = f.read()


def text2graph(input_text, save_files=True, output_basename="graph", model_name="openai/gpt-5", reasoning_effort="low"):
    llm_answer = llm_call(text_to_graph_system_prompt, input_text, model_name=model_name, reasoning_effort=reasoning_effort)
    print(llm_answer)
    if save_files:
        file_paths = llm_json_to_gephi_files(llm_answer, output_basename)
        return file_paths
    else:
        return llm_answer


if __name__ == "__main__":
    # input_text = """Albert Einstein (14 March 1879 – 18 April 1955) was a German-born theoretical physicist who is best known for developing the theory of relativity. Einstein also made important contributions to quantum theory. His mass–energy equivalence formula E = mc2, which arises from special relativity, has been called \"the world's most famous equation\". He received the 1921 Nobel Prize in Physics for his services to theoretical physics, and especially for his discovery of the law of the photoelectric effect."""
    input_text = """Researchers from the University of Luxembourg conducted a controlled experiment with GPT-5, using the Malliavin–Stein method to extend existing qualitative fourth-moment theorems to quantitative formulations in both Gaussian and Poisson settings. The study revealed that GPT-5 functioned as a highly competent executor of mathematical tasks under continuous human guidance and correction, leading to new explicit convergence rates and a crucial counterexample in probability theory."""
    # Save graph to Gephi-compatible files
    file_paths = text2graph(
        input_text,
        save_files=True,
        output_basename="research_graph",
        model_name="openai/gpt-5-mini",
        reasoning_effort="medium"  # medium, low
    )    
    print("Graph files saved successfully:")
