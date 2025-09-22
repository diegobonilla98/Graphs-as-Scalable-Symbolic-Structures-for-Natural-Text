from llm_call import llm_call
from text_similarity import measure_text_similarity


with open("text_to_graph_system_prompt.txt", "r", encoding="utf-8") as f:
    text_to_graph_system_prompt = f.read()

with open("graph_to_text_system_prompt.txt", "r", encoding="utf-8") as f:
    graph_to_text_system_prompt = f.read()


def text_to_graph_loop(input_text, model_name="openai/gpt-5", reasoning_effort="low", measure_similarity=True):
    llm_answer = llm_call(text_to_graph_system_prompt, input_text, model_name=model_name, reasoning_effort=reasoning_effort)
    print(llm_answer)
    llm_decoding = llm_call(graph_to_text_system_prompt, llm_answer, model_name=model_name, reasoning_effort=reasoning_effort)
    print(llm_decoding)
    
    print("\n--- Measuring Text Similarity ---")
    similarity_results = measure_text_similarity(input_text, llm_decoding)
    print(f"Similarity Score: {similarity_results['similarity_score']:.4f}")
    print(f"Reverse Similarity: {similarity_results['reverse_similarity']:.4f}")
    print(f"Average Similarity: {similarity_results['average_similarity']:.4f}")
    print(f"Input Text Length: {similarity_results['input_text_length']} chars")
    print(f"LLM Decoding Length: {similarity_results['llm_decoding_length']} chars")
    return similarity_results



if __name__ == "__main__":
    input_text = """Researchers from the University of Luxembourg conducted a controlled experiment with GPT-5, using the Malliavin–Stein method to extend existing qualitative fourth-moment theorems to quantitative formulations in both Gaussian and Poisson settings. The study revealed that GPT-5 functioned as a highly competent executor of mathematical tasks under continuous human guidance and correction, leading to new explicit convergence rates and a crucial counterexample in probability theory."""
    
    # Run text2graph with similarity measurement
    similarity_results = text_to_graph_loop(
        input_text,
        model_name="openai/gpt-5-mini",
        reasoning_effort="medium",  # medium, low
        measure_similarity=True
    )    
    print(f"Final similarity results: {similarity_results}")
