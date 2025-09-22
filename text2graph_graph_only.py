from llm_answer_to_graph import llm_json_to_gephi_files
from llm_call import llm_call
import os
import shutil

with open("text_to_graph_system_prompt.txt", "r", encoding="utf-8") as f:
    text_to_graph_system_prompt = f.read()

def text2graph_graph_only(input_text, output_path, model_name="openai/gpt-5", reasoning_effort="low"):
    """
    Convert text to graph and save only the .gexf file to the specified path.
    Returns the path to the saved graph file or None if failed.
    """
    try:
        # Get LLM response
        llm_answer = llm_call(text_to_graph_system_prompt, input_text, model_name=model_name, reasoning_effort=reasoning_effort)
        
        # Convert to graph files (temporary)
        temp_basename = "temp_graph"
        file_paths = llm_json_to_gephi_files(llm_answer, temp_basename)
        
        # Move only the .gexf file to the desired location
        gexf_source = file_paths["gexf"]
        shutil.copy2(gexf_source, output_path)
        
        # Clean up temporary files
        for file_type in ["nodes_csv", "edges_csv"]:
            if file_type in file_paths and os.path.exists(file_paths[file_type]):
                os.remove(file_paths[file_type])
        
        # Remove the original gexf file from current directory
        if os.path.exists(gexf_source):
            os.remove(gexf_source)
        
        return output_path
        
    except Exception as e:
        print(f"Error processing text to graph: {str(e)}")
        return None

if __name__ == "__main__":
    # Test the function
    input_text = """Researchers from the University of Luxembourg conducted a controlled experiment with GPT-5, using the Malliavin–Stein method to extend existing qualitative fourth-moment theorems to quantitative formulations in both Gaussian and Poisson settings."""
    
    output_path = "test_graph.gexf"
    result = text2graph_graph_only(
        input_text,
        output_path,
        model_name="openai/gpt-5-mini",
        reasoning_effort="medium"
    )
    
    if result:
        print(f"Graph saved successfully to: {result}")
    else:
        print("Failed to create graph")
