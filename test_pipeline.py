"""
Test script to verify the dataset processing pipeline works correctly.
This will process a small sample of the dataset to test the functionality.
"""
import pandas as pd
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from text2graph_graph_only import text2graph_graph_only

def process_single_test(text, index, test_output_dir):
    """Process a single test text"""
    print(f"Processing text {index+1}: {text[:50]}...")
    
    # Create output path
    output_path = os.path.join(test_output_dir, f"test_graph_{index:03d}.gexf")
    
    # Process text to graph
    result_path = text2graph_graph_only(
        text, 
        output_path, 
        model_name="openai/gpt-5-mini", 
        reasoning_effort="medium"
    )
    
    if result_path:
        print(f"  ✓ Graph saved to: {result_path}")
        return {"text": text, "graph_path": result_path}
    else:
        print(f"  ✗ Failed to create graph")
        return {"text": text, "graph_path": "ERROR"}

def test_pipeline():
    """Test the pipeline with a small sample using threading"""
    
    # Test data
    test_texts = [
        "Albert Einstein was a German-born theoretical physicist who developed the theory of relativity.",
        "The University of Luxembourg conducted research using GPT-5 for mathematical tasks.",
        "Machine learning algorithms can process large datasets efficiently."
    ]
    
    # Create test output directory
    test_output_dir = "test_graphs"
    os.makedirs(test_output_dir, exist_ok=True)
    
    print("Testing pipeline with sample texts using threading...")
    
    # Prepare data for parallel processing
    data_items = [(text, i) for i, text in enumerate(test_texts)]
    
    results = []
    
    # Use ThreadPoolExecutor for parallel processing
    with ThreadPoolExecutor(max_workers=min(3, len(test_texts))) as executor:
        # Submit all tasks
        future_to_index = {executor.submit(process_single_test, text, i, test_output_dir): i for text, i in data_items}
        
        # Process completed tasks
        for future in as_completed(future_to_index):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                index = future_to_index[future]
                print(f"Error processing text {index+1}: {str(e)}")
                results.append({"text": test_texts[index], "graph_path": "ERROR"})
    
    # Sort results by original order
    results.sort(key=lambda x: test_texts.index(x["text"]))
    
    # Create test results CSV
    results_df = pd.DataFrame(results)
    results_df.to_csv("test_results.csv", index=False)
    
    print(f"\nTest complete!")
    print(f"Successful graphs: {len([r for r in results if r['graph_path'] != 'ERROR'])}")
    print(f"Failed graphs: {len([r for r in results if r['graph_path'] == 'ERROR'])}")
    print(f"Results saved to: test_results.csv")
    print(f"Graphs saved to: {test_output_dir}/")

if __name__ == "__main__":
    test_pipeline()
