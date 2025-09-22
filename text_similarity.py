from sentence_transformers import SentenceTransformer
import torch
from typing import List, Union
import numpy as np


class TextSimilarityMeasurer:
    """
    A class to measure text similarity using the Qwen3 embedding model.
    """
    
    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-0.6B", use_flash_attention: bool = False):
        """
        Initialize the similarity measurer with the specified embedding model.
        
        Args:
            model_name: The name of the embedding model to use
            use_flash_attention: Whether to use flash attention for better performance
        """
        self.model_name = model_name
        
        if use_flash_attention:
            # Optimized version with flash attention
            self.model = SentenceTransformer(
                model_name,
                model_kwargs={"attn_implementation": "flash_attention_2", "device_map": "auto"},
                tokenizer_kwargs={"padding_side": "left"},
            )
        else:
            # Standard version
            self.model = SentenceTransformer(model_name)
    
    def encode_texts(self, texts: Union[str, List[str]], is_query: bool = False) -> torch.Tensor:
        """
        Encode texts into embeddings.
        
        Args:
            texts: Single text string or list of text strings to encode
            is_query: Whether the texts are queries (uses query prompt if True)
            
        Returns:
            Tensor of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        if is_query:
            # Use query prompt for better query encoding
            embeddings = self.model.encode(texts, prompt_name="query")
        else:
            # Standard document encoding
            embeddings = self.model.encode(texts)
        
        return embeddings
    
    def compute_similarity(self, text1: str, text2: str, text1_is_query: bool = False) -> float:
        """
        Compute cosine similarity between two texts.
        
        Args:
            text1: First text
            text2: Second text
            text1_is_query: Whether text1 should be treated as a query
            
        Returns:
            Cosine similarity score (0-1, where 1 is identical)
        """
        # Encode the texts
        embedding1 = self.encode_texts(text1, is_query=text1_is_query)
        embedding2 = self.encode_texts(text2, is_query=False)
        
        # Compute similarity
        similarity = self.model.similarity(embedding1, embedding2)
        
        # Return scalar value
        return float(similarity[0][0])
    
    def compute_similarity_matrix(self, queries: List[str], documents: List[str]) -> torch.Tensor:
        """
        Compute similarity matrix between multiple queries and documents.
        
        Args:
            queries: List of query texts
            documents: List of document texts
            
        Returns:
            Similarity matrix where element [i,j] is similarity between query i and document j
        """
        query_embeddings = self.encode_texts(queries, is_query=True)
        document_embeddings = self.encode_texts(documents, is_query=False)
        
        similarity_matrix = self.model.similarity(query_embeddings, document_embeddings)
        return similarity_matrix
    
    def find_most_similar(self, query: str, documents: List[str]) -> tuple:
        """
        Find the most similar document to a query.
        
        Args:
            query: Query text
            documents: List of document texts
            
        Returns:
            Tuple of (most_similar_index, similarity_score, most_similar_text)
        """
        similarities = []
        query_embedding = self.encode_texts(query, is_query=True)
        
        for doc in documents:
            doc_embedding = self.encode_texts(doc, is_query=False)
            similarity = self.model.similarity(query_embedding, doc_embedding)
            similarities.append(float(similarity[0][0]))
        
        max_idx = np.argmax(similarities)
        max_similarity = similarities[max_idx]
        most_similar_text = documents[max_idx]
        
        return max_idx, max_similarity, most_similar_text


def measure_text_similarity(input_text: str, llm_decoding: str, use_flash_attention: bool = False) -> dict:
    """
    Convenience function to measure similarity between input text and LLM decoding.
    
    Args:
        input_text: Original input text
        llm_decoding: LLM decoded/generated text
        use_flash_attention: Whether to use flash attention optimization
        
    Returns:
        Dictionary with similarity metrics
    """
    measurer = TextSimilarityMeasurer(use_flash_attention=use_flash_attention)
    
    # Compute similarity treating input_text as query and llm_decoding as document
    similarity_score = measurer.compute_similarity(input_text, llm_decoding, text1_is_query=True)
    
    # Also compute reverse similarity
    reverse_similarity = measurer.compute_similarity(llm_decoding, input_text, text1_is_query=True)
    
    # Compute bidirectional average
    avg_similarity = (similarity_score + reverse_similarity) / 2
    
    return {
        "similarity_score": similarity_score,
        "reverse_similarity": reverse_similarity,
        "average_similarity": avg_similarity,
        "input_text_length": len(input_text),
        "llm_decoding_length": len(llm_decoding)
    }


if __name__ == "__main__":
    # Example usage
    measurer = TextSimilarityMeasurer()
    
    # Example texts
    queries = [
        "What is the capital of China?",
        "Explain gravity",
    ]
    documents = [
        "The capital of China is Beijing.",
        "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible for the movement of planets around the sun.",
    ]
    
    # Test individual similarity
    similarity = measurer.compute_similarity(queries[0], documents[0], text1_is_query=True)
    print(f"Similarity between query and document: {similarity:.4f}")
    
    # Test similarity matrix
    similarity_matrix = measurer.compute_similarity_matrix(queries, documents)
    print(f"Similarity matrix:\n{similarity_matrix}")
    
    # Test convenience function
    result = measure_text_similarity(queries[0], documents[0])
    print(f"Detailed similarity metrics: {result}")
