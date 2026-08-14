import argparse
import os
import onnx
import onnxruntime as ort
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer, RTNWeightOnlyQuantConfig
import numpy as np
from transformers import PreTrainedTokenizerFast
from sentence_transformers import util

def mean_pooling(embeddings: np.ndarray, attention_mask: np.ndarray):
    input_mask_expanded = attention_mask[..., np.newaxis].astype(np.float32)
    sum_embeddings = np.sum(embeddings * input_mask_expanded, axis=1)
    sum_mask = input_mask_expanded.sum(axis=1)
    sum_mask = np.clip(sum_mask, a_min=1e-9, a_max=None)
    return sum_embeddings / sum_mask

def run_test(model_path, tokenizer, corpus, queries):
    session = ort.InferenceSession(model_path)
    onnx_inputs = {"input_ids", "attention_mask"}

    # models exported without a pooling head expose only last_hidden_state,
    # so pick the hidden states by name rather than unpacking positionally
    output_names = [o.name for o in session.get_outputs()]
    hidden_output = "last_hidden_state" if "last_hidden_state" in output_names else output_names[0]

    tokenized_corpus = tokenizer(corpus, return_tensors="pt", padding=True, truncation=True)
    corpus_onnx = {k: v.cpu().detach().numpy() for k, v in tokenized_corpus.items() if k in onnx_inputs}

    tokenized_queries = tokenizer(queries, return_tensors="pt", padding=True, truncation=True)
    queries_onnx = {k: v.cpu().detach().numpy() for k, v in tokenized_queries.items() if k in onnx_inputs}

    corpus_embeddings, = session.run([hidden_output], corpus_onnx)
    corpus_embeddings = mean_pooling(corpus_embeddings, corpus_onnx["attention_mask"])

    query_embeddings, = session.run([hidden_output], queries_onnx)
    query_embeddings = mean_pooling(query_embeddings, queries_onnx["attention_mask"])

    return util.pytorch_cos_sim(query_embeddings, corpus_embeddings).cpu().numpy()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ONNX Weight-Only Quantization Tool")
    parser.add_argument("--input", type=str, required=True, help="Path to the input ONNX model")
    parser.add_argument("--output", type=str, required=True, help="Path to save the quantized ONNX model")
    parser.add_argument("--bits", type=int, default=4, choices=[4, 8], help="Number of bits for quantization (default: 4)")
    parser.add_argument("--block-size", type=int, default=32, help="Block size for quantization (default: 32)")
    parser.add_argument("--verify", action="store_true", help="Verify accuracy against the original model")

    args = parser.parse_args()

    input_model_path = args.input
    output_model_path = args.output

    if not os.path.exists(input_model_path):
        print(f"Error: Input model not found at {input_model_path}")
        exit(1)

    print(f"--- Quantizing {input_model_path} to {args.bits}-bit ---")
    
    # Load model
    model = onnx.load(input_model_path)
    
    # Configure Quantizer
    quantizer = MatMulNBitsQuantizer(
        model, 
        bits=args.bits, 
        block_size=args.block_size,
        is_symmetric=True,
        accuracy_level=4
    )
    
    quantizer.process()
    onnx.save(quantizer.model.model, output_model_path)
    
    print(f"Quantized model saved to {output_model_path}")
    
    orig_size = os.path.getsize(input_model_path) / (1024*1024)
    quant_size = os.path.getsize(output_model_path) / (1024*1024)
    print(f"Original size: {orig_size:.2f} MB")
    print(f"Quantized size: {quant_size:.2f} MB")
    print(f"Compression ratio: {orig_size/quant_size:.2f}x")

    if args.verify:
        print("\n--- Verifying Accuracy ---")
        tokenizer = PreTrainedTokenizerFast.from_pretrained("jhgan/ko-sroberta-multitask")
        
        corpus = [
            '한 남자가 음식을 먹는다.',
            '한 남자가 빵 한 조각을 먹는다.',
            '그 여자가 아이를 돌본다.',
            '원숭이 한 마리가 드럼을 연주한다.',
            '치타 한 마리가 먹이 뒤에서 달리고 있다.'
        ]
        queries = [
            '한 남자가 파스타를 먹는다.',
            '치타가 들판을 가로 질러 먹이를 쫓는다.'
        ]

        print("Running original model...")
        orig_scores = run_test(input_model_path, tokenizer, corpus, queries)
        
        print("Running quantized model...")
        quant_scores = run_test(output_model_path, tokenizer, corpus, queries)
        
        # Compare scores
        diff = np.abs(orig_scores - quant_scores)
        max_diff = np.max(diff)
        avg_diff = np.mean(diff)
        
        print(f"Max score difference: {max_diff:.6f}")
        print(f"Avg score difference: {avg_diff:.6f}")
        
        if max_diff < 0.05:
            print("Success: Accuracy drop is within acceptable range (< 0.05)")
        else:
            print("Warning: Accuracy drop is significant (> 0.05)")
