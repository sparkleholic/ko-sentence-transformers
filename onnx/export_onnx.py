import argparse
import os
import torch
import onnx
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer, AutoModel, PreTrainedTokenizerFast
from sentence_transformers import SentenceTransformer, util


def mean_pooling(embeddings: np.ndarray, attention_mask: np.ndarray):

    input_mask_expanded = attention_mask[..., np.newaxis].astype(np.float32)
    sum_embeddings = np.sum(embeddings * input_mask_expanded, axis=1)
    sum_mask = input_mask_expanded.sum(axis=1)
    sum_mask = np.clip(sum_mask, a_min=1e-9, a_max=None)

    return sum_embeddings / sum_mask


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--single-file",
        action="store_true",
        help="Inline all weights into a single .onnx file (larger file, no .onnx.data sidecar)",
    )
    args = parser.parse_args()

    output_dir = "models"
    os.makedirs(output_dir, exist_ok=True)

    model_name = "jhgan/ko-sroberta-multitask"
    output_fpath = os.path.join(output_dir, "ko-sroberta-multitask.onnx")

    _tokenizer = AutoTokenizer.from_pretrained(model_name)
    _model = AutoModel.from_pretrained(model_name)
    _model.eval()

    dummy = _tokenizer("테스트 문장입니다.", return_tensors="pt")
    input_ids = dummy["input_ids"]
    attention_mask = dummy["attention_mask"]

    with torch.no_grad():
        torch.onnx.export(
            _model,
            (input_ids, attention_mask),
            output_fpath,
            opset_version=12,
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state", "pooler_output"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
                "pooler_output": {0: "batch_size"},
            },
        )

    if args.single_file:
        model_proto = onnx.load(output_fpath)
        # remove the .onnx.data sidecar if it exists
        data_fpath = output_fpath + ".data"
        onnx.save(model_proto, output_fpath, save_as_external_data=False)
        if os.path.exists(data_fpath):
            os.remove(data_fpath)
        print(f"Exported single-file ONNX model to {output_fpath}")
    else:
        print(f"Exported ONNX model to {output_fpath} (with {output_fpath}.data)")

    # test run
    tokenizer = PreTrainedTokenizerFast.from_pretrained("jhgan/ko-sroberta-multitask")
    session = ort.InferenceSession(output_fpath)

    # input preparation
    corpus = [
        '한 남자가 음식을 먹는다.',
        '한 남자가 빵 한 조각을 먹는다.',
        '그 여자가 아이를 돌본다.',
        '한 남자가 말을 탄다.',
        '한 여자가 바이올린을 연주한다.',
        '두 남자가 수레를 숲 속으로 밀었다.',
        '한 남자가 담으로 싸인 땅에서 백마를 타고 있다.',
        '원숭이 한 마리가 드럼을 연주한다.',
        '치타 한 마리가 먹이 뒤에서 달리고 있다.'
    ]

    queries = [
        '한 남자가 파스타를 먹는다.',
        '고릴라 의상을 입은 누군가가 드럼을 연주하고 있다.',
        '치타가 들판을 가로 질러 먹이를 쫓는다.'
    ]

    
    onnx_inputs = {"input_ids", "attention_mask"}

    tokenized_corpus = tokenizer(corpus, return_tensors="pt", padding=True, truncation=True)
    corpus_onnx = {k: v.cpu().detach().numpy() for k, v in tokenized_corpus.items() if k in onnx_inputs}

    tokenized_queries = tokenizer(queries, return_tensors="pt", padding=True, truncation=True)
    queries_onnx = {k: v.cpu().detach().numpy() for k, v in tokenized_queries.items() if k in onnx_inputs}

    # run inference
    corpus_embeddings, pooled_corpus = session.run(None, corpus_onnx)
    corpus_embeddings = mean_pooling(corpus_embeddings, corpus_onnx["attention_mask"])

    query_embeddings, pooled_queries = session.run(None, queries_onnx)
    query_embeddings = mean_pooling(query_embeddings, queries_onnx["attention_mask"])

    cos_scores = util.pytorch_cos_sim(query_embeddings, corpus_embeddings).cpu()

    top_k = 5
    for query, cosine in zip(queries, cos_scores):
        top_results = np.argpartition(-cosine, range(top_k))[:top_k]
        print("Query:", query)
        for idx in top_results:
            print(corpus[idx].strip(), "(Score: %.4f)" % (cosine[idx]))
        print("\n")

