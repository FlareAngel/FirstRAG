# rerank_all.py
import os
import subprocess
from pathlib import Path
from tqdm import tqdm
from pyserini.search.lucene import LuceneSearcher
from vllm import LLM, SamplingParams
import warnings
warnings.filterwarnings("ignore")

# ─── 配置区（按需修改）───────────────────────────────────────
MODEL_PATH = "/mnt/f/Ubuntu/models/flan-t5-large"
BM25_RUN   = "./run.msmarco-v1-passage.bm25-default.dl19.txt"   # 当前目录
OUTPUT_DIR = "./rerank_outputs"
RERANK_DEPTH = 100    # 每个 query 取 BM25 top-k 候选
WINDOW_SIZE  = 20     # Listwise 滑动窗口大小
STEP_SIZE    = 10     # Listwise 步长
NUM_CHILD    = 3      # Setwise 每次比较文档数
# ────────────────────────────────────────────────────────────



import warnings
warnings.filterwarnings("ignore")

from transformers import logging as hf_logging
hf_logging.set_verbosity_error()



os.makedirs(OUTPUT_DIR, exist_ok=True)


# rerank_all.py 顶部加这两行
from pyserini.search import get_topics
TOPICS = get_topics("dl19-passage")   # 全局加载一次

# 定义一个辅助函数
def get_query_text(qid):
    """qid 是字符串，topics key 是 int"""
    return TOPICS.get(int(qid), {}).get("title", qid)



# ── 1. 加载 BM25 run 文件 ─────────────────────────────────
def load_run(run_file):
    """返回 {qid: [(docid, score), ...]} 按 score 降序"""
    run = {}
    with open(run_file) as f:
        for line in f:
            parts = line.strip().split()
            qid, docid, rank, score = parts[0], parts[2], int(parts[3]), float(parts[4])
            run.setdefault(qid, []).append((docid, score))
    for qid in run:
        run[qid] = sorted(run[qid], key=lambda x: -x[1])[:RERANK_DEPTH]
    return run

# ── 2. 用 Pyserini 获取文档文本 ───────────────────────────
def load_searcher():
    # DL19 对应 msmarco-v1-passage 索引
    searcher = LuceneSearcher.from_prebuilt_index("msmarco-v1-passage")
    return searcher
def get_doc_text(searcher, docid):
    doc = searcher.doc(docid)
    if doc is None:
        return ""
    raw = doc.raw()
    if not raw:
        return ""
    try:
        import json
        data = json.loads(raw)
        return data.get("contents", "")
    except:
        return raw
# ── 3. 初始化 vLLM ────────────────────────────────────────
# ── 替换原来的 load_vllm() ────────────────────────────────
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch

def load_model():
    print(f"加载模型: {MODEL_PATH}")
    tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)
    model = T5ForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="auto",        # 自动分配 GPU
    )
    model.eval()
    return model, tokenizer


# ── 工具：批量 vLLM 推理 ──────────────────────────────────
def generate(model, tokenizer, prompts, max_tokens=64):
    results = []
    # 批量推理
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,        # greedy decoding
        )
    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    results.extend(decoded)
    return results

# ── 写 TREC run 文件 ──────────────────────────────────────
def write_run(reranked, output_path, run_tag):
    with open(output_path, "w") as f:
        for qid, docs in reranked.items():
            for rank, (docid, score) in enumerate(docs, 1):
                f.write(f"{qid} Q0 {docid} {rank} {score:.6f} {run_tag}\n")
    print(f"  → 已写出: {output_path}")


# ════════════════════════════════════════════════════════════
# Pointwise：对每个文档独立打分，让模型输出 "Yes" / "No"
# ════════════════════════════════════════════════════════════
def pointwise_rerank(run, searcher, model, tokenizer):
    print("\n[Pointwise] 开始...")
    reranked = {}
    for qid, candidates in tqdm(run.items()):
        prompts, docids = [], []
        for docid, _ in candidates:
            text = get_doc_text(searcher, docid) or ""
            text = text[:512]
            prompt = (
                f"Is the following passage relevant to the query?\n"
                f"Query: {searcher.doc(docid)}\n Query: {get_query_text(qid)}"
                # Query: {qid}\n"   # 占位，下方替换
                f"Passage: {text}\n"
                f"Answer with 'Yes' or 'No':"
            )
            # 重新构造（qid 是字符串，需要另存 query 文本，见注释①）
            prompts.append(
                f"Is the following passage relevant to the query?\n"
                f"Query id: {qid}\n"
                f"Passage: {text}\n"
                f"Answer 'Yes' or 'No':"
            )
            docids.append(docid)

        responses = generate(model, tokenizer, prompts, max_tokens=5)
        scored = []
        for docid, resp in zip(docids, responses):
            score = 1.0 if resp.lower().startswith("yes") else 0.0
            scored.append((docid, score))
        # 保持原分数作为 tiebreak
        orig_scores = {d: s for d, s in candidates}
        scored.sort(key=lambda x: (x[1], orig_scores.get(x[0], 0)), reverse=True)
        reranked[qid] = scored

    write_run(reranked, f"{OUTPUT_DIR}/run.pointwise.txt", "pointwise-flan-t5")
    return reranked


# ════════════════════════════════════════════════════════════
# Pairwise：两两比较，Bubblesort 排序
# ════════════════════════════════════════════════════════════
def pairwise_rerank(run, searcher, model, tokenizer):
    print("\n[Pairwise] 开始...")
    reranked = {}
    for qid, candidates in tqdm(run.items()):
        docs = [(d, get_doc_text(searcher, d)[:400]) for d, _ in candidates]
        n = len(docs)
        wins = {d: 0 for d, _ in docs}

        # Bubblesort：相邻对比较
        prompts, pairs = [], []
        for i in range(n - 1):
            dA, tA = docs[i]
            dB, tB = docs[i + 1]
            prompt = (
                # f"Query: {qid}\n"
                f"Query: {get_query_text(qid)}\n"
                f"Passage A: {tA}\n"
                f"Passage B: {tB}\n"
                f"Which passage is more relevant? Answer 'A' or 'B':"
            )
            prompts.append(prompt)
            pairs.append((dA, dB))

        responses = generate(model, tokenizer, prompts, max_tokens=5)
        for (dA, dB), resp in zip(pairs, responses):
            if resp.strip().upper().startswith("A"):
                wins[dA] += 1
            else:
                wins[dB] += 1

        scored = sorted(docs, key=lambda x: wins[x[0]], reverse=True)
        reranked[qid] = [(d, wins[d]) for d, _ in scored]

    write_run(reranked, f"{OUTPUT_DIR}/run.pairwise.txt", "pairwise-flan-t5")
    return reranked


# ════════════════════════════════════════════════════════════
# Listwise：滑动窗口，让模型直接输出排列 [2] > [1] > [3]...
def listwise_rerank(run, searcher, model, tokenizer):
    print("\n[Listwise] 开始...")
    reranked = {}
    for qid, candidates in tqdm(run.items()):
        docs = [(d, get_doc_text(searcher, d)[:300]) for d, _ in candidates]
        ranked = list(range(len(docs)))

        end = len(docs)
        while end > 0:
            start = max(0, end - WINDOW_SIZE)  # ← 确保在 while 循环内定义
            window = ranked[start:end]
            passages = ""
            for idx, pos in enumerate(window):
                passages += f"[{idx+1}] {docs[pos][1]}\n"
            prompt = (
                f"I will provide you with {len(window)} passages, each indicated by a number.\n"
                f"Rank them by relevance to the query.\n"
                f"Query: {get_query_text(qid)}\n"
                f"{passages}"
                f"Rank the passages from most to least relevant.\n"
                f"Output only the ranking as: [1] > [2] > [3] ..."
            )
            resp = generate(model, tokenizer, [prompt], max_tokens=100)[0]

            import re
            order = re.findall(r"\[(\d+)\]", resp)
            if order:
                try:
                    new_order = [window[int(i) - 1] for i in order if 1 <= int(i) <= len(window)]
                    seen = set(new_order)
                    new_order += [x for x in window if x not in seen]
                    ranked[start:end] = new_order
                except (IndexError, ValueError):
                    pass
            end -= STEP_SIZE

        reranked[qid] = [(docs[i][0], len(docs) - r) for r, i in enumerate(ranked)]

    write_run(reranked, f"{OUTPUT_DIR}/run.listwise.txt", "listwise-flan-t5")
    return reranked


# ════════════════════════════════════════════════════════════
# Setwise：每次从候选集选出最相关的一篇，逐步构建排列
# ════════════════════════════════════════════════════════════
def setwise_rerank(run, searcher, model, tokenizer):
    print("\n[Setwise] 开始...")
    reranked = {}
    for qid, candidates in tqdm(run.items()):
        docs = [(d, get_doc_text(searcher, d)[:350]) for d, _ in candidates]
        remaining = list(range(len(docs)))
        final_order = []

        while remaining:
            # 每次取 NUM_CHILD 个候选
            group = remaining[:NUM_CHILD]
            passages = ""
            for idx, pos in enumerate(group):
                passages += f"[{idx+1}] {docs[pos][1]}\n"
            prompt = (
                # f"Query: {qid}\n"
                f"Query: {get_query_text(qid)}\n"
                f"Which of the following passages is MOST relevant?\n"
                f"{passages}"
                f"Answer with the number only (e.g. '1'):"
            )
            resp = generate(model, tokenizer, [prompt], max_tokens=5)[0]
            import re
            m = re.search(r"\d+", resp)
            best_idx = (int(m.group()) - 1) if m else 0
            best_idx = max(0, min(best_idx, len(group) - 1))
            best_pos = group[best_idx]
            final_order.append(best_pos)
            remaining.remove(best_pos)

        reranked[qid] = [(docs[i][0], len(docs) - r) for r, i in enumerate(final_order)]

    write_run(reranked, f"{OUTPUT_DIR}/run.setwise.txt", "setwise-flan-t5")
    return reranked


# ════════════════════════════════════════════════════════════
# 主流程
# ════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("加载 BM25 run 文件...")
    run = load_run(BM25_RUN)

    print("加载 Pyserini 索引...")
    searcher = load_searcher()

    print("加载 flan-t5-large (HuggingFace)...")
    model, tokenizer = load_model()          # ← 替换 load_vllm()

    # 四个方法里把 llm 换成 model, tokenizer
    # pointwise_rerank(run, searcher, model, tokenizer)
    # pairwise_rerank(run, searcher, model, tokenizer)
    listwise_rerank(run, searcher, model, tokenizer)
    setwise_rerank(run, searcher, model, tokenizer)