import argparse
import json
import time
import torch
from peft import PeftModel
from pydantic import ValidationError
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from prompts import CLOMappingOutput


def load_model(base_model: str, adapter_path: str | None):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="sdpa",
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def generate_prediction(model, tokenizer, messages):
    prompt = tokenizer.apply_chat_template(
        messages[:2], tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    latency = time.perf_counter() - t0
    gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
    return text, latency


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--test_file", type=str, default="data/test.jsonl")
    args = parser.parse_args()

    model, tokenizer = load_model(args.base_model, args.adapter_path)

    y_true_clo, y_pred_clo = [], []
    y_true_dom, y_pred_dom = [], []
    y_true_bloom, y_pred_bloom = [], []
    valid_json_count = 0
    latencies = []

    with open(args.test_file, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    for rec in records:
        gold = json.loads(rec["messages"][2]["content"])
        raw_pred, lat = generate_prediction(model, tokenizer, rec["messages"])
        latencies.append(lat)

        y_true_clo.append(gold["clo_id"])
        y_true_dom.append(gold["ncaaa_domain"])
        y_true_bloom.append(gold["bloom_level"])

        try:
            parsed = CLOMappingOutput.model_validate_json(raw_pred)
            valid_json_count += 1
            y_pred_clo.append(parsed.clo_id)
            y_pred_dom.append(parsed.ncaaa_domain)
            y_pred_bloom.append(parsed.bloom_level)
        except (ValidationError, json.JSONDecodeError):
            y_pred_clo.append("INVALID")
            y_pred_dom.append("INVALID")
            y_pred_bloom.append("INVALID")

    n = len(records)
    print("\n=== Evaluation Summary ===")
    print(f"Model:            {args.adapter_path or args.base_model + ' (Zero-Shot Base)'}")
    print(f"Samples:          {n}")
    print(f"JSON Validity:    {valid_json_count / n * 100:.1f}%")
    print(f"CLO Exact Match:  {accuracy_score(y_true_clo, y_pred_clo) * 100:.1f}%")
    print(f"NCAAA Domain Acc: {accuracy_score(y_true_dom, y_pred_dom) * 100:.1f}%")
    print(f"Bloom Macro-F1:   {f1_score(y_true_bloom, y_pred_bloom, average='macro', zero_division=0):.3f}")
    print(f"Bloom Cohen's κ:  {cohen_kappa_score(y_true_bloom, y_pred_bloom):.3f}")
    print(f"Avg Latency:      {sum(latencies) / n:.2f} s/question")


if __name__ == "__main__":
    main()
