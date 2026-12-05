import argparse
import json
import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from prompts import SYSTEM_PROMPT, build_user_prompt


def load_pipeline(base_model: str, adapter_path: str | None):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter_path", type=str, default="outputs/qwen2.5-3b-ncaaa-r8")
    args = parser.parse_args()

    model, tokenizer = load_pipeline(args.base_model, args.adapter_path)

    def classify_question(clos_text: str, question_text: str):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(clos_text, question_text)},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        raw = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        try:
            return json.dumps(json.loads(raw), indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            return raw

    demo = gr.Interface(
        fn=classify_question,
        inputs=[
            gr.Textbox(
                lines=5,
                label="Course Learning Outcomes (CLOs)",
                placeholder="CLO1: Define...\nCLO2: Analyze...\nCLO3: Design...",
            ),
            gr.Textbox(
                lines=4,
                label="Exam / Assignment Question (English or Arabic)",
                placeholder="Enter an assessment question...",
            ),
        ],
        outputs=gr.Code(language="json", label="NCAAA & Bloom's Taxonomy Mapping"),
        title="NCAAA CLO & Bloom's Taxonomy Mapper (QLoRA Fine-Tuned)",
        description="Local, privacy-preserving bilingual assessment mapper aligned with Saudi NCAAA learning domains.",
    )
    demo.launch()


if __name__ == "__main__":
    main()
