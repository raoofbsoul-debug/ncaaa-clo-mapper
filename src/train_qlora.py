import argparse
import os
import yaml
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    set_seed,
)
from trl import SFTConfig, SFTTrainer


def main():
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for NCAAA CLO Mapper")
    parser.add_argument("--config", type=str, default="configs/qlora_r8.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    dataset = load_dataset("json", data_files={"train": cfg["train_file"]})["train"]

    peft_config = LoraConfig(
        r=cfg["qlora"]["r"],
        lora_alpha=cfg["qlora"]["lora_alpha"],
        lora_dropout=cfg["qlora"]["lora_dropout"],
        target_modules=cfg["qlora"]["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    t_cfg = cfg["training"]
    sft_config = SFTConfig(
        output_dir=cfg["output_dir"],
        num_train_epochs=t_cfg["num_train_epochs"],
        per_device_train_batch_size=t_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=t_cfg["gradient_accumulation_steps"],
        learning_rate=t_cfg["learning_rate"],
        lr_scheduler_type=t_cfg["lr_scheduler_type"],
        warmup_steps=t_cfg["warmup_ratio"],
        max_length=t_cfg["max_seq_length"],
        logging_steps=t_cfg["logging_steps"],
        save_strategy=t_cfg["save_strategy"],
        bf16=t_cfg["bf16"],
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        seed=cfg["seed"],
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    trainer.train()

    os.makedirs(cfg["output_dir"], exist_ok=True)
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])

    if torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"Training complete. Peak allocated VRAM: {peak_gb:.2f} GB")


if __name__ == "__main__":
    main()
