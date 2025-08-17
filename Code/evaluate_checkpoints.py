import os
import json
import time
from pathlib import Path
from typing import List
from collections import Counter

import torch
from datasets import load_dataset, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import re
import argparse

################################################################################
# Helper functions

def find_numbers(x: str) -> list[str]:
    numbers = re.compile(r'-?[\d,]*\.?\d+', re.MULTILINE | re.DOTALL | re.IGNORECASE).findall(x)
    return numbers

def find_number(x: str, answer_delimiter: str = 'The answer is') -> str:
    if answer_delimiter in x:
        answer = x.split(answer_delimiter)[-1]
        numbers = find_numbers(answer)
        if numbers:
            return numbers[0]
    numbers = find_numbers(x)
    return numbers[-1] if numbers else ''

def maybe_remove_comma(x: str) -> str:
    return x.replace(',', '')

def evaluate_checkpoint(model_path, timing_path, dataset, tokenizer, batch_size, num_return_sequences, system_prompt, is_base_model=False):
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    elapsed_time = 0.0
    if not is_base_model:
        with open(timing_path, 'r') as f:
            elapsed_time = json.load(f)['elapsed_time_seconds']

    correct = 0
    total = 0

    for batch_start in range(0, len(dataset), batch_size):
        batch = dataset.select(range(batch_start, min(batch_start + batch_size, len(dataset))))
        prompts = batch['prompt']
        gt_answers = batch['answer']

        messages = [
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ] for prompt in prompts
        ]

        texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]
        inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)

        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            do_sample=True,
            temperature=1.0,
            max_new_tokens=512,
            num_return_sequences=num_return_sequences
        )

        responses = tokenizer.batch_decode(outputs, skip_special_tokens=True)

        for i in range(len(prompts)):
            for j in range(num_return_sequences):
                idx = i * num_return_sequences + j
                response = responses[idx]
                pattern = r"Cutting Knowledge Date: \w+ \d{4}\\nToday Date: \d{2} \w+ \d{4}"
                response = re.sub(pattern, "", response).strip()
                pred = maybe_remove_comma(find_number(response))
                total += 1
                if pred == gt_answers[i]:
                    correct += 1

    accuracy = correct / total
    return accuracy, elapsed_time

###############################################################################
# Callable Function

def evaluate_model(model, tokenizer, dataset,
        batch_size=30, num_return_sequences=1, 
        system_prompt="Please reason step by step, and put your final answer within \\boxed{}.", print_progress=False):

    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    model.eval()
    correct = 0
    total = 0
    total_batches = (len(dataset) + batch_size - 1) // batch_size
    start_time = time.time()


    with torch.no_grad():
        for batch_num, batch_start in enumerate(range(0, len(dataset), batch_size)):
            batch_time_start = time.time()

            batch = dataset.select(range(batch_start, min(batch_start + batch_size, len(dataset))))
            prompts = batch['prompt']
            gt_answers = batch['answer']

            messages = [
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ] for prompt in prompts
            ]

            texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]
            inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)

            outputs = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                do_sample=True,
                temperature=1.0,
                max_new_tokens=512,
                num_return_sequences=num_return_sequences
            )

            responses = tokenizer.batch_decode(outputs, skip_special_tokens=True)

            for i in range(len(prompts)):
                for j in range(num_return_sequences):
                    idx = i * num_return_sequences + j
                    response = responses[idx]
                    response = re.sub(r"Cutting Knowledge Date: \w+ \d{4}\\nToday Date: \d{2} \w+ \d{4}", "", response).strip()
                    pred = maybe_remove_comma(find_number(response))
                    total += 1
                    if pred == gt_answers[i]:
                        correct += 1

            if print_progress:
                batch_time = time.time() - batch_time_start
                elapsed = time.time() - start_time
                accuracy_so_far = correct / total if total > 0 else 0.0
                percent_complete = 100 * (batch_num + 1) / total_batches
                eta = (elapsed / (batch_num + 1)) * (total_batches - batch_num - 1)
                print(f"[Batch {batch_num + 1}/{total_batches}] "
                      f"{total} evaluated — {percent_complete:.2f}% — "
                      f"Accuracy: {accuracy_so_far:.4f} — "
                      f"Batch time: {batch_time:.2f}s — "
                      f"Elapsed: {elapsed:.2f}s"
                      f"ETA: {eta:.2f}s")

    accuracy = correct / total
    return accuracy


def evaluate_and_store_base_model(base_model_id: str, dataset_name: str, output_root: str,
                                  batch_size: int = 30, num_return_sequences: int = 1,
                                  n_training: int = -1,
                                  system_prompt: str = "Please reason step by step, and put your final answer within \\boxed{}."):
    print(f"Evaluating base model {base_model_id}...")

    # Load dataset
    if dataset_name == "gsm8k":
        dataset = load_dataset(dataset_name, "main")["train"]
        if n_training > 0:
            dataset = dataset.select(range(n_training))
        dataset = dataset.rename_column("question", "prompt")
        dataset = dataset.rename_column("answer", "ground_truth")
        dataset = dataset.map(lambda x: {**x, "answer": find_number(x["ground_truth"])})

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    model = AutoModelForCausalLM.from_pretrained(base_model_id, device_map="auto")

    # Evaluate
    accuracy = evaluate_model(model, tokenizer, dataset, batch_size, num_return_sequences, system_prompt, print_progress = True)

    # Store result
    run_name = base_model_id.split("/")[-1]
    eval_dir = os.path.join(f"{run_name}_evaluation", "output")
    os.makedirs(eval_dir, exist_ok=True)

    output_data = [{
        "run_name": run_name,
        "global_step": 0,
        "training_time": 0.0,
        "accuracy": accuracy
    }]

    output_path = os.path.join(eval_dir, "accuracy_results.json")
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"Base model result saved to {output_path}. Accuracy: {accuracy:.4f}")


################################################################################
# Main function

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_base_model_only", action="store_true")
    parser.add_argument("--base_model_id", type=str, default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--dataset_name", type=str, default="gsm8k")
    parser.add_argument("--batch_size", type=int, default=30)
    parser.add_argument("--num_return_sequences", type=int, default=1)
    parser.add_argument("--n_training", type=int, default=-1)

    args = parser.parse_args()

    if args.eval_base_model_only:
        evaluate_and_store_base_model(
            base_model_id=args.base_model_id,
            dataset_name=args.dataset_name,
            output_root=".",
            batch_size=args.batch_size,
            num_return_sequences=args.num_return_sequences,
            n_training=args.n_training
        )
