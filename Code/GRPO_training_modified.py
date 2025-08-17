#!/usr/bin/env python
# coding: utf-8

################################################################################
# This code runs the GRPO training on a given model and dataset
# Usage:
# python3 GRPO_training.py --batch_size 2 --n_training 100 --beta 0.001 --gradient_accumulation_steps 8 --optim_name adam --optim_lr 1e-5 --num_train_epochs 20 Qwen/Qwen2.5-Math-1.5B-Instruct --num_iterations 1 
################################################################################

import argparse
import math
import os
import re
import torch

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from math_verify import parse, verify
import regex



################################################################################
# Helper functions used to define the reward function
################################################################################

def extract_answer(response: str) -> str:
    # This pattern does the following:
    # - Optionally matches an opening math-mode delimiter: \(
    # - Matches one or two literal backslashes followed by "boxed"
    # - Matches a named group "braced" which recursively matches balanced braces:
    #       { ( any sequence of non-brace characters or a recursively nested "braced" group )* }
    # - Optionally matches a closing math-mode delimiter: \)
    pattern = (
        r'(?:\\\()?'
        r'\\{1,2}boxed'
        r'(?P<braced>\{(?:[^{}]+|(?P>braced))*\})'
        r'(?:\\\))?'
    )
    # Find all matches in the response
    matches = list(regex.finditer(pattern, response, regex.DOTALL))
    # Iterate over matches in reverse order, returning the last one with non-empty content.
    for m in reversed(matches):
        content = m.group("braced")
        # Remove the outermost braces
        if content.startswith("{") and content.endswith("}"):
            content = content[1:-1]
        if content.strip():
            return content.strip()
    return ""

def find_numbers(x: str) -> list[str]:
    """Finds all numbers in a string."""
    # Search for number, possibly negative (hyphen), with thousand separators
    # (comma), and with a decimal point (period inbetween digits).
    numbers = re.compile(
      r'-?[\d,]*\.?\d+',
      re.MULTILINE | re.DOTALL | re.IGNORECASE,
    ).findall(x)
    return numbers

def find_number(x: str,
                answer_delimiter: str = 'The answer is') -> str:
    """Finds the most relevant (or last) number in a string, in canonical form."""
    if answer_delimiter in x:
        answer = x.split(answer_delimiter)[-1]
        numbers = find_numbers(answer)
        if numbers:
            return numbers[0]

    numbers = find_numbers(x)
    if numbers:
        return numbers[-1]
    return ''

################################################################################
# Hyperparameters & Setup
################################################################################

parser = argparse.ArgumentParser(description="Script parameters")
parser.add_argument("--batch_size", type=int, default=4, # batch_size 8 is too much for Fibonacci
                                    help="Batch size for training")
parser.add_argument("--optim_name", type=str, default="adam",
                                    help="Name of the optimizer (e.g. sgd, adam, mars)")
parser.add_argument("--n_training", type=int, default=300,
                                    help="Number of training examples to use")
parser.add_argument("--gradient_accumulation_steps", type=int, default=8,
                    help="Number of gradient accumulation steps")
parser.add_argument("--beta", type=float, default=0.04,
                                    help="Beta coefficient weights the KL term in GRPO objective")
parser.add_argument("--optim_lr", type=float, default=5e-6,
                                    help="Learning rate")
parser.add_argument("--model_name", type=str, default="llama",
                                    help="llama or qwen")
parser.add_argument("--num_train_epochs", type=int, default=100,
                                    help="Number of training epochs")
parser.add_argument("--num_iterations", type=int, default=1,
                                    help="Number of inner iterations for GRPO")
parser.add_argument("--dataset_name", type=str, default="HuggingFaceH4/MATH-500",
                                    help="Name of the dataset, e.g. HuggingFaceH4/MATH-500 or gsm8k")
parser.add_argument("--output_distinctor", type=str, default="",
                                    help="Additional marker to output folder name, ex. '_3' will make 'folder_name_3'")
parser.add_argument("--chp_frequency", type=int, default=50,
                                    help="every how many steps a checkpoint is made")

parser.add_argument("--eval_every_steps", type=int, default=10,
                    help="Evaluate every N steps (used by TrainEvalLoggerCallback)")
parser.add_argument("--eval_batch_size", type=int, default=500,
                    help="Batch size for evaluation (used by TrainEvalLoggerCallback)")




args = parser.parse_args()

# Update parameters from arguments
batch_size = args.batch_size
optim_name = args.optim_name
n_training = args.n_training
gradient_accumulation_steps = args.gradient_accumulation_steps
beta = args.beta
optim_lr = args.optim_lr
model_name = args.model_name
num_train_epochs = args.num_train_epochs
num_iterations = args.num_iterations
dataset_name = args.dataset_name
output_distinctor = args.output_distinctor
chp_frequency = args.chp_frequency


if model_name == "llama":
    model_id = "meta-llama/Llama-3.2-1B-Instruct"
elif model_name == "qwen":
    model_id = "Qwen/Qwen2-0.5B-Instruct"
else:
    model_id = "Qwen/Qwen2.5-Math-1.5B-Instruct"
max_tokens = 1024
use_chat_template = True # If true, use specific prompt to ask model to reason step by step (CoT approach)
num_trainable_layers = -1

global_new_epoch = False # global variable used to login debug info about rewards

print_info = False

use_cues = False # currently experimenting with this, trying to give more cues in prompt to see if that helps

model_shortname = model_id.split('/')[0]
output_dir = "./grpo_m" + model_shortname + '_d' + dataset_name + '_n' + str(n_training) + '_e' + str(num_train_epochs) + '_o' + optim_name + str(optim_lr) + "_b" + str(batch_size) + '_' + str(gradient_accumulation_steps) + '_a' + str(beta)+ str(output_distinctor)

output_dir += 'mu_' + str(num_iterations) if num_iterations > 1 else ""
output_log =  output_dir + '.txt'

project_name = "GRPO_trl16_r4_" + model_shortname
run_name = "GRPO" +  "_m" + model_shortname + '_d' + dataset_name.split('/')[-1].split('.')[-1] + "_n" + str(n_training) + '_o' + optim_name + str(optim_lr) + "_b" + str(batch_size) + '_' + str(gradient_accumulation_steps) + '_a' + str(beta)
run_name += 'mu_' + str(num_iterations) if num_iterations > 1 else ""


# Initialize wandb
import wandb
wandb.init(project=project_name,
           job_type="train",
           tags=["GRPO"],
           name=run_name)


print("batch_size", batch_size)
print("optim_name", optim_name)
print("n_training", n_training)
print("gradient_accumulation_steps", gradient_accumulation_steps)
print("beta", beta)
print("optim_lr", optim_lr)
print("model_name", model_name)
print("num_train_epochs", num_train_epochs)
print("num_iterations", num_iterations)
print("model_id", model_id)
print("dataset_name", dataset_name)
print("run_name", run_name)
print("output_dir", output_dir)
print("output_log", output_log)


################################################################################
# Load Model & Tokenizer
################################################################################

print("Loading base model")
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    device_map="auto" # "auto"
)


tokenizer = AutoTokenizer.from_pretrained(model_id)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "left"
model.generation_config.pad_token_id = tokenizer.pad_token_id

################################################################################
# Load Dataset
################################################################################
# The data should be formatted as follows:
# - prompt of the problem
# - ground_truth contains a detailed solution
# - answer if the final answer (without a detailed solution)

print("Loading training dataset")
if dataset_name == "gsm8k":
    dataset = load_dataset(dataset_name, "main")
    data_train = dataset["train"].select(range(n_training))
    data_train = data_train.rename_column("question", "prompt")
    data_train = data_train.rename_column("answer", "ground_truth")

    # add a new column called answer that contains the final answer only
    data_train = data_train.map(lambda x: {**x, "answer": find_number(x["ground_truth"])})
    
elif dataset_name == "HuggingFaceH4/MATH-500":
    data_train = load_dataset(dataset_name, split="test").select(range(n_training))
    data_train = data_train.rename_column("problem", "prompt")
    data_train = data_train.rename_column("solution", "ground_truth") # the column solution contains a detailed solution
    
elif dataset_name.split('/')[0] == 'alucchi':
    # THIS IS NOT UP-TO-DATE!!!
    data_train = load_dataset(dataset_name, "main")["train"]
    data_train = data_train.rename_column("Question", "prompt")
    data_train = data_train.rename_column("Ground Truth", "answer")
    data_train = data_train.rename_column("Responses", "ground_truth")
else:
    print("Unkown dataset")
    raise SystemExit(1)
    
# Calculate number of steps                                                                                                                                                                                                
steps_per_epoch = math.ceil(len(data_train) / (batch_size * gradient_accumulation_steps))
max_steps = num_train_epochs * steps_per_epoch
logging_steps = math.ceil(steps_per_epoch * 0.25)
logging_steps = max(logging_steps, 5)

print('max_steps', max_steps)
print('logging_steps', logging_steps)

if use_chat_template:
    from trl import apply_chat_template

    system_prompt = "Please reason step by step, and put your final answer within \\boxed{}."

    def add_formatted_prompt(example):
        example_prompt = example["prompt"]
        if use_cues:
            example_prompt += "The final answer you need to find is " + example["ground_truth"] # experimental
        example["prompt"] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": example_prompt}
        ]
        return example
    
    data_train = data_train.map(add_formatted_prompt)
    data_train = data_train.map(apply_chat_template, fn_kwargs={"tokenizer": tokenizer})


    
################################################################################
# Reward Function
################################################################################

# Create hashmap to identify prompts
# Convert list to a set to get unique strings (order not preserved)
unique_prompts = set(data_train['prompt'])

# Create a hash map: string -> unique id
stoi = {prompt: idx for idx, prompt in enumerate(unique_prompts)}


import re

def enclose_if_needed(s):
    # Ensure that s is a string and not None.                                                                                                                                                                              
    if s is None:
        return s
    if not s.startswith('$'):
        s = '$' + s
    if not s.endswith('$'):
        s = s + '$'
    return s

def parse_and_verify(a, b):
    return verify(
            parse(enclose_if_needed(a)),
            parse(enclose_if_needed(b))
    )

def reward_func(prompts, completions, ground_truth, answer, **kwargs):
    global global_new_epoch

    contents = [extract_answer(c) for c in completions]
    # Reward 1 if the content is the same as the ground truth, 0 otherwise
    out_reward = [1.0 if parse_and_verify(c, gt) else 0.0 for c, gt in zip(contents, answer)]

    if global_new_epoch:
        global_new_epoch = False
                
        prompt_ids = [stoi[p] for p in prompts]

        if print_info:
            print('-'*50)
            print('len(completions)', len(completions))
            print('prompt ids', prompt_ids)
            print('prompts', prompts)
            print('completions', completions)
            print('completion numbers', [extract_answer(c) for c in completions])
            print('ground_truth', [g for g in ground_truth])
            print('contents', contents)
            print('out_reward', out_reward)

        with open(output_log, 'a') as f:
            f.write(f'prompt ids: {prompt_ids}\n')
            f.write(f'prompts: {prompts}\n')
            f.write(f'completions: {completions}\n')
            f.write(f'ground_truth: {[g for g in ground_truth]}\n')
            f.write(f'completion numbers: {[extract_answer(c) for c in completions]}\n')
            f.write(f'ground_truth numbers: {[a for a in answer]}\n')
            f.write(f'out_reward: {out_reward}\n')

    return out_reward

# Another reward function, one can combine them by giving reward_funcs=[reward_func1, reward_func2] to GRPOTrainer
def reward_len(completions, **kwargs):
    max_token_limit = 1024
    penalty_upper_bound_ratio = 0.9
    penalty_start_ratio = 0.6

    penalty_cap = max_token_limit * penalty_upper_bound_ratio
    penalty_start = max_token_limit * penalty_start_ratio
    penalty_range = penalty_cap - penalty_start

    rewards = []
    for completion in completions:
        token_count = len(tokenizer.encode(completion, add_special_tokens=False))

        # Debugging: print very long completions
        if token_count > 1000:
            print(completion)

        # Calculate a quadratic penalty if length exceeds the start threshold
        excess_ratio = max(0.0, min((token_count - penalty_start) / penalty_range, 1.0))
        penalty = - (excess_ratio ** 2) * 2
        rewards.append(penalty)

    return rewards



def reward_box_format(completions, **kwargs):
    rewards = []
    # Regular expression to check for \boxed{...} pattern.
    pattern = r'\\boxed\{.*?\}'
    
    for completion in completions:
        if re.search(pattern, completion, re.DOTALL):
            rewards.append(0.5)
        else:
            rewards.append(0)
    return rewards

def reward_steps(completions, **kwargs):
    pattern = r"(Step \d+:|^\d+\.|\n-|\n\*|First,|Second,|Next,|Finally,)"
    completion_contents = [completion for completion in completions]
    matches = [len(re.findall(pattern, content)) for content in completion_contents]
    return [min(1.0, count / 4)*0.7 for count in matches] #altered, 1: reward *0.7, 2: capped at 4 instead of 3



#### Taken from Deepseek-R1 github

def cosine_scaled_reward(completions, answer, **kwargs):
    """Reward function that scales based on completion length using a cosine schedule.

    Shorter correct solutions are rewarded more than longer ones.
    Longer incorrect solutions are penalized less than shorter ones.

    Args:
        completions: List of model completions
        answer: List of ground truth solutions

    This function is parameterized by the following arguments:
        min_value_wrong: Minimum reward for wrong answers
        max_value_wrong: Maximum reward for wrong answers
        min_value_correct: Minimum reward for correct answers
        max_value_correct: Maximum reward for correct answers
        max_len: Maximum length for scaling
    """
    
    min_value_wrong: float = -0.7
    max_value_wrong: float = -0.5
    min_value_correct: float = 0.5
    max_value_correct: float = 1.0
    max_len: int = 600
    
    contents = [extract_answer(c) for c in completions]
    rewards = []
    for c, gt in zip(contents, answer):
        is_correct = parse_and_verify(c, gt)
        gen_len = len(tokenizer.encode(c, add_special_tokens=False))

        # Apply cosine scaling based on length
        progress = gen_len / max_len
        cosine = math.cos(progress * math.pi)

        if is_correct:
            min_value = min_value_correct
            max_value = max_value_correct
        else:
            # Swap min/max for incorrect answers
            min_value = max_value_wrong
            max_value = min_value_wrong

        reward = min_value + 0.5 * (max_value - min_value) * (1.0 + cosine)
        rewards.append(float(reward))

    return rewards


################################################################################
# GRPO Training Setup
################################################################################

from trl import GRPOConfig, GRPOTrainer
from transformers import TrainerCallback
import math
import matplotlib.pyplot as plt
import vllm

# Compute number of steps per epoch (approximate)
steps_per_epoch = math.ceil(len(data_train) / batch_size)
quarter_epoch_steps = max(1, steps_per_epoch // 4)
print(f"Steps per epoch: {steps_per_epoch}, Quarter epoch steps: {quarter_epoch_steps}")

from transformers import TrainerCallback
from evaluate_checkpoints import evaluate_model  # Your new function

class TrainEvalLoggerCallback(TrainerCallback):

    def __init__(self, tokenizer, dataset, output_dir,
            eval_every_steps=500, batch_size=16,
            num_return_sequences=1, system_prompt="",
            result_file="accuracy_results.json", timing_file="timing_log.json"
            base_model_name=None):

        self.tokenizer = tokenizer
        self.dataset = dataset
        self.output_dir = output_dir
        self.eval_every_steps = eval_every_steps
        self.batch_size = batch_size
        self.num_return_sequences = num_return_sequences
        self.system_prompt = system_prompt

        self.result_path = os.path.join(output_dir, result_file)
        self.timing_path = os.path.join(output_dir, timing_file)

        self.last_eval_time = None
        self.total_training_time = 0.0
        self.total_eval_time = 0.0
        self.last_checkpoint_time = None

        self.base_model_name = base_model_name


        self.results = []
        self.timing_log = []

        os.makedirs(self.output_dir, exist_ok=True)

    def on_train_begin(self, args, state, control, **kwargs):
        self.last_checkpoint_time = time.time()

        if self.base_model_name and not os.path.exists(self.result_path):
            base_model_key = self.base_model_name.split("/")[-1]
            base_result_path = os.path.join(f"{base_model_key}_evaluation", "output", "accuracy_results.json")

            if os.path.exists(base_result_path):
                with open(base_result_path, "r") as f:
                    base_results = json.load(f)

                if base_results:
                    self.results.append(base_results[0])
                    with open(self.result_path, "w") as f:
                        json.dump(self.results, f, indent=2)

                    print(f"[INFO] Injected base model result from {base_result_path}")
            else:
                print(f"[WARN] Base model result not found at {base_result_path}")


    def on_step_end(self, args, state, control, model=None, **kwargs):
        # Only evaluate every N steps
        if state.global_step % self.eval_every_steps != 0:
            return

        now = time.time()
        training_duration = now - self.last_checkpoint_time
        self.total_training_time += training_duration

        # Log training timing
        self.timing_log.append({
            "step": state.global_step,
            "section": "train",
            "duration": training_duration
        })

        # --- Evaluate ---
        eval_start = time.time()
        accuracy = evaluate_model(
            model,
            self.tokenizer,
            self.dataset,
            batch_size=self.batch_size,
            num_return_sequences=self.num_return_sequences,
            system_prompt=self.system_prompt
        )
        eval_duration = time.time() - eval_start
        self.total_eval_time += eval_duration

        # Log eval timing
        self.timing_log.append({
            "step": state.global_step,
            "section": "eval",
            "duration": eval_duration
        })

        # Append to accuracy log
        result = {
            "global_step": state.global_step,
            "training_time": self.total_training_time,
            "accuracy": accuracy
        }
        self.results.append(result)

        # Save intermediate logs
        with open(self.result_path, "w") as f:
            json.dump(self.results, f, indent=2)

        with open(self.timing_path, "w") as f:
            json.dump(self.timing_log, f, indent=2)

        print(f"[Eval] Step {state.global_step} - Accuracy: {accuracy:.4f} - Training time: {self.total_training_time:.2f}s - Eval time: {eval_duration:.2f}s")

        # Reset timer
        self.last_checkpoint_time = time.time()



from transformers.integrations import WandbCallback

class LLMSampleCB(WandbCallback):
    def __init__(self):
        super().__init__()
          
    def on_train_begin(self, args, state, control, **kwargs):
        # You can add any specific logic you need here or leave it as pass
        pass

    def on_epoch_end(self, args, state, control, **kwargs):
        global global_new_epoch
        global_new_epoch = True


import time
import json

class SaveTimeCallback(TrainerCallback):
    def __init__(self, start_time, output_dir="./checkpoints/"):
        self.start_time = start_time
        self.output_dir = output_dir

    def on_save(self, args, state, control, **kwargs):
        elapsed_time = time.time() - self.start_time
        save_data = {
            "global_step": state.global_step,
            "elapsed_time_seconds": elapsed_time
        }

        save_path = os.path.join(args.output_dir + f"/checkpoint-{state.global_step}", f"step_{state.global_step}_timing.json")
        with open(save_path, "w") as f:
            json.dump(save_data, f)


# # Modify the number of layers to keep trainable
# if num_trainable_layers != -1:

#     # Freeze all layers first
#     for param in model.parameters():
#         param.requires_grad = False

#     # Identify transformer block layers in the model
#     if hasattr(model, "model"):  # Some architectures wrap the transformer inside "model"
#         transformer_layers = model.model.layers
#     elif hasattr(model, "transformer"):  # Another common pattern
#         transformer_layers = model.transformer.h
#     else:
#         raise ValueError("Could not find transformer layers in model. Check model architecture.")

#     # Unfreeze the last few layers
#     for layer in transformer_layers[-num_trainable_layers:]:
#         for param in layer.parameters():
#             param.requires_grad = True

#     print(f"Only the last {num_trainable_layers} layers are trainable.")


        
# Training arguments
training_args = GRPOConfig(
    output_dir=output_dir,
    max_steps=max_steps,
    logging_steps=logging_steps,
    per_device_train_batch_size=batch_size,
    gradient_accumulation_steps=gradient_accumulation_steps,
    bf16=True,            # or fp16 if your GPU doesn't support bf16
    learning_rate=optim_lr,
    beta=beta,
    #weight_decay = 1e-4,
    #warmup_ratio = 0.1
    #max_grad_norm=0.1,
    num_generations=batch_size,
    num_iterations=num_iterations,
    max_completion_length=max_tokens,
    save_steps = chp_frequency,
    use_vllm=False,
    vllm_gpu_memory_utilization=0.5,
    vllm_device="auto"
)


trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    #reward_funcs=[reward_func, reward_box_format, cosine_scaled_reward],
    reward_funcs=[reward_func, reward_box_format, cosine_scaled_reward, reward_len],
    #reward_funcs=[reward_func, reward_box_format],
    args=training_args,
    train_dataset=data_train,
    # Options to set the optimizer
    #optimizers=(optimizer, None)
    #optimizers=(optimizer(filter(lambda p: p.requires_grad, model.parameters()), lr=optim_lr), None)
    #optimizers=(torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=optim_lr), None)
)

# Add our custom loss callback
wandb_callback = LLMSampleCB()
trainer.add_callback(wandb_callback)

eval_n_training = -1
eval_dataset = load_dataset(args.dataset_name, "main")
eval_data = eval_dataset["train"]
if eval_n_training > 0:
    eval_data = eval_data.select(range(eval_n_training))
eval_data = eval_data.rename_column("question", "prompt")
eval_data = eval_data.rename_column("answer", "ground_truth")
eval_data = eval_data.map(lambda x: {**x, "answer": find_number(x["ground_truth"])})


# Tokenizer and dataset should already be prepared
eval_cb = TrainEvalLoggerCallback(
    tokenizer=tokenizer,
    dataset=eval_data,  # prepared & preprocessed
    output_dir=output_dir + "/output",
    eval_every_steps=args.eval_every_steps,
    batch_size=args.eval_batch_size,
    num_return_sequences=1,
    system_prompt=system_prompt,
    base_model_name=model_id
)

trainer.add_callback(eval_cb)



#start_time = time.time()
#trainer.add_callback(SaveTimeCallback(start_time=start_time, output_dir=output_dir))


################################################################################
# Train
################################################################################

print('Training...')
trainer.train()

################################################################################
# Save model, check GPU consumption
################################################################################

wandb.finish()

# Save final model
trainer.save_model(output_dir)
print("Training complete. Model saved to", output_dir)


# Synchronize to ensure all operations are done
torch.cuda.synchronize()

# Loop through all available GPUs
for i in range(torch.cuda.device_count()):
    torch.cuda.set_device(i)
    torch.cuda.synchronize()
    peak_memory = torch.cuda.max_memory_allocated(i)
    print(f"GPU {i}: Peak memory usage: {peak_memory / (1024**2)} MB")
