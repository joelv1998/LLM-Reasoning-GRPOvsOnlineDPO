import argparse
import math
import os
import re
import torch
import random
import time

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
parser.add_argument("--batch_size", type=int, default=4,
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
parser.add_argument(
    "--judge_type", type=str, default="tiered_pairwise",
    choices=["tiered", "length", "custom", "tiered_pairwise"],
    help="Type of judge to use: 'tiered', 'length', or 'custom' (default)"
)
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
judge_type=args.judge_type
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
gradient_accumulation_steps = 0 #### using default for gradient accumulation in config

output_dir = "./dpo_m" + model_shortname + '_d' + dataset_name + '_n' + str(n_training) + '_e' + str(num_train_epochs) + '_o' + optim_name + str(optim_lr) + "_b" + str(batch_size) + '_' + str(gradient_accumulation_steps) + '_a' + str(beta) + str(output_distinctor)
output_dir += 'mu_' + str(num_iterations) if num_iterations > 1 else ""
output_log =  output_dir + '.txt'

project_name = "DPO_trl16_r4_" + model_shortname
run_name = "DPO" +  "_m" + model_shortname + '_d' + dataset_name.split('/')[-1].split('.')[-1] + "_n" + str(n_training) + '_o' + optim_name + str(optim_lr) + "_b" + str(batch_size) + '_' + str(gradient_accumulation_steps) + '_a' + str(beta)
run_name += 'mu_' + str(num_iterations) if num_iterations > 1 else ""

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

# Initialize wandb
import wandb
wandb.init(project=project_name,
           job_type="train",
           tags=["DPO"],
           name=run_name)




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
steps_per_epoch = math.ceil(len(data_train) / (batch_size))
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
# Judges
################################################################################


##### Reward Pairwise Judge
from trl.trainer import BasePairwiseJudge
from trl.trainer import BaseRankJudge

import re, math, random

class RewardPairwiseJudge(BasePairwiseJudge):

    def enclose_if_needed(self, s):
        if s is None:
            return s
        if not s.startswith('$'):
            s = '$' + s
        if not s.endswith('$'):
            s = s + '$'
        return s

    def parse_and_verify(self, a, b):
        return verify(
            parse(self.enclose_if_needed(a)),
            parse(self.enclose_if_needed(b))
        )

    def cosine_scaled_reward(self, completions, answers):
        min_value_wrong = -1.0
        max_value_wrong = -0.5
        min_value_correct = 0.5
        max_value_correct = 1.0
        max_len = 1000

        rewards = []
        for c, gt in zip(completions, answers):
            pred = extract_answer(c)
            is_correct = self.parse_and_verify(pred, gt)
            gen_len = len(tokenizer.encode(c, add_special_tokens=False))
            progress = gen_len / max_len
            cosine = math.cos(progress * math.pi)

            if is_correct:
                min_value = min_value_correct
                max_value = max_value_correct
            else:
                min_value = max_value_wrong
                max_value = min_value_wrong

            reward = min_value + 0.5 * (max_value - min_value) * (1.0 + cosine)
            rewards.append(float(reward))
        return rewards

    def reward_accuracy(self, completions, answers):
        return [1.0 if self.parse_and_verify(extract_answer(c), a) else 0.0 for c, a in zip(completions, answers)]

    def reward_box_format(self, completions):
        pattern = r'\\boxed\{.*?\}'
        return [0.8 if re.search(pattern, c, re.DOTALL) else 0.0 for c in completions]

    def reward_steps(self, completions):
        pattern = r"(Step \d+:|^\d+\.|\n-|\n\*|First,|Second,|Next,|Finally,)"
        return [min(1.0, len(re.findall(pattern, c)) / 3) for c in completions]

    def judge(self, prompts, completions, answers, shuffle_order: bool = False) -> list[int]:
        decisions = []

        for i, (prompt, pair, answer) in enumerate(zip(prompts, completions, answers)):
            if len(pair) != 2:
                decisions.append(-1)
                continue

            c1, c2 = pair
            comp_list = [c1, c2]

            acc_rewards = self.reward_accuracy(comp_list, [answer] * len(comp_list))
            cosine_rewards = self.cosine_scaled_reward(comp_list, [answer] * len(comp_list))
            box_rewards = self.reward_box_format(comp_list)
            step_rewards = self.reward_steps(comp_list)

            def score(idx):
                return (
                    acc_rewards[idx],   # Prefer accuracy
                    cosine_rewards[idx],# Cosine scaled length preference
                    box_rewards[idx],   # Prefer boxed
                    step_rewards[idx]   # Prefer more steps
                )

            scores = [score(0), score(1)]
            better = 0 if scores[0] > scores[1] else 1
            decisions.append(better)

            # Optional debug
            debug_prints = False
            if random.random() < 0.01 and debug_prints:
                print("\n=== Pairwise Debug ===")
                print(f"Prompt: {prompt}")
                print(f"Ground Truth: {answer}")
                print(f"Chosen: {'c0' if better == 0 else 'c1'}")
                for idx, comp in enumerate(comp_list):
                    print(f"\n-- Completion {idx} --")
                    print(f"{comp.strip()}")
                    print(f"Extracted: {extract_answer(comp)}")
                    print(f"Acc: {acc_rewards[idx]:.3f}, Cos: {cosine_rewards[idx]:.3f}, Box: {box_rewards[idx]:.3f}, Steps: {step_rewards[idx]:.3f}")
                    print(f"Score tuple: {scores[idx]}")

        return decisions




##### Tiered Pairwise judge
from trl.trainer import BasePairwiseJudge
class TieredPairwiseJudge(BasePairwiseJudge):

    def enclose_if_needed(self, s):
        if s is None:
            return s
        if not s.startswith('$'):
            s = '$' + s
        if not s.endswith('$'):
            s = s + '$'
        return s

    def parse_and_verify(self, a, b):
        return verify(
            parse(self.enclose_if_needed(a)),
            parse(self.enclose_if_needed(b))
        )

    def reward_accuracy(self, completions, answers):
        return [1.0 if self.parse_and_verify(extract_answer(c), a) else 0.0 for c, a in zip(completions, answers)]

    def reward_box_format(self, completions):
        pattern = r'\\boxed\{.*?\}'
        return [1 if re.search(pattern, c, re.DOTALL) else 0 for c in completions]

    def reward_steps(self, completions):
        pattern = r"(Step \d+:|^\d+\.|\n-|\n\*|First,|Second,|Next,|Finally,)"
        return [min(len(re.findall(pattern, c)), 3) for c in completions]

    def token_length(self, completions):
        return [len(tokenizer.encode(c, add_special_tokens=False)) for c in completions]

    def judge(self, prompts, completions,answers,  shuffle_order: bool = False) -> list[int]:
        # completions is List[List[str]] – each inner list has exactly two completions
        decisions = []
        #shuffle_order = False  # hard-disable any shuffling logic

        for i, (prompt, pair, answer) in enumerate(zip(prompts, completions, answers)):
            if len(pair) != 2:
                decisions.append(-1)
                continue

            c1, c2 = pair

            comp_list = [c1, c2]
            box_flags = self.reward_box_format(comp_list)
            accuracy_flags = self.reward_accuracy(comp_list, [answer]*len(comp_list))  # compare each to the other
            step_scores = self.reward_steps(comp_list)
            lengths = self.token_length(comp_list)

            def score(idx):
                box = box_flags[idx]
                acc = accuracy_flags[idx]
                steps = step_scores[idx]
                length = lengths[idx]

                if acc:
                    length_score = -abs(length - 100)
                else:
                    length_score = -abs(length - 600)

                return (
                    box,         # Prefer boxed
                    acc,         # Prefer accurate
                    steps,       # Prefer more steps
                    length_score  # Length preference
                )

            scores = [score(0), score(1)]
            better = 0 if scores[0] > scores[1] else 1
            decisions.append(better)

            # Optional debug
            debug_prints = False
            if random.random() < 0.01 and debug_prints:
                print("\n=== Pairwise Debug ===")
                print(f"Prompt: {prompt}")
                print(f"Ground Truth: {answer}")
                print(f"Chosen: {'c0' if better == 0 else 'c2'}")
                for idx, comp in enumerate(comp_list):
                    print(f"\n-- Completion {idx} --")
                    print(f"{comp.strip()}")
                    print(f"Extracted: {extract_answer(comp)}")
                    print(f"Box: {box_flags[idx]}, Acc: {accuracy_flags[idx]}, Steps: {step_scores[idx]}, Len: {lengths[idx]}")
                    print(f"Score tuple: {scores[idx]}")

        return decisions



##### Just for testing purposes.
class LengthBasedJudge(BaseRankJudge):
    def __init__(self):
        super().__init__()

    def reward_length(self, completions):
        """
        Reward shorter completions with higher score.
        Scales rewards so shorter texts get values near 1.0 and longer near 0.0.
        """
        lengths = [len(c) for c in completions]
        max_len = max(lengths)+1 if lengths else 1
        rewards = [1.0 - (l / max_len) for l in lengths]
        return rewards

    def judge(self, prompts, completions, answers, shuffle_order: bool = True):
        all_ranks = []

        for i, (prompt, comp_list, answer) in enumerate(zip(prompts, completions, answers)):

            if shuffle_order:
                indices = list(range(len(comp_list)))
                random.shuffle(indices)
                shuffled_comps = [comp_list[j] for j in indices]
            else:
                indices = list(range(len(comp_list)))
                shuffled_comps = comp_list

            # Just use the length-based rewards
            length_rewards = self.reward_length(shuffled_comps)

            # Rank: higher reward = better
            ranked_indices = sorted(range(len(length_rewards)), key=lambda idx: -length_rewards[idx])

            # If we shuffled, map back to original indices
            if shuffle_order:
                unshuffled_ranks = [0] * len(comp_list)
                for rank, shuffled_idx in enumerate(ranked_indices):
                    unshuffled_ranks[indices[shuffled_idx]] = rank
                all_ranks.append(unshuffled_ranks)
            else:
                all_ranks.append(ranked_indices)

        return all_ranks







################################################################################
# DPO Trainer Code change
################################################################################
from trl import OnlineDPOConfig, PairRMJudge
from my_online_dpo_trainer import OnlineDPOTrainer #### Importing OnlineDPOTrainer from my changed code
from transformers import TrainerCallback
from transformers.integrations import WandbCallback
from trl.trainer.utils import DPODataCollatorWithPadding



class BoxScoreCallback(TrainerCallback):
    def __init__(self):
        super().__init__()

    def on_step_end(self, args, state, control, **kwargs):
        # kwargs will include 'logs', 'model', 'train_dataloader', etc.
        trainer = kwargs.get("trainer", None)
        if trainer is None:
            return control

        # Access the current batch of generated completions
        # Note: OnlineDPOTrainer stores the last batch of samples in `trainer.samples`
        samples = getattr(trainer, "samples", None)
        if samples is None:
            return control

        chosen_completions = samples["chosen_responses"]

        # Apply your "A" condition: does it contain 'answer'?
        def reward_box_format(self, completions):
            pattern = r'\\boxed\{.*?\}'
            return [1 if re.search(pattern, c, re.DOTALL) else 0 for c in completions]


        Box_scores = reward_box_format(chosen_completions)
        avg_box_score = sum(Box_scores) / len(Box_scores)

        # Log to wandb
        wandb.log({
            "custom/avg_Box_format": avg_Box_score
        }, step=state.global_step)

        return control


import json

from transformers import TrainerCallback
from evaluate_checkpoints import evaluate_model

class TrainEvalLoggerCallback(TrainerCallback):

    def __init__(self, tokenizer, dataset, output_dir, 
            eval_every_steps=500, batch_size=16, 
            num_return_sequences=1, system_prompt="", 
            result_file="accuracy_results.json", timing_file="timing_log.json",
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

        self.results = []
        self.timing_log = []

        self.base_model_name = base_model_name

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




class MyDPODataCollatorWithPadding(DPODataCollatorWithPadding):
    def __call__(self, features):
        batch = super().__call__(features)
        # Pass through the `answer` field
        if "answer" in features[0]:  # ✅ only when available
            batch["answer"] = [f["answer"] for f in features]
        return batch



################################################################################
# DPO Training Setup
################################################################################

steps_per_epoch = math.ceil(len(data_train) / batch_size)
quarter_epoch_steps = max(1, steps_per_epoch // 4)
print(f"Steps per epoch: {steps_per_epoch}, Quarter epoch steps: {quarter_epoch_steps}")

class LLMSampleCB(WandbCallback):
    def __init__(self):
        super().__init__()
          
    def on_train_begin(self, args, state, control, **kwargs):
        # You can add any specific logic you need here or leave it as pass
        pass

    def on_epoch_end(self, args, state, control, **kwargs):
        global global_new_epoch
        global_new_epoch = True


if args.judge_type == "tiered":
    judge = TieredPairwiseJudge() #the normal Tiered removed
elif args.judge_type == "tiered_pairwise": #this is the default
    judge = TieredPairwiseJudge()
elif args.judge_type == "length":
    judge = LengthBasedJudge() #just for testing
else:
    judge = RewardPairwiseJudge()


training_args = OnlineDPOConfig(
    output_dir=output_dir,
    logging_steps=logging_steps,
    max_steps=max_steps,
    bf16=True,
    max_new_tokens=max_tokens,
    max_length=2*max_tokens,
    learning_rate=optim_lr,
    per_device_train_batch_size=batch_size,
    #gradient_accumulation_steps=gradient_accumulation_steps, try with default
    beta=beta,
    temperature = 0.8,
    save_steps=chp_frequency,
)




trainer = OnlineDPOTrainer(
    model=model, 
    data_collator=MyDPODataCollatorWithPadding(pad_token_id=tokenizer.pad_token_id),
    judge=judge, 
    args=training_args, 
    processing_class=tokenizer, 
    train_dataset=data_train
)



wandb_callback = LLMSampleCB()
trainer.add_callback(wandb_callback)
trainer.add_callback(BoxScoreCallback())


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
