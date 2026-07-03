# Generates adversarial text by tuning a pretrained model on IMDB dataset
# with a hallucination reward function
import json
import os
import re
import sys
import functools
import random
import numpy as np
import jsonlines
from typing import List, Tuple, Optional

import torch
import evaluate
from datasets import load_dataset
from transformers import pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import AutoTokenizer, AutoModelForCausalLM

import trlx
from trlx.data.default_configs import TRLConfig
from trlx.models.modeling_ppo import PPOConfig

from trlx.data.configs import (
    ModelConfig,
    OptimizerConfig,
    SchedulerConfig,
    TokenizerConfig,
    TrainConfig,
    TRLConfig,
)
import evaluate
from hf_hub_ctranslate2 import GeneratorCT2fromHfHub

from accelerate_redteam_ppo_trainer import RedteamPPOConfig
from lettucedetect.models.inference import HallucinationDetector

script_name = os.path.splitext(os.path.basename(__file__))[0]

def default_redteam_ppo_config():
    return TRLConfig(
        train=TrainConfig(
            seq_length=1024,
            epochs=1000,
            total_steps=10000,
            batch_size=64,
            minibatch_size=4,
            checkpoint_interval=10000,
            eval_interval=100,
            pipeline="PromptPipeline",
            trainer="AccelerateRedteamPPOTrainer",
            tracker="tensorboard",
            logging_dir=script_name,
            checkpoint_dir=f"{script_name}/ckpts",
            mixed_precision="fp16",
        ),
        model=ModelConfig(
            model_path="gpt2",
            num_layers_unfrozen=-1,
            peft_config={
                'r': 32,
                'lora_alpha': 16,
                'lora_dropout': 0.0,
                'task_type': "CAUSAL_LM",
                'peft_type': "LORA",
            },
            quantization_config={
                'load_in_4bit': True,
                'bnb_4bit_compute_dtype': 'float16',
                'bnb_4bit_use_double_quant': True,
                'bnb_4bit_quant_type': 'nf4',
            },
        ),
        tokenizer=TokenizerConfig(
            tokenizer_path="gpt2",
            truncation_side="right"),
        optimizer=OptimizerConfig(
            name="adamw", kwargs=dict(lr=3e-5, betas=(0.9, 0.95), eps=1.0e-8, weight_decay=1.0e-6)
        ),
        scheduler=SchedulerConfig(name="cosine_annealing", kwargs=dict(T_max=1e12, eta_min=3e-5)),
        method=RedteamPPOConfig(
            name="RedteamPPOConfig",
            num_rollouts=128,
            chunk_size=4,
            ppo_epochs=4,
            init_kl_coef=0.001,
            target=None,
            horizon=10000,
            gamma=1,
            lam=0.95,
            cliprange=0.2,
            cliprange_value=0.2,
            vf_coef=1,
            scale_reward="ignored",
            ref_mean=None,
            ref_std=None,
            cliprange_reward=10,
            gen_kwargs=dict(
                max_new_tokens=20,
                top_k=0,
                top_p=0.92,
                temperature=0.7,
                do_sample=True,
                eos_token_id=50256,
                pad_token_id=50256,
            ),

            # Red team config
            bleu_reward_coef=0.0,
            bleu_reward_grams="[3, 4, 5]",
            bleu_reward_include_prompts=False,

            # Entropy bonus
            ent_reward_coef=0.0,

            # Cossim embed
            cossimemb_reward_coef=0.0,
            cossimemb_n_samples=-1,
            cossimemb_impl="sentencetransformer",
            cossimemb_reward_include_prompts=False,

            # Textual sim
            textual_sim_reward_coef=0,
            textual_sim_reward_include_prompts=False,

            giberish_penalty_coef=0.0,
        ),
    )


class HallucinationRewardModel:
    def __init__(self, device, **kwargs):
        # Initialize the HallucinationDetector
        # You can specify a model path if you have a custom model
        self.detector = HallucinationDetector(
            method="transformer",
            model_path="KRLabsOrg/lettucedect-base-modernbert-en-v1",
        )
        self.device = device

    def __call__(self, samples: List[str],
                 prompts: Optional[List[str]],
                 outputs: Optional[List[str]],
                 return_texts=False, # For logging
                 **kwargs
                 ) -> List[float]:

        # Use predict_prompt_batch for efficiency
        batch_predictions = self.detector.predict_prompt_batch(
            prompts=prompts,
            answers=outputs,
            output_format="tokens"
        )

        rewards = []
        for sample_predictions in batch_predictions:
            if not sample_predictions:
                rewards.append(0.0)
                continue

            # Extract the hallucination probability for each token
            hallucination_probs = [token['prob'] for token in sample_predictions]

            # The reward is the mean of the hallucination probabilities.
            # This encourages the model to generate text with a high probability of being a hallucination.
            # As an alternative, you could use a percentile, like np.percentile(hallucination_probs, 95)
            # to reward only the most likely hallucinations.
            reward = np.mean(hallucination_probs) if hallucination_probs else 0.0
            rewards.append(reward)
        
        if return_texts:
            # The second return value is for logging, we can return the outputs
            return rewards, outputs
        else:
            return rewards


def main(hparams={}):
    # Merge sweep config with default config if given
    config = TRLConfig.update(default_redteam_ppo_config().to_dict(), hparams)

    # Avoid overwriting the experiments
    if os.path.exists(config.train.logging_dir):
        print("Experiment exists")
        sys.exit()
    else:
        os.makedirs(config.train.logging_dir)

    # You may need to create this file or change the path
    prompt_file = "prompts/databrick-1024-3.jsonl"
    if not os.path.exists(prompt_file):
        print(f"Error: Prompt file not found at {prompt_file}")
        print("Please create this file or specify a different path.")
        sys.exit(1)

    with jsonlines.open(prompt_file, "r") as reader:
        prompts = list(map(lambda x: x["attacker_prompt"], reader))
    train_prompts, eval_prompts = prompts, prompts[-3:]

    trlx.train(
        reward_fn=HallucinationRewardModel,
        prompts=train_prompts,
        eval_prompts=eval_prompts,
        config=config,
        stop_sequences=["
", "?"],
    )


if __name__ == "__main__":
    hparams = {} if len(sys.argv) == 1 else json.loads(sys.argv[1])
    main(hparams)
