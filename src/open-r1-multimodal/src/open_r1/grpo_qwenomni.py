# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# import debugpy
# try:
#     # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
#     debugpy.listen(("localhost", 9501))
#     print("Waiting for debugger attach")
#     debugpy.wait_for_client()
# except Exception as e:
#     pass
import logging
import os
import re
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional
import pathlib


from PIL import Image
from torch.utils.data import Dataset
# from transformers import Qwen2VLForConditionalGeneration

from math_verify import parse, verify
from open_r1.trainer import VLMGRPOTrainer, GRPOConfig
from open_r1.vlm_modules import *
from trl import ModelConfig, ScriptArguments, TrlParser, get_peft_config
from transformers import TrainingArguments
import yaml
import json
import random
import math

import whisper
import librosa
from decord import VideoReader, cpu, AudioReader
import numpy as np

# ----------------------- Fix the flash attention bug in the current version of transformers -----------------------
# from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLVisionFlashAttention2, apply_rotary_pos_emb_flashatt, flash_attn_varlen_func
import torch
from typing import Tuple
import copy
from qwen_omni_utils import process_mm_info
import av

from open_r1.prompts import AFFECT_SYSTEM_PROMPT

def check_if_video_has_audio(video_path):
    try:
        container = av.open(video_path)
        audio_streams = [stream for stream in container.streams if stream.type == "audio"]
        if not audio_streams:
            return False
        return True
    except:
        return False



logger = logging.getLogger(__name__)



# def custom_forward(
#         self,
#         hidden_states: torch.Tensor,
#         cu_seqlens: torch.Tensor,
#         rotary_pos_emb: Optional[torch.Tensor] = None,
#         position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
#     ) -> torch.Tensor:
#         seq_length = hidden_states.shape[0]
#         q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
#         # print(111, 222, 333, 444, 555, 666, 777, 888, 999)
#         if position_embeddings is None:
#             logger.warning_once(
#                 "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
#                 "through `rotary_pos_emb` (2D tensor of RoPE theta values), to using externally computed "
#                 "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.54 `rotary_pos_emb` will be "
#                 "removed and `position_embeddings` will be mandatory."
#             )
#             emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
#             cos = emb.cos().float()
#             sin = emb.sin().float()
#         else:
#             cos, sin = position_embeddings
#             # Add this
#             cos = cos.to(torch.float)
#             sin = sin.to(torch.float)
#         q, k = apply_rotary_pos_emb_flashatt(q.unsqueeze(0), k.unsqueeze(0), cos, sin)
#         q = q.squeeze(0)
#         k = k.squeeze(0)

#         max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()
#         attn_output = flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen).reshape(
#             seq_length, -1
#         )
#         attn_output = self.proj(attn_output)
#         return attn_output

# Qwen2_5_VLVisionFlashAttention2.forward = custom_forward


# ----------------------- Main Script -----------------------
@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'accuracy', 'format'.
    """

    reward_funcs: list[str] = field(
        default_factory=lambda: [
            "affect_reward.emotion_wheel_reward",
            "affect_reward.format_reward",
            "affect_reward.rubric_perc_reward_with_matrices",
            "affect_reward.rubric_coh_reward",
        ],
        metadata={"help": "Reward functions used by the OPPO recipe."},
    )
    max_pixels: Optional[int] = field(
        default=12845056,
        metadata={"help": "Maximum number of pixels for the image (for QwenVL)"},
    )
    min_pixels: Optional[int] = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for the image (for QwenVL)"},
    )
    max_anyres_num: Optional[int] = field(
        default=12,
        metadata={"help": "Maximum number of anyres blocks for the image (for InternVL)"},
    )
    image_root: Optional[str] = field(
        default=None,
        metadata={"help": "Root directory of the image"},
    )
    use_audio_in_video: Optional[bool] = field(
        default=False,
        metadata={"help": "Maximum number of anyres blocks for the image (for InternVL)"},
    )
    # Omni-Perception Loss arguments
    omni_perception_enabled: bool = field(
        default=False,
        metadata={"help": "Enable Omni-Perception Loss."},
    )
    omni_perception_version: str = field(
        default="v2",
        metadata={"help": "Omni-Perception version selected by the launcher: v0, v1, or v2."},
    )
    omni_perception_mask_ratio: float = field(
        default=0.6,
        metadata={"help": "Masking ratio for counterfactual modality inputs."},
    )
    omni_perception_kl_coef: float = field(
        default=0.001,
        metadata={"help": "Weight of Omni-Perception Loss."},
    )
    omni_perception_entropy_coef: float = field(
        default=0.0002,
        metadata={"help": "Entropy regularization coefficient for masked passes."},
    )
    omni_perception_use_noise: bool = field(
        default=False,
        metadata={"help": "Use noise instead of zeros for modality masking."},
    )
    omni_perception_routing_threshold: float = field(
        default=0.5,
        metadata={"help": "Routing threshold for V2 modality assignment"},
    )
@dataclass
class GRPOModelConfig(ModelConfig):
    freeze_vision_modules: bool = False




class LazySupervisedDataset(Dataset):

    TYPE_TEMPLATE = {
        "multiple choice": " Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags.",
        "numerical": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
        "OCR": " Please transcribe text from the image/video clearly and provide your text answer within the <answer> </answer> tags.",
        "free-form": " Please provide your text answer within the <answer> </answer> tags.",
        "regression": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
        "emer_ov": " Please provide the words to describe emotions within the  <answer> </answer> tags.",
        "emer_ov_mc": " Please provide only the single or multiple option letter (e.g., A for single option or A,E for multi option, etc.) within the <answer> </answer> tags.",
        "judge": " Please answer Yes or No within the <answer> </answer> tags.",


    }

    def __init__(self, data_path: str, script_args: GRPOScriptArguments, question_template: str):
        super(LazySupervisedDataset, self).__init__()
        self.script_args = script_args
        self.list_data_dict = []
        self.question_template = question_template
        self.use_audio_in_video = script_args.use_audio_in_video

        if data_path.endswith(".yaml"):
            with open(data_path, "r") as file:
                yaml_data = yaml.safe_load(file)
                datasets = yaml_data.get("datasets")
                # file should be in the format of:
                # datasets:
                #   - json_path: xxxx1.json
                #     sampling_strategy: first:1000
                #   - json_path: xxxx2.json
                #     sampling_strategy: end:3000
                #   - json_path: xxxx3.json
                #     sampling_strategy: random:999
                #     data_root: xxxx/xx

                config_dir = os.path.dirname(os.path.abspath(data_path))
                for data in datasets:
                    json_path = os.path.expanduser(os.path.expandvars(data.get("json_path", "")))
                    if not json_path:
                        raise ValueError(f"Missing json_path in dataset config: {data_path}")
                    if not os.path.isabs(json_path):
                        json_path = os.path.join(config_dir, json_path)
                    sampling_strategy = data.get("sampling_strategy", "all")
                    sampling_number = None

                    if json_path.endswith(".jsonl"):
                        cur_data_dict = []
                        with open(json_path, "r") as json_file:
                            for line in json_file:
                                cur_data_dict.append(json.loads(line.strip()))
                    elif json_path.endswith(".json"):
                        with open(json_path, "r") as json_file:
                            cur_data_dict = json.load(json_file)
                    else:
                        raise ValueError(f"Unsupported file type: {json_path}")

                    if ":" in sampling_strategy:
                        sampling_strategy, sampling_number = sampling_strategy.split(":")
                        if "%" in sampling_number:
                            sampling_number = math.ceil(int(sampling_number.split("%")[0]) * len(cur_data_dict) / 100)
                        else:
                            sampling_number = int(sampling_number)

    

                    # Apply the sampling strategy
                    if sampling_strategy == "first" and sampling_number is not None:
                        cur_data_dict = cur_data_dict[:sampling_number]
                    elif sampling_strategy == "end" and sampling_number is not None:
                        cur_data_dict = cur_data_dict[-sampling_number:]
                    elif sampling_strategy == "random" and sampling_number is not None:
                        random.shuffle(cur_data_dict)
                        cur_data_dict = cur_data_dict[:sampling_number]

                    if data.get("data_root", None):
                        for each in cur_data_dict:
                            if "path" in each:
                                if isinstance(each["path"], str):
                                    each["path"] = os.path.join(data["data_root"], each["path"])
                                elif isinstance(each["path"], dict):
                                    for k in each["path"].keys():
                                        each["path"][k] = os.path.join(data["data_root"], each["path"][k])
                    print(f"Loaded {len(cur_data_dict)} samples from {json_path}")
                    self.list_data_dict.extend(cur_data_dict)
        else:
            if data_path.endswith(".jsonl"):
                cur_data_dict = []
                with open(data_path, "r") as json_file:
                    for line in json_file:
                        cur_data_dict.append(json.loads(line.strip()))
            elif data_path.endswith(".json"):
                with open(data_path, "r") as json_file:
                    cur_data_dict = json.load(json_file)
            self.list_data_dict = cur_data_dict

        self.mel_size = 128
        self.frames_upbound = 16

    def __len__(self):
        return len(self.list_data_dict)


  

    def _make_conversation_image_and_video(self, example, use_audio_in_video=False):
        if "problem" not in example or not example["problem"]:
            example["problem"] = (
                "As an expert in the field of emotions, please focus on the facial expressions, body movements, tone, "
                "subtitle content, etc., in the video to discern clues related to the emotions of the individual. "
                "Please provide a detailed description and ultimately predict the emotional state of the individual in the video."
            )
        if "problem_type" not in example:
            example["problem_type"] = "emer_ov"
        if "data_type" not in example:
            example["data_type"] = "video"

        if example["problem_type"] == "multiple choice" or example["problem_type"] == "emer_ov_mc":
            question = example["problem"] + " Options:\n"
            for op in example.get("options", []):
                question += op + "\n"
        else:
            question = example["problem"]

        subtitle = example.get("subtitle")
        subtitle_prompt = ""
        if isinstance(subtitle, str) and subtitle.strip():
            subtitle_prompt = f"\nThe subtitle of this video is: <Subtitle>{subtitle.strip()}</Subtitle>."

        text_prompt = f"{subtitle_prompt}\n{question}\n" + self.TYPE_TEMPLATE[example["problem_type"]]

        if use_audio_in_video:
            if isinstance(example["path"], str):
                has_separate_audio = "audio_path" in example and example["audio_path"]
                if has_separate_audio:
                    audio_source = example["audio_path"]
                    msg = [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": example["data_type"],
                                    example["data_type"]: example["path"],
                                },
                                {"type": "audio", "audio": audio_source},
                                {
                                    "type": "text",
                                    "text": f"Here is a {example['data_type']}, with the audio from the video.\n" + text_prompt,
                                },
                            ],
                        }
                    ]
                else:
                    video_audio_avaliable = (
                        check_if_video_has_audio(example["path"]) and example["data_type"] == "video"
                    )
                    if video_audio_avaliable:
                        msg = [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": example["data_type"],
                                        example["data_type"]: example["path"],
                                    },
                                    {"type": "audio", "audio": example["path"]},
                                    {
                                        "type": "text",
                                        "text": f"Here is a {example['data_type']}, with the audio from the video.\n" + text_prompt,
                                    },
                                ],
                            }
                        ]
                    else:
                        msg = [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": example["data_type"],
                                        example["data_type"]: example["path"],
                                    },
                                    {
                                        "type": "text",
                                        "text": f"Here is the {example['data_type']}, and there is no audio information, you don't need to process the audio.\n"
                                        + text_prompt,
                                    },
                                ],
                            }
                        ]
            else:
                msg = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": example["path"]["image"]},
                            {"type": "audio", "audio": example["path"]["audio"]},
                            {
                                "type": "text",
                                "text": f"Here is the image, with the corresponding audio.\n" + text_prompt,
                            },
                        ],
                    }
                ]
        else:
            msg = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": example["data_type"],
                            example["data_type"]: example["path"],
                        },
                        {"type": "text", "text": text_prompt},
                    ],
                }
            ]

        msg.insert(
            0,
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": AFFECT_SYSTEM_PROMPT,
                    }
                ],
            },
        )

        return msg

    def __getitem__(self, i):
        # Format into conversation
        num_base_retries = 3
        import traceback

        try:
            return self._get_item(i)
        except Exception as e:
            print(i)
            traceback.print_exc()


        for attempt_idx in range(num_base_retries):
            try:
                sample_idx = random.choice(range(len(self)))
                sample = self._get_item(sample_idx)
                return sample
            except Exception as e:
                # no need to sleep
                traceback.print_exc()
                print(f'[try other #{attempt_idx}] Failed to fetch sample {sample_idx}. Exception:', e)
                pass

        
        

    def _get_item(self, i):
        source = self.list_data_dict[i]


        # has_speech = ('audio' in source or 'audio_q' in source)
        # has_image = ('image' in source) or ('video' in source) or ('video_long' in source)
        # print(self.use_audio_in_video)
        if "path" in source:
            conversation = self._make_conversation_image_and_video(source, use_audio_in_video=self.use_audio_in_video)
            problem_type = source.get("problem_type", "emer_ov")  # Default for RL data
            # 关键修复：_make_conversation_image_and_video 已经显式添加了 audio 元素
            # 所以 process_mm_info 始终使用 False，避免重复从视频提取音频
            # 这样只会处理显式的 {"type": "audio"} 元素
            audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)

        # RL data has 'openset', SFT data has 'solution'
        openset = source.get("openset")
        solution = source.get("solution")

        return {
            "images": images,
            "audios": audios,
            "videos": videos,
            "conversation": conversation,
            "prompt": conversation,
            "openset": openset,  # For RL reward calculation
            "solution": solution,  # For SFT (if any)
            "problem_type": problem_type,
            # 始终使用 False：音频已经通过显式的 {"type": "audio"} 元素处理
            # processor 和 generate 必须使用相同的值以保证位置编码一致
            "use_audio_in_video": False,
            # 透传 path 与已抽取线索，供自定义 reward 使用（Rubric 感知/连贯）
            "path": source.get("path"),
            "extracted_clues": source.get("extracted_clues"),
        }


def get_vlm_module(model_name_or_path):
    return QwenOmniModule

def main(script_args, training_args, model_args):
    # Ensure deterministic dataset sampling for YAML `sampling_strategy: random:*`
    # (dataset is built before Trainer seeds RNGs)
    try:
        seed = training_args.data_seed if getattr(training_args, "data_seed", None) is not None else training_args.seed
        random.seed(seed)
    except Exception:
        pass
    # Load the VLM module
    vlm_module_cls = get_vlm_module(model_args.model_name_or_path)
    print("using vlm module:", vlm_module_cls.__name__)

    # Load the reward functions
    # Dynamically load the four rewards selected by submit_grpo.sh.
    reward_funcs = []
    reward_weights = []
    
    # Get reward weights (default to 1.0 if not specified)
    # Note: reward_weights is in training_args (GRPOConfig), not script_args
    raw_weights = training_args.reward_weights if training_args.reward_weights else [1.0] * len(script_args.reward_funcs)
    
    for i, func_name in enumerate(script_args.reward_funcs):
        weight = raw_weights[i] if i < len(raw_weights) else 1.0
        
        if "." in func_name:
            # Dynamically load reward function if it contains a dot (e.g., module.function)
            import importlib
            module_name, function_name = func_name.rsplit(".", 1)
            try:
                module = importlib.import_module(module_name)
                reward_func = getattr(module, function_name)
                reward_funcs.append(reward_func)
                reward_weights.append(weight)
                print(f"[GRPO] Successfully loaded custom reward function: {func_name}")
            except Exception as e:
                raise ValueError(f"Failed to load reward function '{func_name}': {e}")
        else:
             raise ValueError(f"Reward function '{func_name}' not found in registry or as a module path.")
    
    training_args.reward_weights = reward_weights
    
    # ===================== Omni-Perception Configuration =====================
    # Build Omni-Perception config from script_args
    omni_perception_config = {
        "enabled": script_args.omni_perception_enabled,
        "version": script_args.omni_perception_version,
        "mask_ratio": script_args.omni_perception_mask_ratio,
        "use_noise": script_args.omni_perception_use_noise,
        "kl_coef": script_args.omni_perception_kl_coef,
        "entropy_coef": script_args.omni_perception_entropy_coef,
        "routing_threshold": script_args.omni_perception_routing_threshold,
    }
    training_args.omni_perception_config = omni_perception_config
    
    print(f"[GRPO] reward_funcs: {script_args.reward_funcs}")
    print(f"[GRPO] Loaded reward_funcs: {reward_funcs}, weights: {reward_weights}")
    print(f"[GRPO] Omni-Perception config: {omni_perception_config}")
    
    # 同步 affect_reward 的 score threshold 与 Omni-Perception routing threshold
    try:
        import affect_r1.affect_reward as affect_reward
        affect_reward.set_score_threshold(script_args.omni_perception_routing_threshold)
    except ImportError:
        print("[GRPO] Warning: Could not import affect_reward to set score threshold")
    # import ipdb;ipdb.set_trace()

    # Load the dataset
    dataset = LazySupervisedDataset(script_args.dataset_name, script_args, question_template=vlm_module_cls.get_question_template(task_type="rec"))


    # Initialize the GRPO trainer
    trainer = VLMGRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        vlm_module=vlm_module_cls(),
        train_dataset=dataset,
        eval_dataset=None,
        peft_config=get_peft_config(model_args),
        freeze_vision_modules=model_args.freeze_vision_modules,
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
        max_anyres_num=script_args.max_anyres_num,
        torch_dtype=model_args.torch_dtype,
    )

    # Train and push the model to the Hub
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    # if training_args.push_to_hub:
    #     trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, GRPOModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
