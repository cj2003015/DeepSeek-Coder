import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import string
import multiprocessing
import numpy as np
import json
import re
import torch
import datetime
import subprocess
import torch.distributed as dist
from attrdict import AttrDict
from tqdm import tqdm
from eval_common.evaluator import BaseBenchmarkEvaluator
from transformers import AutoTokenizer, AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList
from utils.dataset import MBPPDataset
from eval_common.code_utils import cleanup_code

class KeywordsStoppingCriteria(StoppingCriteria):
    def __init__(self, keywords_str, tokenizer):
        StoppingCriteria.__init__(self)
        self.current_context = []
        self.tokenizer = tokenizer
        self.keywords_str = keywords_str
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        self.current_context.append(input_ids[0][-1].item())
        current_context = self.tokenizer.decode(self.current_context)
        for word in self.keywords_str:
            if word in current_context:
                return True
        return False


class MBPP(BaseBenchmarkEvaluator):
    """
    MBPP evaluation class.
    """
    def problem_file(self):
        return os.path.join(self.data_root, "mbpp_test.jsonl")

    @torch.no_grad()
    def eval_model(self, gpt, accelerator):
        """
        Evaluate the model.
        """
        assert self.log_dir is not None, "log_dir should not be None when evaluating MBPP"
        dataset = MBPPDataset(self.data_root, samplenum=self.n_sample)
        nprompt = len(dataset) // self.n_sample
        dp_rank = accelerator.process_index 
        dp_size = accelerator.num_processes 
        if self.k > 1:
            assert self.n_sample >= 80, "MBPP PASS@80 needs n_sample >= 80"
        gpt.eval()
        prompt_indices_split = np.array_split(range(nprompt), dp_size)
        prompt_indices = prompt_indices_split[dp_rank]
        indices = []
        for x in prompt_indices:
            for j in range(self.n_sample):
                indices.append(x * self.n_sample + j)
        all_num = len(indices)
        processed_num = 0
        log_file = os.path.join(self.log_dir,
                                    f'{self.model_name}_rank{dp_rank}_bs{self.batch_size}_shot_log_{self.language}.json')
        tmpfile = open(log_file, "w")

        totoalnum = 0        
        start_time = time.time()

        for idx in tqdm(range(0, len(indices), self.batch_size)):
            prompt_list = []
            prompt_lens = []
            answers_list = []
            test_list = []
            taskid = []
            tokenized_prompt_lens = []
            for j in indices[idx:idx + self.batch_size]:
                data = dataset[j]
                prompt = dataset.prompt
                prompt1 = data["prompt"]
                tests = "\n".join(data["test"])
                test_list.append(data["test"])
                prompt_curr = f"You are an expert Python programmer, and here is your task: {prompt1} Your code should pass these tests:\n\n{tests}\n[BEGIN]"
                fprompt = ""
                for i in range(len(prompt) - 1, -1, -1):
                    finalprompt = prompt[i] + prompt_curr
                    curr_seq_len = len(self.tokenizer.encode(finalprompt))
                    if curr_seq_len >= self.max_seq_len - self.max_gen_len:
                        continue
                    else:
                        fprompt = finalprompt
                        break
                if fprompt == "":
                    fprompt = prompt_curr
                    encodelist = self.tokenizer.encode(fprompt)
                    while True:
                        try:
                            fprompt = self.tokenizer.decode(encodelist[:self.max_seq_len - self.max_gen_len])
                            break
                        except:
                            encodelist.pop(-1)
                prompt_list.append(fprompt)
                answers_list.append(data['code'])
                prompt_lens.append(len(fprompt))
                taskid.append(data["task_id"])
            tokenized_prompt = self.tokenizer(prompt_list, padding=True, return_tensors="pt")
            inputids = tokenized_prompt["input_ids"].to(gpt.device)[:, -self.max_seq_len:]
            attenion_mask = tokenized_prompt["attention_mask"].to(gpt.device)[:, -self.max_seq_len:]
            if self.temperature == 0:
                stop_criteria = KeywordsStoppingCriteria(["[DONE]"], self.tokenizer)
                decoded = gpt.generate(
                    input_ids=inputids,
                    attention_mask=attenion_mask,
                    max_new_tokens=self.max_gen_len,
                    top_p=self.top_p,
                    eos_token_id=self.tokenizer.eos_token_id,
                    do_sample=False,
                    stopping_criteria=StoppingCriteriaList([stop_criteria]),
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            else:
                decoded = gpt.generate(
                    tokenized_prompt_lens,
                    max_new_tokens=self.max_gen_len,
                    temperature=self.temperature,
                    top_p=0.95,
                    inference_increment=True,
                    stopping_criteria=StoppingCriteriaList([stop_criteria]),
                    pad_token_id=self.tokenizer.eos_token_id,
                )
       
            for local_idx, text in enumerate(decoded):
                prediction = decoded[local_idx]
                prediction = self.tokenizer.decode(prediction, skip_special_tokens=True)
                #print(prediction)
                suffixprediction = prediction[prompt_lens[local_idx]:]
                suffixprediction = suffixprediction.split("[DONE]")[0].strip()
                res = {"task_id": taskid[local_idx], "generation": suffixprediction}
                tmpfile.write(json.dumps(res) + "\n")
                tmpfile.flush()
                totoalnum += 1

            self.log_score(dp_rank, totoalnum, all_num, start_time, self.batch_size)
        tmpfile.close()
        accelerator.wait_for_everyone()
        self._calculate_final_score(accelerator)