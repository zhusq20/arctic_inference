"""

export ARCTIC_INFERENCE_ENABLED=1
export VLLM_USE_V1=1

debug: 
export VLLM_ENABLE_V1_MULTIPROCESSING=0

"""

import vllm
from vllm import LLM, SamplingParams
import time
import argparse
from vllm.v1.metrics.reader import Counter, Vector
from vllm.v1.metrics.reader import Metric, get_metrics_snapshot

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loops", type=int, default=5)
    parser.add_argument("--num_spec_tokens", type=int, default=64)
    parser.add_argument("--n_sample", type=int, default=16)
    parser.add_argument("--disable_log_stats", type=bool, default=False)
    parser.add_argument("--model", type=str, default="/mnt/bn/heheda/HuggingFace-Download-Accelerator/hf_hub/models--Qwen--Qwen2.5-1.5B-Instruct")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    loops = args.loops
    num_spec_tokens = args.num_spec_tokens
    n_sample = args.n_sample
    disable_log_stats = args.disable_log_stats
    model = args.model
    vllm.plugins.load_general_plugins()

    llm = LLM(
        model=model,
        # quantization="fp8",
        tensor_parallel_size=1,
        # ulysses_sequence_parallel_size=2,
        # enable_shift_parallel=True,
        speculative_config={
            "method": "suffix",
            "suffix_cache_max_depth": num_spec_tokens,
            "enable_suffix_decoding": True,
            "disable_by_batch_size": 1024,
            "suffix_cache_max_requests": -1,
            "suffix_cache_per_prompt_cache_threshold": n_sample * 2,
        },
        disable_custom_all_reduce=True,
        skip_tokenizer_init=False,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        disable_log_stats=disable_log_stats,
    )

    # [
    #     {"role": "user", "content": "Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\nLet $a, b, c$ be distinct numbers such that the equations $x^2 + ax + 1 = 0$ and $x^2 + bx + c = 0$ have a common real root, and the equations $x^2 + x + a = 0$ and $x^2 + cx + b = 0$ also have a common real root. Compute the sum $a + b + c$.\n\nRemember to put your answer on its own line after \"Answer:\"."},
    # ],

    # 多个对话，每个对话都是一个 list
    conversations = [
        [
            {"role": "user", "content": "Write an essay about the importance of higher education."},
        ],
        [
            {"role": "user", "content": "Explain quantum computing in simple terms."},
        ],
        [
            {"role": "user", "content": "What are the benefits of regular exercise?"},
        ],
    ]

    def format_conversation(conv):
        text = ""
        for turn in conv:
            text += f"{turn['role'].capitalize()}: {turn['content']}\n"
        text += "Assistant:"
        return text

    prompts = [format_conversation(c) for c in conversations]

    sampling_params = SamplingParams(temperature=1.0, max_tokens=8192, n=n_sample)

    output_ls = []
    start = time.time()
    for i in range(loops):
        temperature = 1.0 + i/10
        sampling_params = SamplingParams(temperature=temperature, max_tokens=8192, n=n_sample)
        outputs = llm.generate(prompts, sampling_params)
        output_ls.append(outputs)    
    end = time.time()
    print(f"Time cost: {end - start}")

    try:
        metrics = llm.get_metrics()
    except AssertionError:
        print("Metrics are not supported in the V0 engine.")

    for idx, outputs in enumerate(output_ls):
        # try:
        # except AssertionError:
        #     print("Metrics are not supported in the V0 engine.")

        total_num_output_tokens = sum(
            len(output.outputs[0].token_ids) for output in outputs
        )
        num_drafts = 0
        num_draft_tokens = 0
        num_accepted_tokens = 0
        acceptance_counts = [0] * num_spec_tokens
        for metric in metrics:
            if metric.name == "vllm:spec_decode_num_drafts":
                assert isinstance(metric, Counter)
                num_drafts += metric.value
            elif metric.name == "vllm:spec_decode_num_draft_tokens":
                assert isinstance(metric, Counter)
                num_draft_tokens += metric.value
            elif metric.name == "vllm:spec_decode_num_accepted_tokens":
                assert isinstance(metric, Counter)
                num_accepted_tokens += metric.value
            elif metric.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
                assert isinstance(metric, Vector)
                for pos in range(len(metric.values)):
                    acceptance_counts[pos] += metric.values[pos]

        print("-" * 50)
        print(f"total_num_output_tokens: {total_num_output_tokens}")
        print(f"num_drafts: {num_drafts}")
        print(f"num_draft_tokens: {num_draft_tokens}")
        print(f"num_accepted_tokens: {num_accepted_tokens}")
        acceptance_length = 1 + (num_accepted_tokens / num_drafts) if num_drafts > 0 else 1
        print(f"mean acceptance length: {acceptance_length:.2f}")
        print("-" * 50)

        # print acceptance at each token position
        for i in range(len(acceptance_counts)):
            acceptance_rate = acceptance_counts[i] / num_drafts if num_drafts > 0 else 0
            print(f"acceptance at token {i}: {acceptance_rate:.2f}")
        
        print("-" * 50)

