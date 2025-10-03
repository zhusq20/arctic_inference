conda create -n arctic_inference python==3.11
pip install -e .[vllm]
pip install "transformers<4.54.0"

source /mnt/bn/heheda/miniconda3/bin/activate
conda activate arctic_inference

export ARCTIC_INFERENCE_ENABLED=1
export VLLM_USE_V1=1
python /mnt/bn/heheda/ArcticInference/test_suffix.py