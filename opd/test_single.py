import pandas as pd
import torch
import json
from PIL import Image
import io
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig

model_path = '/root/autodl-tmp/models/Qwen/Qwen2.5-VL-7B-Instruct'

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    llm_int8_enable_fp32_cpu_offload=True
)

print("Step1: Loading processor...")
processor = AutoProcessor.from_pretrained(model_path)
print("Step2: Loading model...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    quantization_config=bnb_config,
    device_map="auto",
    max_memory={0: "20GiB", "cpu": "32GiB"}
)
model.eval()
print("Step3: Loading data...")
df = pd.read_parquet('/root/minimind-v/dataset/sft_i2t.parquet')
row = df.iloc[0]
image = Image.open(io.BytesIO(row['image_bytes'])).convert('RGB')
conv = row['conversations']
conv = json.loads(conv) if isinstance(conv, str) else conv
user_msg = conv[0]['content'].replace('<image>', '').strip() or "请详细描述这张图片。"
print(f"Question: {user_msg[:50]}")
messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": user_msg}
    ]
}]
text = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = processor(text=[text], images=[image], return_tensors="pt").to("cuda")
print("Generating...")
with torch.no_grad():
    output_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)
output_ids = output_ids[:, inputs.input_ids.shape[1]:]
answer = processor.decode(output_ids[0], skip_special_tokens=True)
print(f"Answer: {answer}")
print("Done!")
