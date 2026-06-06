import pandas as pd
import torch
import json
from PIL import Image
import io
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from tqdm import tqdm

model_path = '/root/autodl-tmp/models/Qwen/Qwen2.5-VL-7B-Instruct'

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    llm_int8_enable_fp32_cpu_offload=True
)

print("Loading processor...")
processor = AutoProcessor.from_pretrained(model_path)
print("Loading model with 4bit quantization...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    quantization_config=bnb_config,
    device_map="auto",
    max_memory={0: "20GiB", "cpu": "32GiB"}
)
model.eval()

print("Loading SFT dataset...")
df = pd.read_parquet('/root/minimind-v/dataset/sft_i2t.parquet')
df_sample = df.sample(n=2000, random_state=42).reset_index(drop=True)

results = []
for idx, row in tqdm(df_sample.iterrows(), total=len(df_sample)):
    try:
        conv = row['conversations']
        conv = json.loads(conv) if isinstance(conv, str) else conv
        user_msg = conv[0]['content'].replace('<image>', '').strip()
        if not user_msg:
            user_msg = "请详细描述这张图片的内容。"
        image = Image.open(io.BytesIO(row['image_bytes'])).convert('RGB')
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
        inputs = processor(
            text=[text], images=[image], return_tensors="pt"
        ).to("cuda")
        with torch.no_grad():
            output_ids = model.generate(
                **inputs, max_new_tokens=256, do_sample=False
            )
        output_ids = output_ids[:, inputs.input_ids.shape[1]:]
        answer = processor.decode(output_ids[0], skip_special_tokens=True)
        new_conv = [
            {"role": "user", "content": conv[0]['content']},
            {"role": "assistant", "content": answer}
        ]
        results.append({
            'conversations': json.dumps(new_conv, ensure_ascii=False),
            'image_bytes': row['image_bytes']
        })
        # 每100条保存一次，防止中途丢失
        if len(results) % 100 == 0:
            pd.DataFrame(results).to_parquet(
                '/root/minimind-v/dataset/opd_sft_tmp.parquet', index=False
            )
            print(f"Checkpoint saved: {len(results)} samples")
    except Exception as e:
        print(f"Skip idx {idx}: {e}")
        continue

print(f"Saving {len(results)} samples...")
pd.DataFrame(results).to_parquet(
    '/root/minimind-v/dataset/opd_sft.parquet', index=False
)
print("Done! Saved to dataset/opd_sft.parquet")
