import sys
sys.path.insert(0, '/root/minimind-v')

import torch
from transformers import AutoTokenizer
from model.model_vlm import MiniMindVLM, VLMConfig

model_path = '/root/minimind-v/out/sft_vlm_768.pth'
vision_model_path = '/root/minimind-v/model/siglip2-base-p16-ve'
save_path = '/root/minimind-v/opd/minimind_v.onnx'

print("Loading model...")
config = VLMConfig(hidden_size=768, num_hidden_layers=8)
model = MiniMindVLM(config, vision_model_path=vision_model_path)
state_dict = torch.load(model_path, map_location='cpu')
model.load_state_dict({k: v for k, v in state_dict.items() if 'mask' not in k}, strict=False)
model.eval()

print("Preparing dummy inputs...")
dummy_ids = torch.randint(0, 6400, (1, 64))

print("Exporting to ONNX...")
torch.onnx.export(
    model,
    (dummy_ids,),
    save_path,
    input_names=['input_ids'],
    output_names=['logits'],
    dynamic_axes={
        'input_ids': {0: 'batch', 1: 'seq_len'},
        'logits': {0: 'batch', 1: 'seq_len'}
    },
    opset_version=14,
    do_constant_folding=True
)
print(f"ONNX model saved to {save_path}")

import onnx, os
onnx_model = onnx.load(save_path)
onnx.checker.check_model(onnx_model)
print("ONNX check passed!")
print(f"ONNX model size: {os.path.getsize(save_path)/1024**2:.1f} MB")
