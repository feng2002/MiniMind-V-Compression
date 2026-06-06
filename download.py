from modelscope import snapshot_download
# 这会自动处理断点续传和加速
model_dir = snapshot_download('jingyaogong/siglip2-base-p16-ve', cache_dir='./model')
print(f'模型已下载到: {model_dir}')