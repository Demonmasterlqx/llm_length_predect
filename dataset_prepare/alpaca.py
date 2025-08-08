import pandas as pd
import json
from transformers import AutoTokenizer, AutoModelForMaskedLM
import os

root_path = os.path.join(os.path.dirname(__file__), '..',)

MAX_OUTPUT_LENGTH = 1024
NUM_BUCKETS = 8  # 0 - 7 个类别
bucket_size = MAX_OUTPUT_LENGTH // NUM_BUCKETS # 桶的大小

# tokenizer = DistilBertTokenizer.from_pretrained(os.path.join(root_path,"models/distilbert-base-uncased/tokenizer"))
tokenizer = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")

def get_bucket(token_length):
    """根据 token 长度返回对应的桶编号"""
    if token_length >= MAX_OUTPUT_LENGTH:
        return NUM_BUCKETS - 1
    return token_length // bucket_size

def transform_data(input_file, output_file):
    """将原始数据集转换为包含 prompt 和 output token 长度桶的新数据集"""
    with open(input_file, 'r') as f:
        raw_data = json.load(f)
        data = raw_data["rows"]
    
    transformed_data = []
    
    for item_row in data:
        item = item_row['row']
        prompt = f"{item['instruction']} {item['input']}"
        # 使用分词器计算 output 的 token 长度
        output_ids = tokenizer.encode(item['output'])
        output_ids_length = len(output_ids)
        bucket = get_bucket(output_ids_length)
        
        transformed_data.append({
            "prompt": prompt,
            "output_length_bucket": bucket,
            "output_token_length": output_ids_length,
        })
    
    with open(output_file, 'w') as f:
        json.dump(transformed_data, f, indent=4)
    
    print(f"Transformed data saved to {output_file}")

input_file = os.path.join(root_path,"datasets",'alpaca.json')
output_file = os.path.join(root_path,"datasets",'alpaca_data_postprocess.json')

transform_data(input_file, output_file)
