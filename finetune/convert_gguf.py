import os

from unsloth import FastLanguageModel

BASE_DIR = "/root/yjk_dev/llm_test/finetune"

model, tokenizer = FastLanguageModel.from_pretrained(
    # model_name=os.path.join(BASE_DIR, "models/microrca-gguf"),
    model_name="/root/yjk_dev/llm_test/finetune/models/microrca-finetuned/checkpoint-130",  # checkout point 경로
    max_seq_length=1024,
    load_in_4bit=False,
)

model.save_pretrained_gguf(
    # os.path.join(BASE_DIR, "models/microrca-gguf-out"),
    os.path.join(BASE_DIR, "models/microrca-gguf_gguf"),
    tokenizer,
    quantization_method="q4_k_m",
)
print("GGUF 변환 완료!")
