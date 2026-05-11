# 1단계 — 환경 설치
# # CUDA 버전 확인 먼저
# nvidia-smi

# # Unsloth 설치 (CUDA 12.1 기준)
# pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
# pip install --no-deps trl peft accelerate bitsandbytes
# pip install transformers datasets

from unsloth import FastLanguageModel
import torch

# 2단계 — 모델 로드
# 설정
MAX_SEQ_LENGTH = 2048  # 컨텍스트 길이
DTYPE = None  # None이면 자동 감지 (float16/bfloat16)
LOAD_IN_4BIT = True  # VRAM 절약

# model, tokenizer = FastLanguageModel.from_pretrained(
#     model_name="unsloth/Qwen2.5-7B-Instruct",  # 추천 시작 모델
#     max_seq_length=MAX_SEQ_LENGTH,
#     dtype=DTYPE,
#     load_in_4bit=LOAD_IN_4BIT,
# )

# 8GB VRAM에는 7B가 빠듯해서 3B 모델이 더 안정적이에요:
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-3B-Instruct-bnb-4bit",  # 7B → 3B
    max_seq_length=1024,
    dtype=DTYPE,
    load_in_4bit=LOAD_IN_4BIT,
)


# 3단계 — LoRA 설정
model = FastLanguageModel.get_peft_model(
    model,
    r=16,  # LoRA rank (클수록 정확하지만 메모리 증가)
    # r=4,                   # 16 → 4 (메모리 절약)
    target_modules=[  # 튜닝할 레이어
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_alpha=16,  # 보통 r과 동일하게
    # lora_alpha=4,          # r과 동일하게
    lora_dropout=0,  # 0이 성능 좋음
    bias="none",
    use_gradient_checkpointing="unsloth",  # 메모리 절약
    random_state=42,
)


### 4단계 — 데이터셋 준비
# MicroRCA 도메인 특화 데이터 예시:

from datasets import Dataset

# # 파인튜닝용 데이터 형식 (질문-답변 쌍)
# data = [
#     {
#         "instruction": "CPU 사용률이 94%일 때 근본 원인을 분석해줘",
#         "input": "runqueue=8, swapused=2GB, responsetime=3200ms",
#         "output": "Tier1 메트릭인 CPU 사용률이 임계치를 초과했습니다. runqueue 증가는 CPU 경합의 직접적 증거이며...",
#     },
#     {
#         "instruction": "MySQL 응답시간 급증 원인은?",
#         "input": "db_responsetime=5000ms, connections=450, innodb_waits=120",
#         "output": "DB connection pool 고갈로 인한 대기 증가입니다. innodb_waits가 높아...",
#     },
#     # ... 더 많은 데이터
# ]

# Alpaca 형식으로 변환
ALPACA_PROMPT = """### Instruction:
{}

### Input:
{}

### Response:
{}"""


def formatting_func(examples):
    texts = []
    for inst, inp, out in zip(
        examples["instruction"], examples["input"], examples["output"]
    ):
        text = ALPACA_PROMPT.format(inst, inp, out) + tokenizer.eos_token
        texts.append(text)
    return {"text": texts}


# dataset = Dataset.from_list(data)
# dataset = dataset.map(formatting_func, batched=True)


# 5단계 — 파일에서 데이터셋 만들기 (txt/csv)
import pandas as pd
from datasets import Dataset
import os

# 현재 스크립트 기준 상대경로
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# CSV 로드 → Dataset 변환
# columns: instruction, input, output
# df = pd.read_csv("D:/AI/data/microrca_train.csv")
# df = pd.read_csv(os.path.join(BASE_DIR, "data/microrca_train.csv"))
# df = pd.read_csv(
#     os.path.join(BASE_DIR, "data/microrca_train.csv"),
#     quotechar='"',
#     escapechar='\\',
#     on_bad_lines='skip'  # 파싱 실패한 줄 건너뜀
# )

# 기존 CSV 로드 코드 제거하고 JSON으로 교체
import json

with open(os.path.join(BASE_DIR, "data/microrca_train.json"), "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"학습 데이터 수: {len(data)}")  # 99개 확인

# csv_dataset = Dataset.from_pandas(df)  # ← df → Dataset
csv_dataset = Dataset.from_list(data)
csv_dataset = csv_dataset.map(formatting_func, batched=True)


# TXT에서 로드 (단순 텍스트 학습)
# with open("D:/AI/data/microrca_manual.txt", "r", encoding="utf-8") as f:
with open(
    os.path.join(BASE_DIR, "data", "microrca_manual.txt"), "r", encoding="utf-8"
) as f:
    text = f.read()

# 텍스트를 청크로 분할해서 데이터셋 생성
chunk_size = 512
chunks = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
txt_dataset = Dataset.from_dict({"text": chunks})  # ← chunks → Dataset

# 두 데이터셋 합치기
from datasets import concatenate_datasets

dataset = concatenate_datasets([csv_dataset, txt_dataset])

print(f"CSV 데이터: {len(csv_dataset)}개")
print(f"TXT 데이터: {len(txt_dataset)}개")
print(f"전체 데이터: {len(dataset)}개")


# 6단계 — 학습 실행
from trl import SFTTrainer
from transformers import TrainingArguments

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    dataset_num_proc=2,
    args=TrainingArguments(
        per_device_train_batch_size=2,  # GPU 메모리에 따라 조정
        # per_device_train_batch_size=1,   # 2 → 1
        gradient_accumulation_steps=4,  # 배치 효과적으로 키우기
        # gradient_accumulation_steps=8,   # 4 → 8 (배치 효과 유지)
        warmup_steps=5,
        num_train_epochs=10,  # 학습 반복 횟수  # 3 → 10 -> 20
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=42,
        # output_dir="D:/AI/models/microrca-finetuned",
        output_dir=os.path.join(BASE_DIR, "models", "microrca-finetuned"),
        # 체크포인트 저장 추가
        # save_strategy="epoch",         # 매 epoch마다 저장
        # save_total_limit=3,            # 최근 3개만 유지 (디스크 절약)
    ),
)

# 학습 시작
trainer.train()


# 7단계 — 모델 저장 및 내보내기
# 방법 1 — LoRA 어댑터만 저장 (용량 작음)
# model.save_pretrained("D:/AI/models/microrca-lora")
# tokenizer.save_pretrained("D:/AI/models/microrca-lora")
SAVE_DIR = os.path.join(BASE_DIR, "models", "microrca-lora")
model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)


# 방법 2 — 전체 모델 병합 후 저장
model.save_pretrained_merged(
    # "D:/AI/models/microrca-merged",
    os.path.join(BASE_DIR, "models", "microrca-merged"),
    tokenizer,
    save_method="merged_16bit",  # 또는 "merged_4bit"
)

# 방법 3 — GGUF로 내보내기 (Ollama 연동용)
model.save_pretrained_gguf(
    # "D:/AI/models/microrca-gguf",
    os.path.join(BASE_DIR, "models", "microrca-gguf"),
    tokenizer,
    quantization_method="q4_k_m",  # 4bit 압축
)
