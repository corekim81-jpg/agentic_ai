import pandas as pd

df = pd.read_csv(
    "/root/yjk_dev/llm_test/finetune/data/microrca_train.csv", on_bad_lines="skip"
)
print(f"파싱된 행 수: {len(df)}")
