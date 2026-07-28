import os

with open("src/SPaTS/trainer/grpo/prompts/system_prompt.txt", "r", encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read()

with open("src/SPaTS/trainer/grpo/prompts/rec.txt", "r", encoding="utf-8") as f:
    REC_PROMPT = f.read()
    
with open("src/SPaTS/trainer/grpo/prompts/det.txt", "r", encoding="utf-8") as f:
    DET_PROMPT = f.read()