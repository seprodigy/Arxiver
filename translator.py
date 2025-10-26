from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "facebook/nllb-200-distilled-600M"
tok = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto")  # 自动用GPU/CPU

src = "A vision transformer based policy generation pipeline"
inputs = tok(src, return_tensors="pt").to(model.device)
# en->zh 的语言代码（NLLB 使用语言id标记）
forced_bos_token_id = tok.convert_tokens_to_ids("zho_Hans")
out = model.generate(**inputs, forced_bos_token_id=forced_bos_token_id,
                     num_beams=4, length_penalty=1.0)
print(tok.batch_decode(out, skip_special_tokens=True)[0])


