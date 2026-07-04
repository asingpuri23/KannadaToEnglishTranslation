# -*- coding: utf-8 -*-
"""
Created on Mon Jul 04 21:10:57 2026

@author: aditi
"""

import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

import numpy as np
print(np.__version__)

import transformers
print(transformers.__version__)

import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
from datasets import concatenate_datasets
from datasets import load_dataset
import os
from transformers import TrainingArguments, Trainer
from transformers import DataCollatorForSeq2Seq
from transformers import AutoModelForSeq2SeqLM, Seq2SeqTrainingArguments, Seq2SeqTrainer
import evaluate


os.environ['HF_TOKEN'] = "hf_xxxxxxxxxxxxxxxxxxxx"



ds = load_dataset("Cognitive-Lab/Kannada-Instruct-dataset", split="train").train_test_split(test_size=0.1)

cleaned_dataset = ds.filter(lambda example: example["original_instruction"] is not None and example["original_instruction"].strip() != "")
cleaned_dataset = cleaned_dataset.filter(lambda example: example["original_output"] is not None and example["original_output"].strip() != "")
cleaned_dataset = cleaned_dataset.filter(lambda example: example["translated_instruction"] is not None and example["translated_instruction"].strip() != "")
cleaned_dataset = cleaned_dataset.filter(lambda example: example["translated_output"] is not None and example["translated_output"].strip() != "")
ds = cleaned_dataset

ds = ds.rename_column("original_instruction", "en")
ds = ds.rename_column("translated_instruction", "kn")
ds_2 = ds.copy()

ds_2_train = ds_2['train']
ds_2_test = ds_2['test']
ds_2_train = ds_2_train.remove_columns(["en", "kn"])
ds_2_test = ds_2_test.remove_columns(["en", "kn"])
ds_2_train = ds_2_train.rename_column("original_output", "en")
ds_2_train = ds_2_train.rename_column("translated_output", "kn")
ds_2_test = ds_2_test.rename_column("original_output", "en")
ds_2_test = ds_2_test.rename_column("translated_output", "kn")

ds = ds.remove_columns(["original_output", "translated_output"])
print(ds_2_train)

ds_train = ds["train"]
ds_test = ds["test"]
ds = ds_train
ds = concatenate_datasets([ds, ds_2_train])

print(ds[0])

    
checkpoint = "google-t5/t5-small"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)


source_lang = 'kn'
target_lang = 'en'
prefix = "translate Kannada to English: "

def preprocess_function(examples):
    #print("len ",len(examples[source_lang]))
    inputs = [prefix + example for example in examples[source_lang]]
    #print(inputs[0])
    targets = examples[target_lang]
    #print(targets[0])
    model_inputs = tokenizer(inputs, text_target=targets, max_length=128, truncation=True)
    return model_inputs

print("starting mapping")
tokenized_books = ds.map(preprocess_function, batched=True)
tokenized_books_test = ds_test.map(preprocess_function, batched=True)

print("after mapping ",(tokenized_books[0]))
data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=checkpoint)
metric = evaluate.load("sacrebleu")


def postprocess_text(preds, labels):
    preds = [pred.strip() for pred in preds]
    labels = [[label.strip()] for label in labels]

    return preds, labels

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]
        
    preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
    
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)

    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    decoded_preds, decoded_labels = postprocess_text(decoded_preds, decoded_labels)

    result = metric.compute(predictions=decoded_preds, references=decoded_labels)
    result = {"bleu": result["score"]}

    prediction_lens = [np.count_nonzero(pred != tokenizer.pad_token_id) for pred in preds]
    result["gen_len"] = np.mean(prediction_lens)
    result = {k: round(v, 4) for k, v in result.items()}
    return result

model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, device_map="cuda")
model.to(device)

training_args = Seq2SeqTrainingArguments(
    output_dir="kannada_to_english_outputs/seq2seqLM_kannada_model",
    eval_strategy="epoch",
    learning_rate=3e-4,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    weight_decay=0.01,
    save_total_limit=3, 
    num_train_epochs=2,
    predict_with_generate=True,
    bf16=True, #change to bf16=True for XPU
    push_to_hub=True,
    hub_model_id="chetty23/my-finetuned-translation-model" ,
    generation_max_length=200 #check
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_books,
    eval_dataset=tokenized_books_test,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()
trainer.push_to_hub()

text = "translate Kannada to English: ನೀವು ಹೇಗಿದ್ದೀರಿ?" #should answer How are you ?
inputs = tokenizer(text, return_tensors="pt").input_ids
print(inputs)

model = AutoModelForSeq2SeqLM.from_pretrained("chetty23/my-finetuned-translation-model")
outputs = model.generate(inputs, max_new_tokens=40, do_sample=True, top_k=30, top_p=0.95)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
