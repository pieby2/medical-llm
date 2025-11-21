# Medical LLM - Disease Prediction from Symptoms

A fine-tuned Large Language Model (LLM) for predicting diseases based on patient symptoms using the Llama 3.2-1B-Instruct model with LoRA (Low-Rank Adaptation) fine-tuning.

## 🎯 Project Overview

This project demonstrates the application of modern NLP techniques to medical diagnosis assistance. The model is trained to identify disease patterns from symptom descriptions, providing explanations for its predictions while emphasizing that it's not a substitute for professional medical advice.

## 📊 Dataset

The model is trained on a comprehensive disease-symptom dataset containing:
- **Training samples**: 4,428 examples
- **Testing samples**: 492 examples
- **Format**: JSONL (JSON Lines)
- **Diseases covered**: Multiple conditions including Hepatitis (A, B, C, D, E), Dengue, Malaria, Diabetes, Tuberculosis, Chicken pox, and more

### Sample Data Format
```json
{
  "instruction": "Identify the disease pattern based on symptoms.",
  "input": "joint_pain, vomiting, fatigue, high_fever, yellowish_skin, dark_urine, loss_of_appetite, abdominal_pain, yellowing_of_eyes",
  "output": "Disease: Hepatitis E\nExplanation: These symptoms frequently match Hepatitis E patterns.\nNote: This is not medical advice."
}
```

## 🏗️ Model Architecture

- **Base Model**: Llama 3.2-1B-Instruct (unsloth/Llama-3.2-1B-Instruct)
- **Fine-tuning Method**: LoRA (Low-Rank Adaptation)
- **Framework**: Unsloth (optimized for 2x faster training)
- **Quantization**: 4-bit loading for efficiency

### LoRA Configuration
```python
r = 16
lora_alpha = 16
lora_dropout = 0
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", 
                  "gate_proj", "up_proj", "down_proj"]
```

### Training Configuration
- **Batch size**: 2 per device
- **Gradient accumulation steps**: 4
- **Total batch size**: 8
- **Max steps**: 300
- **Learning rate**: 2e-4
- **Optimizer**: AdamW 8-bit
- **Scheduler**: Linear
- **Max sequence length**: 2048

## 📈 Results

### Training Performance
- **Initial loss**: 3.197
- **Final loss**: 0.067
- **Training time**: ~4 minutes (300 steps)
- **Convergence**: Smooth and consistent loss reduction

### Evaluation
A confusion matrix visualization is included (`confusion_matrix_final.png`) showing the model's performance across different disease categories.

## 🚀 Getting Started

### Prerequisites
```bash
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install --no-deps "xformers<0.0.27" "trl<0.9.0" peft accelerate bitsandbytes
pip install scikit-learn seaborn matplotlib pandas "datasets==4.3.0"
```

### Training the Model

1. **Prepare the environment**:
```python
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
```

2. **Load the base model**:
```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Llama-3.2-1B-Instruct",
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
    device_map="cuda:0"
)
```

3. **Apply LoRA**:
```python
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)
```

4. **Train**:
```python
from trl import SFTTrainer
from transformers import TrainingArguments

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    dataset_text_field="text",
    max_seq_length=2048,
    args=TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        max_steps=300,
        learning_rate=2e-4,
        optim="adamw_8bit",
        output_dir="outputs",
    ),
)

trainer.train()
```

### Inference

```python
FastLanguageModel.for_inference(model)

# Example prediction
symptoms = "Fever, headache, body pain"
prompt = alpaca_prompt.format(
    "Identify the disease pattern based on symptoms.",
    symptoms,
    ""
)

inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=64, use_cache=True)
prediction = tokenizer.batch_decode(outputs)[0]
```

## 📁 Project Structure

```
MEDILLM/
├── notebook8771d0d0cf.ipynb    # Main training notebook
├── train.jsonl                  # Training dataset (4,428 samples)
├── test.jsonl                   # Testing dataset (492 samples)
├── confusion_matrix_final.png   # Model evaluation visualization
├── demo_output.txt              # Sample model predictions
└── README.md                    # This file
```

## ⚠️ Important Disclaimers

1. **Not Medical Advice**: This model is for educational and research purposes only. It should NOT be used as a substitute for professional medical diagnosis or treatment.

2. **Limitations**: 
   - The model is trained on a limited dataset
   - It may not cover all possible diseases or symptoms
   - Medical diagnosis requires comprehensive clinical evaluation

3. **Use Cases**: 
   - Educational demonstrations
   - Research in medical NLP
   - Proof-of-concept for symptom-based systems

## 🛠️ Technical Details

### Prompt Template
The model uses the Alpaca prompt format:
```
Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}
```

### Optimization Features
- **Unsloth**: 2x faster training with reduced memory usage
- **4-bit Quantization**: Efficient model loading
- **Gradient Checkpointing**: Reduced memory footprint
- **8-bit AdamW**: Memory-efficient optimization

## 📊 Performance Metrics

The model demonstrates strong convergence with:
- Rapid initial loss reduction (3.197 → 0.740 in first 13 steps)
- Stable training throughout 300 steps
- Final training loss: 0.067
- Consistent performance on test set (see confusion matrix)

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Expanding the disease dataset
- Adding multi-language support
- Implementing confidence scores
- Creating a web interface
- Adding more evaluation metrics

## 📝 License

This project is for educational purposes. Please ensure compliance with relevant medical data regulations and ethical guidelines when using or extending this work.

## 🙏 Acknowledgments

- **Unsloth**: For the optimized training framework
- **Meta AI**: For the Llama model architecture
- **Dataset Contributors**: For the disease-symptom mappings

## 📧 Contact

For questions or collaboration opportunities, please open an issue in this repository.

---

**Remember**: Always consult qualified healthcare professionals for medical advice and diagnosis. This tool is for educational purposes only.
