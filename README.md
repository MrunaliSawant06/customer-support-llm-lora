# Customer-Support LLM: LoRA Fine-Tuning of Qwen2.5-0.5B-Instruct

**Author:** Mrunali Sawant | **PRN:** 202401120057 | **Roll No.:** 79 | **Batch:** A3

Assignment 2: Individual Development of a Large Language Model (LLM) and Technical Presentation

## Overview
An open-source pretrained LLM (Qwen2.5-0.5B-Instruct) was fine-tuned with LoRA to answer customer-support questions in a support-agent tone. The model was evaluated against the untrained base model, deployed as a Gradio chat prototype and integrated with a LangChain agent (order-status lookup and calculator tools).

## Model
- **Base model:** Qwen/Qwen2.5-0.5B-Instruct (decoder-only transformer, 494M parameters, 24 layers, hidden size 896, 14 attention heads, 2 KV heads)
- **Tokenizer:** Qwen2Tokenizer (byte-level BPE, vocabulary 151,936)
- **Method:** LoRA (PEFT) with TRL SFTTrainer
- **LoRA settings:** r = 16, alpha = 32, dropout = 0.05, target modules q_proj and v_proj
- **Trainable parameters:** 1,081,344 of 495,114,112 (0.2184%)
- **Training:** 2 epochs, effective batch size 16, learning rate 2e-4, max length 512, Google Colab T4 GPU (about 4 min 50 s)

## Dataset
- **Source:** [Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) (Hugging Face)
- **Full size:** 26,872 rows (columns: instruction, response, category, intent, flags)
- **Used:** 2,000 randomly sampled rows (seed 42), split into 1,800 train and 200 test
- The data is synthetic and template-style (responses contain placeholders such as `{{Order Number}}`).

## Results
| Metric | Base model | Fine-tuned |
|---|---|---|
| Evaluation loss | 2.678 | 1.047 |
| Perplexity | 14.56 | 2.85 |
| Mean token accuracy | 56.3% | 72.4% |
| ROUGE-1 | 0.2747 | 0.4243 |
| ROUGE-2 | 0.0563 | 0.1501 |
| ROUGE-L | 0.1510 | 0.2553 |
| ROUGE-Lsum | 0.1983 | 0.2827 |

ROUGE was computed on 50 test rows with greedy decoding.

## Repository contents
| File / folder | Description |
|---|---|
| `DLL_assignment_2.ipynb` | Full code: data, training, evaluation, Gradio demo, LangChain agent |
| `my-support-llm/` | Trained LoRA adapter and tokenizer files |
| `train_1800.csv`, `test_200.csv` | Training and test splits |
| `dataset_sample_5_rows.csv` | Sample of 5 rows |
| `finetuning_dataset_train_1800.txt` | Readable text version of the 1,800 training rows |
| `model_details.txt` | Model, architecture and training details |
| `loss_curve.png` | Training and validation loss curve |
| `comparison_table.csv` | Base vs fine-tuned answers for 10 test prompts |
| `base_outputs.json`, `ft_outputs.json` | Raw model outputs for the 10 test prompts |
| `rouge_scores.csv` | ROUGE results |

## Prototype and agent
- **Gradio:** a web chat window (`gr.ChatInterface`) running the fine-tuned model, launched from the notebook with a public share link.
- **LangChain agent:** two tools (`order_status` with a mock order database, and `calculator`), a LangChain LLM wrapper around the fine-tuned model, and a rule-based router. Version 1 let the LLM write the reply from the tool result and was unreliable. Version 2 (final) uses a fixed template for tool answers and the LLM for general questions.

## How to run
1. Open `DLL_assignment_2.ipynb` in Google Colab and select a **T4 GPU** (Runtime > Change runtime type).
2. Run the cells from top to bottom.

To load the saved adapter in your own code:
```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = PeftModel.from_pretrained(base, "my-support-llm")
```

## Limitations
- Hallucination: the model can invent details such as payment methods or support hours.
- Occasional logic errors (for example, "Log in" in the forgot-password flow).
- Synthetic, template-style training data and class imbalance (CANCEL has 57 rows, ACCOUNT has 407).
- Small model and small training sample.
- The agent uses a rule-based router and a mock order database. It is not an autonomous tool-calling agent.
- The Gradio prototype has no conversation memory.
- ROUGE measures word overlap, not factual correctness.

## References
- Hu et al. (2021), LoRA: Low-Rank Adaptation of Large Language Models, arXiv:2106.09685
- Qwen2.5-0.5B-Instruct, Hugging Face
- Bitext Customer Support LLM Chatbot Training Dataset, Hugging Face
