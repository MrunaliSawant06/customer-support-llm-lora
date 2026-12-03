# customer-support-llm-lora
readme = """# Customer-Support LLM: LoRA Fine-Tuning of Qwen2.5-0.5B-Instruct

Author: Mrunali Sawant | PRN 202401120057 | Roll No. 79 | Batch A3

Fine-tuned Qwen/Qwen2.5-0.5B-Instruct with LoRA (r=16, alpha=32, q_proj/v_proj) on 1,800 examples from
the Bitext customer-support dataset (https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).

## Results
- Perplexity: 14.56 -> 2.85
- ROUGE-1: 0.275 -> 0.424

## Contents
- DLL_assignment_2.ipynb : full code (training, evaluation, Gradio demo, LangChain agent)
- my-support-llm/ : trained LoRA adapter
- train_1800.csv, test_200.csv : data splits
- loss_curve.png, comparison_table.csv, rouge_scores.csv : results

## Run
Open the notebook in Google Colab with a T4 GPU and run the cells in order.
"""
open("/content/project/README.md", "w").write(readme)
open("/content/project/requirements.txt", "w").write("transformers\ndatasets\npeft\ntrl\naccelerate\nevaluate\nrouge_score\ngradio\nlangchain\nlangchain-community\n")
