# DeepSeek-R1 Medical Dataset Fine-Tuning

This repository contains a Jupyter notebook (`qlora-finetuning.ipynb`) demonstrating how to fine-tune the DeepSeek-R1 model on a medical reasoning dataset using QLoRA and LoRA adapters.

The instructions below explain the steps required to reproduce the experiment, including installation of necessary Python packages and configuration of API keys.

---

## 📦 Prerequisites

- Python 3.10+ (tested in a virtual environment or conda environment)
- A CUDA‑enabled GPU (the notebook sets `PYTORCH_CUDA_ALLOC_CONF` to allow expandable segments). **Minimum specs:** at least 8 GB of GPU memory; 16 GB+ is recommended for smoother 4‑bit training. 
- At least 16 GB of system RAM to avoid memory bottlenecks when loading datasets and performing preprocessing.
- Hugging Face account and [Hugging Face CLI](https://huggingface.co/docs/hub/how-to-login) for uploading/downloading models
- Weights & Biases account for experiment tracking (optional but recommended)


## � API Keys & Kaggle Setup

1. **Hugging Face token**:
   - Register at [Hugging Face](https://huggingface.co/) if you haven’t already.
   - Navigate to your profile settings → **Access Tokens** → **New token**.
   - Give it a name, select at least `read`/`write` permissions, then **Generate** and copy the value.

2. **Weights & Biases token**:
   - Sign up at [Weights & Biases](https://wandb.ai/).
   - Open **Settings → API Keys** and copy your key.

3. **Kaggle-specific notes** (if running the notebook on Kaggle Notebooks):
   - Go to **Settings → Accelerator** and select **GPU T4 x2** (or another GPU) to enable hardware acceleration.
   - From the notebook interface click **Add-ons → Secrets**.
   - Create two secrets named `Hugging_Face_Token` and `wnb` and paste the corresponding API values.
   - Within the notebook the `kaggle_secrets` module will pull these into `os.environ` automatically.

> You can also set these environment variables locally (e.g. `export HF_TOKEN=...` / PowerShell `$env:HF_TOKEN=...`) before running the notebook.


## �🔧 Installation

Create and activate a new Python environment, for example:

```bash
python -m venv env
# or
conda create -n deepseek python=3.11
source env/bin/activate    # on Windows: env\Scripts\activate
```

Install the dependencies used in the notebook:

```bash
pip install --upgrade pip

# core libraries
pip install torch torchvision bitsandbytes transformers datasets trl huggingface_hub wandb

# unsloth & zoo (from GitHub) for DeepSeek support
pip uninstall unsloth unsloth-zoo -y
pip install "unsloth @ git+https://github.com/unslothai/unsloth.git"
pip install "unsloth-zoo @ git+https://github.com/unslothai/unsloth-zoo.git"
```

> **Note:** the notebook also imports `kaggle_secrets` for secret management on Kaggle. If you reproduce locally, set the environment variables `HF_TOKEN` and `WANDB_API_KEY` manually instead or install `kaggle`.


## 🔑 Configuration

1. **Hugging Face token**: export or set an environment variable with your HF token.

   ```bash
   export HF_TOKEN="your_token_here"      # Windows PowerShell: $env:HF_TOKEN = "..."
   ```

2. **Weights & Biases token** (optional):

   ```bash
   export WANDB_API_KEY="your_key_here"
   ```

3. Log in from the notebook (or command line):

   ```python
   from huggingface_hub import login
   login(os.environ["HF_TOKEN"])

   import wandb
   wandb.login(key=os.environ["WANDB_API_KEY"])
   ```


## 🧠 Running the Notebook

Open `qlora-finetuning.ipynb` in JupyterLab/Notebook and execute each cell sequentially. The notebook is structured as follows:

1. **Environment setup** – installs packages and configures GPU memory.
2. **Authentication** – log in to Hugging Face and W&B.
3. **Model loading** – download `unsloth/DeepSeek-R1-Distill-Qwen-1.5B` with 4-bit quantization.
4. **Pre-fine-tuning inference** – run an example prompt with chain of thought reasoning.
5. **Prompt formatting** – define a template for supervised fine-tuning with CoT.
6. **Dataset preparation** – load `FreedomIntelligence/medical-o1-reasoning-SFT` and format it.
7. **LoRA setup** – wrap the base model with LoRA adapters using `FastLanguageModel.get_peft_model`.
8. **Training** – create an `UnslothTrainer` and call `trainer.train()` for a small number of steps.
9. **Post-fine-tuning inference** – compare responses before/after fine-tuning using example questions.

Adjust hyperparameters in the notebook to suit your dataset size, GPU memory, and desired number of training steps.


## 📁 File Structure

```
qlora-finetuning.ipynb   # main notebook with all steps described above
README.md                # this file
```


## 🛠 Troubleshooting & Tips

- If you encounter dependency issues with the `trl` or `UnslothTrainer`, make sure all packages are up to date.
- Use `torch.cuda.memory_summary()` and the `PYTORCH_CUDA_ALLOC_CONF` flag to debug memory problems.
- For larger datasets, increase `dataset_num_proc` when mapping and adjust `gradient_accumulation_steps`.


## ✅ License & Credits

This work is based on the `DeepSeek-R1` model and the `unsloth` library. See their respective repositories for licensing information.

---

Feel free to modify the notebook and experiment with other datasets or model sizes. Happy fine‑tuning! 🚀