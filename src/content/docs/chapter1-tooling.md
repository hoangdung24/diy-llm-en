---
title: "Chapter 1: Tooling"
description: "Track experiments with Weights & Biases: setup, logging, sweeps, and offline runs."
---

`Weights & Biases (W&B)` is a collaboration platform for machine learning experiments. It
records the experiment configuration, shows metrics in real time, runs hyperparameter searches
(Sweeps), and manages model versions. It also snapshots code, tracks datasets, and supports
team reports. In large model research, W&B makes experiments easier to trace, reproduce, and
analyze.

If you are new to W&B, [create an account](https://wandb.ai/login?utm_source=github&utm_medium=code&utm_campaign=wandb&utm_content=quickstart)
and set an [API key](https://wandb.ai/settings) first. The steps below give you a quick start.

## 1. Install and log in

```bash
pip install wandb
```

Log in the first time you use it. You need a [wandb.ai](https://wandb.ai) account.

```bash
wandb login
```

> 💡 **No internet access**: skip the login and use `mode="offline"` (see section 3).

## 2. Basic use: `wandb.init()`

Start a run at the top of your training script:

```python
import wandb

wandb.init(
    project="cs336-a5-sft-v2",          # project name (required)
    entity="your-team-or-username",     # team or user name (optional)
    name="wanda_sft",        # readable run name
    config={
        "model": "Qwen2.5-Math-1.5B",
        "dataset_tag": "raw", # raw, sf, grpo
        "batch_size": 64,
        "max_examples": "1000",
        "seed": 2026,
        "learning_rate": 2e-5,
    }
)
```

You define the `config` yourself. Put every hyperparameter, data path, and model version in
`config`. This makes later filtering and comparison easy.

## 3. Offline mode

When a server has no internet access, use offline mode to save the logs:

```python
wandb.init(mode="offline", ...)
```

W&B saves all logs in the local `wandb/` directory. The name format is
`offline-run-<timestamp>-<id>`.

### Sync to the cloud later

Copy the folder that holds the `wandb/` directory to a machine with internet access. Then run:

```bash
wandb sync wandb/
```

> ⚠️ Note: make sure that the machine is logged in with `wandb login`, and that the run ID
> still exists.

You can also sync one run only:

```bash
wandb sync wandb/offline-run-20260116_113519-vc1rtokn
```

---

## 4. Log metrics: `wandb.log()`

Log scalars, images, and text inside the training or evaluation loop:

```python
for step, batch in enumerate(dataloader):
    loss = model(batch)
    wandb.log({
        "train/loss": loss.item(),
        "train/lr": scheduler.get_last_lr()[0],
        "step": step
    })
```

W&B supports:

- scalars
- images (`wandb.Image`)
- text (`wandb.Table`)
- histograms (`wandb.Histogram`)
- audio and 3D objects (rarely used for LLMs)

> 📌 **Tip**: use `/` to separate namespaces, for example `eval/human_eval_pass@1`. The UI
> groups the metrics by namespace.

## 5. Save models and artifacts

W&B uploads a model checkpoint as an **Artifact** for version control:

```python
artifact = wandb.Artifact(name="llama3-70b-wanda-c4", type="model")
artifact.add_file("checkpoints/model.safetensors")
wandb.log_artifact(artifact)
```

You can reference the model in another experiment later:

```python
artifact = run.use_artifact("llama3-70b-wanda-c4:latest")
artifact_dir = artifact.download()
```

> 🔒 **Note**: model files are large. Do not upload the model parameter files.

## 6. Common problems

#### Q1: Initialization times out?

```python
wandb.errors.CommError: Run initialization has timed out...
```

**Fix**: increase the timeout, or switch to offline mode:

```python
wandb.init(settings=wandb.Settings(init_timeout=120), mode="offline")
```

#### Q2: Can I disable W&B, for example during debugging?

```python
wandb.init(mode="disabled")  # fully silent, no side effects
```

#### Q3: I logged in to PyCharm but W&B still does not show the training run. How do I fix this?

**Cause**: the PyCharm run environment and the terminal that ran `wandb login` are separate.
The login state in the terminal does not reach code that runs inside PyCharm. So the script
starts without the login, and W&B shows no training link.

**Fix**:

- Option 1: run the training script in the PyCharm terminal. Run `python train.py` in the
  PyCharm Terminal. This terminal shares the login environment, so the W&B link appears.
- Option 2: switch to VSCode. Its environment integration usually inherits the terminal login
  state.

---

## 7. Reference material

- Official documentation: https://docs.wandb.ai
- Example repository: https://github.com/wandb/examples

> ✨ **Tip**: spend two minutes on the `config` and the `notes` before each experiment. You
> will thank yourself when you look back.
