# Asteria (FreeAI)

Asteria is an experiment in building a tiny GPT-style language model from random initialization. Its source repository is named FreeAI. You train it on your PC, then Vercel serves the chat website and runs inference on server CPUs. Website visitors do not need a GPU, model installation, API key, or paid AI tokens.

This is not a ChatGPT or Claude replacement. The current model is still small and its replies can be incoherent or wrong. Training from scratch with this small corpus is for learning how language models work.

The current Vercel-compatible model, **Asteria 1-Pleiades**, is 128 wide with 4 transformer layers (about 7 times the parameters of the earlier 64-wide, 2-layer model). Its exported weights remain a few megabytes and fit the current JavaScript inference format. Vercel replies will use more CPU and may be slower. A 1,000-times-larger model would not be practical with this deployment and inference setup.

## What runs where

- **Your PC:** Python and PyTorch train the model; an NVIDIA GPU is used when available. Exporting writes the compact `api/model.bin` weights for Vercel and a local checkpoint in the ignored `data/` folder.
- **Vercel:** serves the `site/` chat page and runs the model in a small JavaScript serverless function on CPU. It does not install PyTorch.
- **GitHub:** public source code and the small trained checkpoint. The starter WikiText corpus and private notes are not uploaded.
- **Terminal:** `python app.py chat` runs the local model using your GPU when PyTorch can access it. `Start FreeAI.bat` is the separate native-server client.

## Train on your PC

1. Install Python 3.12 or newer.
2. Double-click **Train and Export Model.bat**.
3. The script downloads WikiText-2, Dolly 15K, and OpenAssistant OASST1, filters the new sources to short English examples, adds the bundled coding examples, trains the model, and exports the weights. Dataset files and the checkpoint stay in the local, Git-ignored `data/` folder; the small exported model updates `api/model.bin`.
4. Commit and push the updated `api/model.bin` when you want Vercel to serve the new weights. Vercel redeploys from GitHub.

The corpus combines three general text sources (WikiText-2, short Dolly 15K instruction examples, and short English OpenAssistant conversations), ten small original coding packs in `datasets/`, 11,079 filtered examples from a TypeScript-heavy coding instruction source, and 2,048 short examples across seven programming languages. General text batches sample evenly across the available general sources, so Wikipedia does not drown out the smaller conversation sets. The public datasets are downloaded once into the ignored `data/` folder. See [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md) for sources and terms. Training samples roughly one coding sequence in every eight, split between the existing coding corpus and the multi-language examples. Training time depends on your PC and number of steps. The default is 4,000 steps.

### Instruction-tuned candidate

When continuous pretraining is paused, double-click **Fine-tune Asteria 1.bat** to instruction-tune a separate candidate using a language-balanced mix of coding Q&A examples. It saves to `data/asteria-1-instruct.pt` and exports `api/models/asteria-1-instruct.bin`; the existing Pleiades checkpoint and weights remain untouched. The candidate appears as model 2 in local chat/site selection. Compare it with model 1 before publishing. This is a coding-focused experiment, not a promise of a particular chatbot score; validation loss alone does not measure answer quality.

### Continuous training and publishing

After the first training run, double-click **Train Forever and Publish.bat** to resume training without an automatic step limit. On startup, it adds any missing general and coding datasets to the existing local corpus. If training was already running when these sources were added, stop and restart it to load them; the existing checkpoint can resume because the model architecture is unchanged. It saves a local checkpoint and character-level validation-loss report every 1,000 steps. Every 20,000 steps it exports `api/model.bin`, updates [`site/benchmark.json`](site/benchmark.json), commits those two files, and pushes to `main`; the connected Vercel project then deploys the newest weights. Training continues while Vercel builds. Press **Ctrl+C** in the training window to save and publish once before stopping. Keep the PC on; this uses GPU power continuously, and endless training can overfit rather than steadily improve chat quality.

## Deploy to Vercel

1. Push this repository to GitHub.
2. In Vercel, choose **Add New → Project**, import `Kappoz/FreeAI`, and deploy with the default settings. `vercel.json` selects the `site/` folder and packages the model weights with the JavaScript API.
3. Open the deployment URL. The site checks `/api/status` and sends chats to `/api/chat` on the same Vercel project.

Vercel Hobby is free but has monthly usage limits. Its current plan includes 4 active CPU-hours per month, and Hobby Functions have up to 2 GB memory and 300 seconds per invocation. Model replies run on server CPU, so they will be slower than GPU inference. Check Vercel's [Hobby plan](https://vercel.com/docs/plans/hobby) and [Function limits](https://vercel.com/docs/functions/limitations) before sharing it broadly. No outside AI inference service is used.

## Use the web page

Use the model menu in the top bar to switch between **Asteria 0** (the archived 64-wide model) and **Asteria 1-Pleiades** (the current 128-wide model). The selection is saved in that browser. Future releases can be added to the same menu when their weights are published.

The **Use web lookup** button asks Wikipedia for an excerpt and sends it with the question as temporary context. `/web question` does the same for one question. `/learn topic` saves one Wikipedia summary in that browser's local storage; future chats in that browser can include those saved summaries as context. That browser memory is not model training and does not sync to other devices. To change model weights, add suitable text to the local training corpus and train again on your PC.

The chat detects coding requests on the website, local app, and C++ server. For a coding request, it finds a related short example from the original coding packs and gives that example to the model as context; other requests use the regular chat path. It also allows code punctuation and keywords only for coding requests. This lookup can guide the small model, but it cannot guarantee that generated code works.

## Local terminal

With a trained model, double-click **Start Asteria Terminal.bat** for a local chat session. It uses your PC GPU when PyTorch can access it and allows longer replies than the website. The model weights are the same, so GPU affects speed rather than its knowledge or answer quality. Use `/model 0` or `/model 1` to switch models, `/clear` to reset the chat, `/web question` for a Wikipedia lookup, and `/help` to see all commands. The local terminal keeps conversation history for the session; the model's short training context still limits how much it can use at once.

You can also run `python app.py chat` from PowerShell in the project folder. For the separate tiny C++ server package, see [deploy/README.md](deploy/README.md).

### Install the Asteria command

After `install.ps1` is pushed to the public GitHub repository, install Asteria from PowerShell with:

```powershell
irm https://raw.githubusercontent.com/Kappoz/FreeAI/main/install.ps1 | iex
```

The installer downloads the project to `%LOCALAPPDATA%\Asteria`, creates a Python environment, installs the command, and adds it to your user PATH. If you run it from the project folder, it also copies the local trained checkpoint. If CUDA PyTorch is not already installed and an NVIDIA GPU is detected, the installer asks before downloading it (about 2 GB).

Then use `asteria start` to run the local model service in the background, `asteria chat` for terminal conversation, and `asteria stop` to stop the service. The local service uses CUDA when available. `asteria plugins` lists installed extensions. Python packages can add subcommands through the `asteria.plugins` entry-point group; see [PLUGIN_GUIDE.md](PLUGIN_GUIDE.md). Install plugins only from sources you trust because they run as your Windows user.

## Languages and license

The chat page uses HTML, CSS, and JavaScript. Training and local terminal chat use Python; Vercel inference uses JavaScript; the optional native inference service is C++. The project code is MIT licensed. The starter dataset has additional attribution and share-alike obligations described in [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md).
