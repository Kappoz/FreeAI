# Asteria (FreeAI)

Asteria is an experiment in building a tiny GPT-style language model from random initialization. Its source repository is named FreeAI. You train it on your PC, then Vercel serves the chat website and runs inference on server CPUs. Website visitors do not need a GPU, model installation, API key, or paid AI tokens.

This is not a ChatGPT or Claude replacement. The current model is still small and its replies can be incoherent or wrong. Training from scratch with this small corpus is for learning how language models work.

**Asteria 1-Pleiades** remains the 128-wide, 4-layer model (about 823,000 unique trainable parameters). **Asteria 1.1-Faculae** is a separate 144-wide, 4-layer model with about 1.04 million unique trainable parameters. Both fit the existing JavaScript weight format; the larger model may be slower on Vercel's CPU.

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

Double-click **Train Forever and Publish.bat** to resume Pleiades continuously. It keeps using its existing checkpoint and saves every 1,000 steps. Every 20,000 steps it publishes Pleiades weights to `api/model.bin` and its benchmark to [`site/benchmark.json`](site/benchmark.json).

Double-click **Train Asteria 1.1-Faculae.bat** to train Faculae at the same time. It starts from fresh weights at step 0, uses a separate checkpoint at `data/asteria-1-1-faculae.pt`, and leaves Pleiades' checkpoint untouched. It publishes separate weights to `api/models/asteria-1-1-faculae.bin` and its benchmark to `site/benchmark-faculae.json` every 20,000 steps. After the first publish deploys, Faculae appears beside Pleiades in the website model menu. Both training processes share your GPU, so each may run slower. Press **Ctrl+C** in either window to save and publish that model before stopping it. Keep the PC on; endless training can overfit rather than steadily improve chat quality.

After a code update to training, press **Ctrl+C** in each open training window and restart its batch file. Each process resumes its own saved checkpoint, while loading the updated training examples.

Asteria still predicts one character at a time. Predicting ten characters in one step would require a different training objective and could make each character less coherent because later characters would not condition on earlier characters in that group. The current training objective stays unchanged.

Replies stop when Asteria generates the learned `ENDOFANSWER` marker, or an older `Question:`/`Source:` boundary. Continuous training now adds `ENDOFANSWER` after each formatted Q&A example in memory. It does not alter or reset either checkpoint; restart each training window to load the new examples. The website has a 512-character runaway safety ceiling and local generation has a 2,048-character ceiling if no marker appears.

## Deploy to Vercel

1. Push this repository to GitHub.
2. In Vercel, choose **Add New → Project**, import `Kappoz/FreeAI`, and deploy with the default settings. `vercel.json` selects the `site/` folder and packages the model weights with the JavaScript API.
3. Open the deployment URL. The site checks `/api/status` and sends chats to `/api/chat` on the same Vercel project.

Vercel Hobby is free but has monthly usage limits. Its current plan includes 4 active CPU-hours per month, and Hobby Functions have up to 2 GB memory and 300 seconds per invocation. Model replies run on server CPU, so they will be slower than GPU inference. Check Vercel's [Hobby plan](https://vercel.com/docs/plans/hobby) and [Function limits](https://vercel.com/docs/functions/limitations) before sharing it broadly. No outside AI inference service is used.

## Use the web page

Use the model menu in the top bar to switch between **Asteria 0**, **Asteria 1-Pleiades**, and **Asteria 1.1-Faculae** after Faculae's first weight publish. The selection is saved in that browser. Pleiades remains available while Faculae trains and afterward.

The **Use web lookup** button asks Wikipedia for an excerpt and sends it with the question as temporary context. `/web question` does the same for one question. `/learn topic` saves one Wikipedia summary in that browser's local storage; future chats in that browser can include those saved summaries as context. That browser memory is not model training and does not sync to other devices. To change model weights, add suitable text to the local training corpus and train again on your PC.

The chat detects coding requests on the website, local app, and C++ server. For a coding request, it finds a related short example from the original coding packs and gives that example to the model as context; other requests use the regular chat path. It also allows code punctuation and keywords only for coding requests. This lookup can guide the small model, but it cannot guarantee that generated code works.

## Local terminal

With a trained model, double-click **Start Asteria Terminal.bat** for a local chat session. It uses your PC GPU when PyTorch can access it and allows longer replies than the website. The model weights are the same, so GPU affects speed rather than its knowledge or answer quality. Use `/model` to list and switch available models, `/clear` to reset the chat, `/web question` for a Wikipedia lookup, and `/help` to see all commands. The local terminal keeps conversation history for the session; the model's short training context still limits how much it can use at once.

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
