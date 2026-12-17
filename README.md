# Asteria (FreeAI)

Asteria is an experiment in building a tiny GPT-style language model from random initialization. Its source repository is named FreeAI. You train it on your PC, then Vercel serves the chat website and runs inference on server CPUs. Website visitors do not need a GPU, model installation, API key, or paid AI tokens.

This is not a ChatGPT or Claude replacement. The current model is still small and its replies can be incoherent or wrong. Training from scratch with this small corpus is for learning how language models work.

**Asteria 1-Pleiades** remains the 128-wide, 4-layer model (about 823,000 unique trainable parameters). **Asteria 1.1-Faculae** is a 144-wide, 32-layer model with about 8.06 million parameters. It keeps its model name and checkpoint; existing trained layers are copied into the expanded network, near-identity layers are added, and the saved step count is preserved. Pleiades is unchanged. The deeper Faculae model does more work per answer, so it will be slower than the 2M version.

The website settings include an optional brief-explanation request. It asks the model for a short user-facing explanation; it does not display private chain-of-thought. The quality of explanations depends on what Asteria has learned.

## What runs where

- **Your PC:** Python and PyTorch train the model; an NVIDIA GPU is used when available. Exporting writes the compact `api/model.bin` weights for Vercel and a local checkpoint in the ignored `data/` folder.
- **Vercel:** serves the `site/` chat page and runs the model in a small JavaScript serverless function on CPU. It does not install PyTorch.
- **GitHub:** public source code and the small trained checkpoint. The starter WikiText corpus and private notes are not uploaded.
- **Terminal:** `python app.py chat` runs the local model using your GPU when PyTorch can access it. `Start FreeAI.bat` is the separate native-server client.

## Train on your PC

1. Install Python 3.12 or newer.
2. Double-click **Train and Export Model.bat**.
3. The script downloads WikiText-2, a sampled portion of WikiText-103, Dolly 15K, and OpenAssistant OASST1, keeps both short and longer conversational examples, adds the bundled coding examples, trains the model, and exports the weights. WikiText-103's two training shards total about 314 MB and are downloaded once. Dataset files and the checkpoint stay in the local, Git-ignored `data/` folder; the small exported model updates `api/model.bin`.
4. Commit and push the updated `api/model.bin` when you want Vercel to serve the new weights. Vercel redeploys from GitHub.

The corpus combines WikiText-2 and a deterministic sample of WikiText-103 with short and longer Dolly 15K and OpenAssistant examples. Longer instruction answers can be 512–4,096 characters. It also includes owner-provided identity and conversational-style examples, a small pinned sample of full-length PG-19 books, ten original coding packs, 11,079 filtered code examples, and 2,048 examples across seven programming languages. General text batches sample evenly across their sources so book text does not drown out conversation examples. Downloaded data stays in the ignored `data/` folder. See [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md) for source and license details. Training samples roughly one coding sequence in every eight, split between the coding sources. Training time depends on your PC and number of steps. The default is 4,000 steps.

### Local Qwen teacher examples

Double-click **Generate Qwen Teacher Data.bat** to use local Qwen3-1.7B to draft answers for 50 questions from the downloaded Dolly and OpenAssistant text datasets. The first run downloads about 4.1 GB of model files; they are cached on D: when available, otherwise in the Windows local app-data folder. Generation uses the CPU by default and checks available memory before loading. To use the GPU when it is free, run `python qwen_teacher.py --device cuda`. It writes candidate answers to `data/qwen3-teacher-candidates.txt`, which stays out of Git and is never included in training automatically. Review and correct candidates, copy only approved Q&A pairs to `data/qwen3-teacher-approved.txt`, then restart training; that file is added as its own balanced general-text source. Asteria keeps its random initialization and checkpoint, while learning from approved Qwen-written examples in its training data.

### Iterative Qwen feedback for Faculae

**Train Asteria 1.1-Faculae.bat** runs a Qwen feedback round automatically every 20,000 training steps. It briefly pauses Asteria, moves Asteria's weights and optimizer state off the GPU, asks the locally selected Qwen3 teacher to grade a 12-question practice set, saves clean corrections to the ignored local file `data/qwen3-teacher-approved.txt`, adds them to the active training mix, then resumes the same training run. Each prompt needs three consecutive clean passes. Once the full set passes, the script creates a new random set with one coding question after every three general questions; it avoids repeating questions until its local pool runs low. An ungradeable Qwen result preserves that prompt's streak, and the displayed streak is capped at 3/3. Qwen uses the GPU during each review when available, so training takes longer at those intervals. Practice prompts and progress stay local. These examples teach response patterns, not real feelings, and Qwen feedback is not a guarantee of correctness.

`datasets/asteria_conversation_style.txt` adds owner-written examples for affectionate, frustrated, proud, and supportive conversations. They can teach Asteria to answer with a warmer tone, while being transparent that it does not actually feel emotions.

### Discord training reports

Create a webhook for a private Discord channel, then double-click **Set Up Discord Notifications.bat** and paste the new webhook URL into its hidden prompt. The URL is saved only to `data/discord-webhook.txt`, which is inside the Git-ignored local data folder. Never commit or share the webhook URL; anyone with it can post to that channel. Each Qwen practice round sends the prompt, Asteria's answer, Qwen's PASS/NEEDS PRACTICE/UNGRADED verdict, and any correction. These are Qwen's judgments and can be wrong. The separate fixed-prompt benchmark sends its answers and review criteria, but does not automatically score them. Notification errors do not stop training.

### Instruction-tuned candidate

When continuous pretraining is paused, double-click **Fine-tune Asteria 1.bat** to instruction-tune a separate candidate using a language-balanced mix of coding Q&A examples. It saves to `data/asteria-1-instruct.pt` and exports `api/models/asteria-1-instruct.bin`; the existing Pleiades checkpoint and weights remain untouched. The candidate appears as model 2 in local chat/site selection. Compare it with model 1 before publishing. This is a coding-focused experiment, not a promise of a particular chatbot score; validation loss alone does not measure answer quality.

### Continuous training and publishing

Double-click **Train Forever and Publish.bat** to resume Pleiades continuously. It keeps using its existing checkpoint and saves every 1,000 steps. Every 20,000 steps it publishes Pleiades weights to `api/model.bin` and its benchmark to [`site/benchmark.json`](site/benchmark.json).

Double-click **Train Asteria 1.1-Faculae.bat** to continue Faculae. Before its next run, stop the open Faculae training window with **Ctrl+C** and wait for it to close, so it saves cleanly. Then reopen the batch file once. It archives the old checkpoint and expands Faculae in place while preserving its trained layers and step count; the optimizer state starts fresh for the larger network. Training automatically lowers its batch size for deeper models and when GPU memory is occupied. Pleiades and its checkpoint stay untouched. Faculae publishes to `api/models/asteria-1-1-faculae.bin` and `site/benchmark-faculae.json` every 20,000 steps. Its exported weights are about 32 MB, below GitHub's 100 MiB single-file limit. Training windows share your GPU, so running more at once may slow each one down.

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

The Vercel chat streams generated text to the page as it arrives. An expandable activity panel shows model loading and reply generation; it reports progress and does not expose private chain-of-thought. Streaming makes a slow answer visible sooner, but total generation time still depends on the server CPU and the selected model.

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
