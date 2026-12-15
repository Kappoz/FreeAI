# FreeAI

An experimental, tiny GPT-style language model whose architecture and weights are trained from random initialization on your PC. No Ollama, pretrained model downloads, API keys, or per-message fees.

## Run on Windows

The public website screen is published at https://kappoz.github.io/FreeAI/. It runs no model itself. For your page to answer, double-click **Start FreeAI.bat** on your PC; this starts the private local backend and opens the site. Browser chat uses your PC's CPU, so visitors' GPUs do not matter. Terminal chat and training use your PC's NVIDIA GPU when available. Chat requests from the Pages site go to the local backend on your own PC; they are not sent to GitHub.

To use the terminal directly after setup:

```powershell
.venv\Scripts\python.exe app.py chat
```

## Teach it

Type `/learn topic` in the website or terminal to add one Wikipedia summary to the local training text and start another training run. Type `/web question` to retrieve one Wikipedia excerpt for a single response. The app does not crawl the internet in the background. `/remember text` saves a private note for chat context; `/forget` clears those notes; `/exit` quits terminal chat.

The first run downloads the WikiText-2 language-modeling training split (about 7 MB), then trains new weights from random initialization. This small model learns text patterns but is not instruction-trained; expect rough or incorrect replies. Adding one page at a time does not give it broad knowledge. This is a learning project, not a ChatGPT or Claude replacement. Large language models require vastly more data and computing power.

Model weights, training text, and private notes stay in the ignored `data/` folder and are not part of the public repository. GitHub hosts the public code and static page; it does not run the model. Other people need to run the backend on their own computer to chat with it.

## Development

The browser interface uses HTML, CSS, and JavaScript. The model and local server are written in Python using PyTorch; PyTorch runs neural-network math with its optimized native backend. The starter model code is in `scratch_ai.py`. WikiText-2 is derived from Wikipedia and is licensed under CC BY-SA; see [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md).

This repository is open source under the MIT License.
