# FreeAI

An experimental, tiny GPT-style model trained from random initialization on your PC, then served by a small native C++ program on your VPS. No Ollama, pretrained model weights, API keys, or per-message token fees.

## What runs where

- **PC:** PyTorch uses the RTX 3060 to train the model and export `data/model.bin`.
- **VPS:** a small C++ service loads that file and answers both website and terminal chats on CPU.
- **Website:** [GitHub Pages](https://kappoz.github.io/FreeAI/) hosts the chat screen. It sends requests to the HTTPS server address you enter with **Connect server**; the page does not use visitors' GPUs.
- **Terminal:** `Start FreeAI.bat` opens a small terminal client on your PC. It connects to the same VPS model service.

## Get it running

1. Download the public server binary from the latest GitHub Actions run under the `freeai-server-linux-x64` artifact.
2. Double-click **Train and Export Model.bat** on the PC. It creates a fresh model from random weights and saves `data/model.bin`.
3. Copy the server binary and `data/model.bin` to your VPS. Follow [deploy/README.md](deploy/README.md) to start the server and configure its HTTPS address.
4. Open the Pages site and select **Connect server**. Enter the HTTPS API address from your VPS setup.
5. Run **Start FreeAI.bat** to chat from the terminal. It asks for the same HTTPS address the first time.

The first training run downloads WikiText-2 (about 7 MB) and trains a small model. Training uses your PC GPU; server replies are limited by the VPS CPU. The free VPS plan lists 192 MB RAM and one limited CPU core, so responses are capped at 120 characters to keep it responsive. This experiment produces rough answers and is not a ChatGPT or Claude replacement.

## Learn from a page

Type `/learn topic` in the website or terminal to save one Wikipedia summary in the VPS's local learning collection. Later replies can use a small excerpt as context. Type `/web question` to fetch one excerpt for one reply. The app does not crawl the internet continuously. Saving a page adds reference text; retraining the model still happens on your PC.

## Source, weights, and data

The repository and Pages website are public under the MIT License. Training text, exported weights, and the terminal's saved server address live under the Git-ignored `data/` folder and are not uploaded to GitHub. The first training corpus is derived from Wikipedia and has separate CC BY-SA terms; see [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md).

The browser uses HTML, CSS, and JavaScript. Model training and the terminal client use Python. The VPS inference service is C++. Its source is in `server.cpp`.
