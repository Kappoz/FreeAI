# VPS setup

The FreeAI model is trained on the PC and exported as `data/model.bin`. The VPS runs only the small C++ inference service; it does not need Python or PyTorch. This is intended for the free vpsFree.io tier's small memory limit. Replies are CPU-only and deliberately short.

## Copy the two files

1. Run **Train and Export Model.bat** on the PC. It creates `data/model.bin`.
2. In the public GitHub repo, open **Actions**, download the latest `freeai-server-linux-x64` artifact, and unzip it. This binary is built on Ubuntu 24.04 so it runs on the VPS's Ubuntu 24.04 image.
3. Copy `freeai-server` and the PC's `data/model.bin` to your VPS using its SSH/SFTP connection. Keep `model.bin` private; it is ignored by Git.

## Start the model service

Create `data/` beside the binary and put the weights file there. Run the service on the internal port assigned by your VPS control panel:

```sh
mkdir -p data
chmod +x freeai-server
FREEAI_PORT=8080 FREEAI_MODEL=data/model.bin ./freeai-server
```

Replace `8080` with the internal port you configure in the VPS panel. Keep the process running with your preferred service manager after you confirm that it starts.

## Connect the clients

The Pages UI needs an HTTPS API address. Open the Pages site, choose **Connect server**, and enter your HTTPS API URL. The address must reach the C++ service through an HTTPS reverse proxy; GitHub Pages browsers block plain HTTP API calls. The provider's free server uses NAT, so its public port and TLS setup depend on the port forwarding values shown in your account.

The terminal client asks once for the same HTTPS server address and saves it locally in the ignored `data/server-url.txt` file.

The service binds one request at a time, limits replies to 120 characters, and rejects messages sent less than 750 ms apart. Its public endpoint has no user accounts; anyone who knows the address can use it, so share it only as widely as you intend.
