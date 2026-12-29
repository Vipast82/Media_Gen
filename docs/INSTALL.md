# Installing Media_Gen from scratch

One command builds the programs, starts them, and waits until everything answers. It works on **Linux with Docker** and on
**Windows 10 or 11 with Docker Desktop**. You do not need Python, ComfyUI or any knowledge of Docker.

- [What you need](#what-you-need)
- [Windows](#windows)
- [Linux](#linux)
- [First models](#first-models)
- [Optional parts](#optional-parts)
- [Use it from other devices](#use-it-from-other-devices)
- [A language model for scripts](#a-language-model-for-scripts)
- [Updating, stopping, moving, removing](#updating-stopping-moving-removing)
- [When something goes wrong](#when-something-goes-wrong)

## What you need

| | |
|---|---|
| Graphics card | NVIDIA, RTX 20 or newer, **16 GB** of video memory. Everything was developed on an RTX 4060 Ti 16 GB; other cards are untested. AMD and Intel cards do not work. |
| Driver | NVIDIA driver **580 or newer** (CUDA 13 needs it) |
| Memory | 64 GB for video and 3D. Pictures, music and speech may do with 32 GB. |
| Disk | About 40 GB for the programs, plus the models: 20 GB for pictures only, 300 GB or more for everything. An SSD. |
| Time | 30 to 90 minutes for the first start, nearly all of it downloading, then the models |
| Accounts | A free [Hugging Face](https://huggingface.co) account, for the models whose makers want their licence accepted |

## Windows

1. Install the current [NVIDIA driver](https://www.nvidia.com/drivers).
2. Install [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/) with the WSL 2 option (the default),
   restart if it asks, and start it once.
3. **Before the first install**, two settings that are awkward to change later:
   - *Disk*: Docker keeps programs and models in one file on `C:`. If another drive has more room, change
     Docker Desktop > Settings > Resources > Advanced > **Disk image location**.
   - *Memory*: see [Give Docker more memory](#give-docker-more-memory).
4. Get Media_Gen: on the GitHub page choose **Code > Download ZIP** and unpack it, or run
   `git clone https://github.com/Vipast82/Media_Gen.git`.
5. Double-click **`install.bat`** in that folder. Windows may warn about a file from the internet: *More info > Run anyway*.
   The installer checks the card, the driver, the memory and the disk first, and says what to do when something is missing.
6. The console opens by itself at <http://localhost:8190> when all is ready. Go on with [First models](#first-models).

Finished files are in the `outputs` folder beside `install.bat`.

### Give Docker more memory

Windows gives Docker half of the computer's memory unless told otherwise. On a 64 GB computer that is 32 GB, too little for the
video models. Open Notepad, write these two lines (leave Windows about 12 GB: `52GB` of 64), and save them as
`C:\Users\<your name>\.wslconfig`, with no `.txt` at the end:

```
[wsl2]
memory=52GB
```

Then run `wsl --shutdown` in a terminal and start Docker Desktop again.

## Linux

1. Install the NVIDIA driver, [Docker Engine with Compose](https://docs.docker.com/engine/install/) and the
   [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
2. Then:

   ```
   git clone https://github.com/Vipast82/Media_Gen.git
   cd Media_Gen
   bash install.sh
   ```

   Useful options: `--models /mnt/big/models` keeps the models on another disk, `--lan` opens it to the network,
   `--check` only looks at the computer. All of them: `bash install.sh --help`.
3. Open <http://localhost:8190>, or use `--lan` on a server without a screen. Go on with [First models](#first-models).

**TrueNAS SCALE:** use `compose/media-gen.example.yaml` as a custom app and `deploy.sh` for updates; see the
[README](../README.md#setup).

## First models

The install brings the programs, not the models. In the console:

1. Make a **Read** token at <https://huggingface.co/settings/tokens> and save it under **Models > Tokens**.
2. Open the form of a tool, for example *generate_image*. The form lists the files it needs, with their size; press
   **Download the missing files**. They show under **Models > Downloads**, and need no restart.
3. For a model marked "gated", open its page on Hugging Face with your account and accept the licence first.

A good order (sizes from Hugging Face, December 2026):

| For | Tool | Download | Licence to accept first |
|---|---|---|---|
| Pictures | `generate_image`, `edit_image` | 17.7 GB | yes ([FLUX 3 Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy)) |
| Pictures, without an account | `generate_image` with model *krea* | 19.5 GB | no |
| Speech | `generate_speech` | 5 GB, by itself at the first use | no |
| Music | `generate_music` | 19.9 GB | no |
| Sound effects, background music | `generate_sfx`, `generate_bgm` | 15.0 GB | no |
| Video clips with sound | `generate_video` | 39.7 GB | yes ([LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5)) |
| 3D models | `generate_3d_model` | 19.8 GB | no |
| Talking presenters, lip-sync | `create_presenter_video` | 43 GB (LTX-2.3), plus the pictures | no |

Many of these models may not be used commercially. Check each licence before you publish or sell anything.

## Optional parts

Each is a separate program with its own PyTorch, so it adds 5 to 20 GB and a longer build. Name the ones you want; it is fine
to do this later:

```
bash install.sh rig singer          # Linux
.\install.bat rig singer            # Windows, in a terminal in the folder
```

| Part | What it adds | Models it downloads by itself |
|---|---|---|
| `rig` | Skeletons for 3D models, FBX files, 3D assemblies | 2 GB |
| `singer` | Parody and cover songs, stems, song checks | 12.5 GB |
| `levo` | LeVo 2 songs (personal use only) | several GB |
| `puppet` | Animating a 3D model from a prompt or a video (also installs `rig`) | 9.5 GB |
| `slicer` | The printer's settings and a test slice for 3D prints (Snapmaker Orca, for the Snapmaker U1); no graphics card needed | none |

`rig` and `puppet` use PyTorch versions from before the RTX 50 cards and are not expected to work on those. `puppet` also draws with
the card's OpenGL (EGL), which Docker on Windows may not offer.

## Use it from other devices

After a plain install only this computer can open Media_Gen. To open it to your home network:

```
bash install.sh --lan               # Linux
.\install.bat -Lan                  # Windows
```

This makes a console password and a token for MCP clients, and prints both with the address (they are also in `.env`). Files and
the upload page stay open to anyone on that network who knows the address, so do not forward the port to the internet; the
README's [Security](../README.md#security) section says what is protected and what is not. ComfyUI's own page has no login and stays
on this computer.

## A language model for scripts

Finished videos, comics, podcasts and better prompts need a language model that writes the script. Any server with an
OpenAI-compatible address works (Ollama, LM Studio, llama.cpp, a router). Set it in the console under **Settings > Language model**;
no restart is needed. When it runs on the same computer, use `http://host.docker.internal:PORT/v1` instead of `localhost`
(Ollama: port 11434; LM Studio: 1234). The model server must accept connections from Docker, not only from `localhost`.

## Updating, stopping, moving, removing

| To | Do |
|---|---|
| Update | `git pull` (or unpack the new ZIP over the folder), then the install command again. `.env`, models, settings and results are kept. |
| Stop / start | `docker compose stop` / `docker compose start`, in the folder |
| See what is happening | `docker compose logs -f comfyui` or `media-mcp` |
| Change the port, card or folders | Edit `.env`, then run the install command again. Changing a folder does not move the files in it. |
| Back up the settings, voices and job list | `docker run --rm -v media-gen_state:/s -v "${PWD}:/b" ubuntu:24.04 tar czf /b/media-gen-state.tar.gz -C /s .` |
| Remove the programs, keep the models | `docker compose --profile "*" down --rmi all` |
| Remove everything, models and settings too | `docker compose --profile "*" down --rmi all -v`, then delete the folder. This cannot be undone. |

## When something goes wrong

| What you see | What to do |
|---|---|
| "containers cannot use the graphics card yet" | Windows: run `wsl --update`, restart Docker Desktop. Linux: install the NVIDIA Container Toolkit (link above) and restart Docker. |
| ComfyUI takes very long on the first start | Normal up to about an hour. `docker compose logs -f comfyui` shows the step. An interrupted start goes on at the next one. |
| "not every node pack could be installed" | Usually a download that failed. ComfyUI runs without that pack; `docker compose restart comfyui` tries again. |
| "port is already allocated" | Another program uses 8190 or 8188. Change `MEDIA_GEN_PORT` or `COMFYUI_PORT` in `.env` and run the install again. |
| "unknown host name" in the browser | You opened it by a name it does not know. Add the name to `ALLOWED_HOSTS` in `.env` and run the install again. |
| A download says "no access" | Accept the model's licence on its Hugging Face page and check the token under Models > Tokens. |
| A job stops with "out of memory", or Docker restarts during a video | Windows: [give Docker more memory](#give-docker-more-memory). Close games and other programs that use the card. |
| Something else | The console's **Health** page shows what does not answer and checks every built-in graph; **Logs** has the messages. |
