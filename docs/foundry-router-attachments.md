# Foundry Router: pass chat attachments to media-gen (prompt for the Foundry-Router chat)

Paste everything below the line into the Foundry-Router chat.

---

Add "chat attachments for media-gen" to Foundry Router.

## The problem
When a user attaches a picture in a chat (AnythingLLM, Open WebUI, or anything else on our OpenAI-compatible facade) and asks for a media job, the model can't use the picture. "Use this photo as the singer" or "make this picture talk" fails. The image arrives as base64 inside the message (an `image_url` content part with a `data:` URL), and the model can't copy megabytes of base64 into a tool argument. The media-gen MCP server (`Media_Gen`) takes media as references instead: a job id, an `upload:...` reference, or a URL.

## The media-gen side (already deployed, server v5.11)
`POST <media-gen base URL>/upload` with `Content-Type: application/json`:

```json
{"files": [{"name": "attachment-1.png", "type": "image/png", "data": "data:image/png;base64,iVBORw0..."}]}
```

- `data` is either a full `data:` URL or plain base64. `type` is optional when the `data:` URL carries it.
- Up to 20 files per request and 64 MB per request in total. Larger files go to the multipart form at the same path (`file` fields).
- The response is always JSON:

  ```json
  {"uploads": [{"ref": "upload:a6ffd754_attachment_1.png", "kind": "image", "file": "attachment-1.png", "sha256": "..."}],
   "errors": ["notes.txt: not an image, video or audio file"]}
  ```

  It returns HTTP 200 if at least one file was stored, 400 if none were, and 413 if the request is too big.
- The same bytes always get the same `ref` back, because media-gen dedupes by sha256. Re-sending an image from earlier in the conversation is safe; it just costs bandwidth.
- Images, video and audio are accepted. Anything else is rejected per file.
- It needs no auth. It's LAN only, the same as `/mcp`.
- The base URL is the Media_Gen MCP server's URL without `/mcp`, e.g. `http://SERVER_IP:8190/upload`.

## What to build
1. **Where.** Hook in the request path, after the persona and tool set are resolved and before the request goes to the model, so it works for every client and every backend model. Look at how the Media_Gen tools get into a request (`tools/mcp_client.py`, `tools/sync.py`, `tool_policy.py`, `tool_media.py`) and put it where you know Media_Gen is in this request's tool set.
2. **When.** Only when all of these are true:
   - the request's tool set includes at least one Media_Gen tool (after tool policy and dedupe);
   - the persona has the new setting `media_attachments` turned on (default on for personas that have Media_Gen; add it to the persona config and to the admin UI next to the other tool settings);
   - the messages contain media attachments.
3. **Which attachments.**
   - `image_url` parts with a `data:` URL: upload them.
   - `image_url` parts with an http(s) URL served by our own front end or file store (one that may need the client's session): fetch the bytes yourself, then upload them.
   - Any other public http(s) URL: don't upload. Use the URL itself as the reference, since media-gen accepts URLs.
   - If the facade also receives audio (`input_audio` parts) or file parts with audio or video MIME types, handle them the same way. Images are the must-have.
   - Process every user message in the conversation, not just the last one, so "use the photo I sent earlier" works. Cache `sha256(bytes) -> ref` in memory (an LRU of a few hundred entries is plenty) so the same image isn't re-sent on every turn.
4. **Injecting the references.** In the same user message, after its attachments, add one text part:
   `[Attached for media tools: image 1 = upload:a6ffd754_attachment_1.png; image 2 = upload:...]`
   - Number attachments in order across the whole conversation, so the model can refer to "image 2".
   - Keep the original image parts in place, so vision-capable models still see the pictures. If the router already strips images for models that can't see them, keep doing that, but still add the text line.
   - Don't change the system prompt. A single sentence is enough, and only when something was injected: "Attached pictures/audio have media references in [Attached for media tools: ...]; pass those references to Media_Gen tools (image, photo, singer_image, audio, song, video, logo...)."
5. **Failures never block the chat.**
   - Use a 15 s timeout for the upload call.
   - If media-gen is unreachable or rejects a file, add `[image 1 couldn't be passed to media tools: <short reason>]` instead of a reference, log a warning with the persona and the reason (never the base64), and continue.
   - Skip any single attachment over 50 MB with the same kind of note.
6. **Config.**
   - `MEDIA_GEN_UPLOAD_URL`, optional. Default: derive it from the Media_Gen MCP server URL in the router's MCP config (replace the trailing `/mcp` with `/upload`).
   - The per-persona `media_attachments` flag.
   - Log one INFO line per request that injected references (count, kinds, total size, time).
7. **Must not break:**
   - streaming responses;
   - existing tool policy and dedupe;
   - the `Media_Gen` server name and tool names;
   - the existing speech facade (`facade/audio_api.py`) and its parsing of `job_id:` / `STATUS:` lines;
   - requests without attachments, which must be byte-for-byte unchanged.
8. **Tests:**
   - Unit tests for attachment extraction from OpenAI-style messages: string content, list content, multiple images, images in earlier turns, http URLs, non-media parts.
   - Unit tests for reference injection and numbering.
   - Unit test for the sha256 cache.
   - Unit test for failure notes.
   - An integration test against a small fake `/upload` server that returns the JSON above.
   - Show me the diff and the test output before you finish.

## How I'll check it
In AnythingLLM, with a persona that has Media_Gen, I attach a selfie and write "make a 5 second video of this person waving, 480p". The model should call `generate_video` with `image="upload:..."` and the job should succeed. Then, in the same chat, without attaching again: "now make a talking presenter of the same photo saying hello". It should reuse the same reference.
