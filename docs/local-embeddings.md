# Offline semantic memory

Select **Memory & Context → Advanced → Embedding provider → MiniLM** to match paraphrases on the CPU.
**Keywords** keeps the lightweight offline search. **Vercel AI Gateway** uses hosted embeddings.
These settings affect memory indexing and lookup only. Other features, including chat and private running notes, have their own network settings.

## Install once from source

Run these commands from the repository root in the Python environment used by Studio.

```powershell
py -3.13 -m pip install -r requirements-minilm.txt
py -3.13 scripts/install_local_embeddings.py
py -3.13 tests/test_local_embeddings.py -v
```

The installer fetches the [Sentence Transformers all-MiniLM-L6-v2 model and tokenizer](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
(about 23.5 MB, Apache 2.0) and verifies their SHA-256 hashes. It stores them under
`%LOCALAPPDATA%\HikariStudio\embeddings\all-MiniLM-L6-v2-quint8-1110a243` on Windows.
On other platforms it uses `$XDG_DATA_HOME/hikari-studio/embeddings`, defaulting to
`~/.local/share/hikari-studio/embeddings`. Re-running the installer skips valid files and replaces damaged ones.

Save the setting in Studio. Use **Refresh** under the provider selector to check indexed memory counts.
MiniLM uses one CPU worker, loads only when needed and never downloads files during recall.
If the model or libraries are unavailable, lookup falls back to keywords locally.
The [English model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) reads up to 256 tokens per input and returns 384-dimensional unit vectors.
