# Weights: inventory what the code loads, then load it from one root

Both porting skills read this file. [`port-model`](../SKILL.md) Phase 1 checks the inventory against the
weights directory it was given. [`port-model-with-gpu`](../../port-model-with-gpu/SKILL.md) Phase 1 stages
the same inventory on its node and proves the result with the network off.

## 1. Inventory the load surface

**Inventory the load surface from the code, not from the README.** A README lists
what a person needs in order to train. The inference path loads its own subset,
and often one extra file buried in a helper.

```sh
grep -rnE "from_pretrained|hf_hub_download|snapshot_download|huggingface_hub|torch\.hub|load_state_dict|torch\.load|safetensors|load_file" --include='*.py' <repo>
```

Write the inventory as a table with these columns:

| artifact | source (HF repo id + revision, URL, or local path) | bytes | subdirectory under the weights root |
|---|---|---|---|

Name each subdirectory the way the config will reference it. There is usually
more than one artifact: a text encoder, a VAE, an auxiliary estimator.

You can get the bytes without a credential. A gated repo's file list and sizes
are public even when its files are not:

```sh
# The listing is paged: follow the `Link: <…>; rel="next"` header until there is none,
# or a large repo's later files are silently missing from the inventory.
url="https://huggingface.co/api/models/<org>/<repo>/tree/<revision>?recursive=true"
while [ -n "$url" ]; do
  page=$(curl -sS -D headers.txt "$url")
  printf '%s' "$page" | jq -r '.[] | select(.type=="file") | "\(.size)\t\(.path)"'
  url=$(tr -d '\r' < headers.txt | sed -n 's/^[Ll]ink: .*<\([^>]*\)>; rel="next".*/\1/p')
done
rm -f headers.txt
```

## 2. Load only from the weights root

**Rewrite every load to a path under the weights root:**
- `from_pretrained("org/name")` becomes `from_pretrained(f"{root}/<subdir>")`.
  A local path never touches the Hub, so the library call itself can stay.
- `hf_hub_download`, `snapshot_download` and URL fetches are deleted. The file is
  in the weights root, so reference it directly. A hub id hard-coded in a helper needs a code
  change to accept a path.
- The root comes from the environment (`REACTOR_WEIGHTS_PATH`), not from a
  constant. In the port the application resolves it with
  `reactor_runtime.get_weights_path()` and passes it to the model half's
  `load()`; the model half never reads the environment.

**Force offline in the image.** Add `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` to the port's
`build.runtime_env`. A load the rewrite missed then raises at startup,
with the file it wanted, instead of downloading. A component that insists on hub-cache semantics gets
an `hf/` cache directory **inside** the weights root, with `HF_HOME` pointing at it, so the cache
travels with the weights.
