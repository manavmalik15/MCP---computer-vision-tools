## Vision Tool Registry (MCP) + Benchmark Demos

Thesis: **tool access enhances LLM vision performance on specialized tasks**.

### Setup (clean environment)

```bash
bash scripts/setup_venv.sh
cp .env.example .env
```

Fill `OPENAI_API_KEY` in `.env`.

### Run MCP server (tools registry)

```bash
source .venv/bin/activate
python mcp_server.py
```

Useful modes:

```bash
# Local stdio mode (good for local MCP clients)
python mcp_server.py --transport stdio

# HTTP mode for remote MCP clients / ChatGPT custom connector setup
python mcp_server.py --transport streamable-http --host 0.0.0.0 --port 8000
```

The default Streamable HTTP endpoint is:

```text
http://localhost:8000/mcp
```

### Connect to ChatGPT

ChatGPT custom connectors use **remote MCP servers**. A plain local `localhost` server is **not enough** for ChatGPT to connect directly.

Typical flow:

1. Start the server in HTTP mode:

   ```bash
   source .venv/bin/activate
   python mcp_server.py --transport streamable-http --host 0.0.0.0 --port 8000
   ```

2. Expose it with a public HTTPS URL using your preferred tunnel or deployment platform.
   Example tunnel target:

   ```text
   https://your-public-url.example/mcp
   ```

3. In ChatGPT, open `Settings -> Connectors -> Advanced -> Developer mode` and enable developer mode if needed.

4. Add a custom connector / MCP server and paste the public HTTPS MCP URL.

5. Authenticate if your deployment requires it, then test the tools from Chat or Deep Research.

### Run demo evaluation + plots

```bash
source .venv/bin/activate
python eval_runner.py --n 10
python plot_results.py
```

Outputs:
- `results/results.json`
- `results/run.log`
- `results/cache.jsonl` (so re-runs are cheap)
- `plots/*.png` (one bar chart per benchmark)

### Benchmarks used (sources)
- **DocVQA (public HF subset)**: `nielsr/docvqa_1200_examples` (metric: ANLS). Source: `https://www.docvqa.org/`
- **ChartQA**: `HuggingFaceM4/ChartQA` (paper: `https://arxiv.org/abs/2203.10244`)
- **Industrial anomaly/defect (PCB inspection)**: `AmazonScience/RobustAD` (RobustAD: `https://huggingface.co/datasets/AmazonScience/RobustAD`)
- **Medical imaging (chest X-ray pneumonia)**: `mmenendezg/pneumonia_x_ray`
- **Remote sensing change detection**: `blanchon/LEVIR_CDPlus` (LEVIR-CD+: `https://justchenhao.github.io/LEVIR/`)

### Cost control (keep under ~$20)
- Default `--n 10` → 5 benchmarks × 10 samples × 2 runs (with/without tools) = **100 LLM calls**.
- Tool overlays are **off by default**; enabling `--tool-images` increases token+image cost.
- Re-runs are cheap because predictions are cached in `results/cache.jsonl`.
