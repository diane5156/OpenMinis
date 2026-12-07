# OpenMinis `agy-acp-bridge` (Official Antigravity CLI ACP v1 Integration)

`agy-acp-bridge` connects OpenMinis (**iOS** and **Android**) to an official [Google Antigravity CLI (`agy`)](https://antigravity.google/docs/cli/acp/) installation over the documented **Agent Client Protocol (`agy acp`, ACP v1)**.

## Why This Architecture

1. **Official Interface & Credential Isolation**: Runs the unmodified `agy` binary via `agy acp` and `agy models`. Google OAuth login (`agy auth login`) stays exclusively inside `agy` on your server; OpenMinis authenticates to your bridge with its own `BRIDGE_AUTH_TOKEN`.
2. **Full OpenMinis Asset Compatibility**:
   - **Persona & Memory (`SOUL.md`, `GLOBAL.md`, daily logs)**: Injected per session via `agy acp`'s official `_meta.antigravity.systemPrompt.append` capability, plus full `memory_get` / `memory_write` tool execution.
   - **Skills (`SKILL.md`) & MCP (`MCPStore` / `minis-mcp-cli`)**: OpenMinis's skill/MCP index and mobile device tools (`shell_execute`, `file_read`, `file_write`, `file_edit`, `browser_use`, `read_image`, `user_ask`, iOS `apple-*` & Android native offloads) are exposed to `agy acp` via a loopback Streamable-HTTP MCP server (`/mcp/<session_id>`) with automatic `< 1,100B` schema compaction and `80ms` parallel tool-call coalescing.
3. **Seamless Mid-Chat Model Switching**: Switch freely between `agy` models (`gemini-4-neon-xhigh`, `gemini-4-neon-high`, `gemini-4-carbon-high`, `gemini-pro-orchestrator-neon`, etc.) and other providers (Anthropic, OpenAI, Gemini, xAI) inside the same OpenMinis chat, Model Group, Fallback chain, Sub-Agent, or `minis-model-use`.

## Server Setup

1. Install and sign in to official `agy` on your Linux host:
   ```bash
   curl -fsSL https://antigravity.google/cli/install.sh | bash
   agy auth login
   agy models
   ```

2. Deploy `agy-acp-bridge` (binds to `127.0.0.1:18790` by default):
   ```bash
   PUBLIC_BASE_URL="https://your-domain.example/_agy_bridge" \
     bash tools/agy-acp-bridge/install-systemd.sh
   ```

3. Expose over HTTPS via Caddy (example sub-path that coexists cleanly with existing services):
   ```caddyfile
   handle_path /_agy_bridge/* {
       reverse_proxy 127.0.0.1:18790 {
           flush_interval -1
       }
   }
   ```

## Adding to OpenMinis (iOS & Android)

### Option A — One-Click `Import Provider` JSON
Fetch the ready-to-import JSON directly from your bridge:
```bash
curl -fsSL -H "Authorization: Bearer <BRIDGE_AUTH_TOKEN>" \
  "https://your-domain.example/_agy_bridge/acp/export-provider.json" \
  -o agy-provider.json
```
In OpenMinis: **Settings → Providers → `+` → Import Provider** and select `agy-provider.json`.

### Option B — Manual Setup in App
In OpenMinis: **Settings → Providers → Add Provider → Antigravity**:
- **API Key (Bridge Token)**: `<BRIDGE_AUTH_TOKEN>`
- **Custom API Base**: `https://your-domain.example/_agy_bridge`
- **Auto Append `/v1`**: **Off** (`false`)
- Tap **Add Provider** (or **Models → Refresh**) to pull the live model list from `agy models`.
