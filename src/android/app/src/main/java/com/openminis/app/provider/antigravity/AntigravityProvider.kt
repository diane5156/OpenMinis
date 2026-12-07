package com.openminis.app.provider.antigravity

import com.openminis.app.data.model.AgentContentPart
import com.openminis.app.data.model.AgentToolDefinition
import com.openminis.app.data.model.LLMError
import com.openminis.app.data.model.LLMMessage
import com.openminis.app.data.model.LLMModel
import com.openminis.app.data.model.LLMResponse
import com.openminis.app.data.model.LLMStreamChunk
import com.openminis.app.data.model.LLMUsage
import com.openminis.app.data.model.ThinkingLevel
import com.openminis.app.network.NetworkHttp
import com.openminis.app.network.NetworkMonitor
import com.openminis.app.network.NetworkTagged
import com.openminis.app.provider.ImageBudget
import com.openminis.app.provider.LLMProvider
import com.openminis.app.provider.MinisUserAgent
import com.openminis.app.provider.OpenCodeSessionHeader
import com.openminis.app.provider.failOnSilentEmptyCompletion
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.util.UUID
import java.util.concurrent.TimeUnit

/**
 * Official Antigravity CLI (`agy acp`) bridge provider for Android — mirrors iOS `AntigravityProvider`
 * + `AntigravityAgentProvider`.
 *
 * Speaks the stateful `/acp/turn` SSE protocol with a user-hosted `agy-acp-bridge` service:
 * - Binds persistent OpenMinis conversations (`sessionId`) to warm `agy acp` sessions.
 * - Injects `systemPrompt` (`SOUL.md`, `GLOBAL.md`, daily memory, Top-20 `SKILL.md` & `MCP` index).
 * - Exposes OpenMinis mobile device tools to `agy acp` via the bridge's loopback Streamable-HTTP
 *   MCP endpoint, yielding `ToolCallComplete` + `Finished("tool_use")` to Android's native agent
 *   loop and resuming with `kind = "tool_results"`.
 */
class AntigravityProvider(
    private val apiKey: String,
    override var model: LLMModel,
    private val basePath: String,
) : LLMProvider, NetworkTagged {

    override val name: String = "Antigravity"

    private val baseClient = OkHttpClient.Builder()
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(10, TimeUnit.MINUTES)
        .writeTimeout(30, TimeUnit.SECONDS)
        .connectionPool(NetworkMonitor.sharedLLMConnectionPool)
        .build()

    override var netTag: String? = null

    /** Persisted conversation UUID; updated on draft-to-session promotion by ChatViewModel. */
    @Volatile
    var sessionId: String? = null

    private val client: OkHttpClient
        get() = NetworkHttp.client(netTag, baseClient)

    override suspend fun sendMessageClamped(
        messages: List<LLMMessage>,
        systemPrompt: String?,
        maxTokens: Int,
        temperature: Double?,
        imageParts: List<LLMMessage.ImagePart>,
        tools: List<AgentToolDefinition>,
        thinkingLevel: ThinkingLevel,
    ): LLMResponse = withContext(Dispatchers.IO) {
        val payload = buildTurnPayload(
            messages = messages,
            systemPrompt = systemPrompt,
            imageParts = imageParts,
            tools = tools,
            thinkingLevel = thinkingLevel,
            stream = false,
            forceOneOff = true,
        )
        val request = buildTurnRequest(payload, stream = false)
        val response = try {
            client.newCall(request).execute()
        } catch (e: Exception) {
            throw mapException(e)
        }
        val bodyStr = response.use { it.body?.string().orEmpty() }
        if (!response.isSuccessful) {
            throw mapHttpError(response.code, bodyStr)
        }
        val json = try {
            JSONObject(bodyStr)
        } catch (e: Exception) {
            throw LLMError.DecodingError(e)
        }
        val text = json.optString("text", "")
        val stopReason = json.optString("stop_reason", "end_turn").ifEmpty { "end_turn" }
        val usage = json.optJSONObject("usage")?.let { parseUsage(it) }
        LLMResponse(text = text, stopReason = stopReason, usage = usage)
    }

    override fun streamMessageClamped(
        messages: List<LLMMessage>,
        systemPrompt: String?,
        maxTokens: Int,
        temperature: Double?,
        imageParts: List<LLMMessage.ImagePart>,
        tools: List<AgentToolDefinition>,
        thinkingLevel: ThinkingLevel,
    ): Flow<LLMStreamChunk> = rawStreamMessage(
        messages = messages,
        systemPrompt = systemPrompt,
        imageParts = imageParts,
        tools = tools,
        thinkingLevel = thinkingLevel,
    ).failOnSilentEmptyCompletion(name)

    private fun rawStreamMessage(
        messages: List<LLMMessage>,
        systemPrompt: String?,
        imageParts: List<LLMMessage.ImagePart>,
        tools: List<AgentToolDefinition>,
        thinkingLevel: ThinkingLevel,
    ): Flow<LLMStreamChunk> = callbackFlow {
        val toolByName = tools.associateBy { it.name }
        val payload = buildTurnPayload(
            messages = messages,
            systemPrompt = systemPrompt,
            imageParts = imageParts,
            tools = tools,
            thinkingLevel = thinkingLevel,
            stream = true,
            forceOneOff = false,
        )
        val request = buildTurnRequest(payload, stream = true)
        val call = client.newCall(request)

        val job = launch(Dispatchers.IO) {
            try {
                val response = call.execute()
                if (!response.isSuccessful) {
                    val errBody = response.use { it.body?.string().orEmpty() }
                    close(mapHttpError(response.code, errBody))
                    return@launch
                }

                response.use { resp ->
                    val stream = resp.body?.byteStream() ?: run {
                        close(LLMError.TransientError("Empty response stream from agy-acp-bridge"))
                        return@launch
                    }
                    val reader = BufferedReader(InputStreamReader(stream, Charsets.UTF_8))
                    var started = false
                    var sawToolCall = false
                    var sawDone = false
                    val reasoningAcc = StringBuilder()
                    var flushedReasoning = false

                    fun flushReasoning() {
                        if (!flushedReasoning && reasoningAcc.isNotEmpty()) {
                            flushedReasoning = true
                            trySend(LLMStreamChunk.ReasoningContent(reasoningAcc.toString()))
                        }
                    }

                    var line: String?
                    while (reader.readLine().also { line = it } != null) {
                        val rawLine = line ?: continue
                        if (!rawLine.startsWith("data:")) continue
                        val jsonStr = rawLine.removePrefix("data:").trim()
                        if (jsonStr.isEmpty() || jsonStr == "[DONE]") continue

                        val evt = try {
                            JSONObject(jsonStr)
                        } catch (_: Exception) {
                            continue
                        }
                        val type = evt.optString("type", "")
                        if (!started) {
                            started = true
                            trySend(LLMStreamChunk.Started)
                        }

                        when (type) {
                            "thinking" -> {
                                val text = evt.optString("text", "")
                                if (text.isNotEmpty()) {
                                    reasoningAcc.append(text)
                                    trySend(LLMStreamChunk.ThinkingDelta(text))
                                }
                            }
                            "text" -> {
                                val text = evt.optString("text", "")
                                if (text.isNotEmpty()) {
                                    trySend(LLMStreamChunk.Text(text))
                                }
                            }
                            "tool_call" -> {
                                val name = evt.optString("name", "")
                                if (name.isNotEmpty()) {
                                    sawToolCall = true
                                    val rawId = evt.optString("id", "").ifEmpty {
                                        "agytc_${UUID.randomUUID().toString().replace("-", "").take(12)}"
                                    }
                                    val id = rawId.replace(Regex("[^a-zA-Z0-9_-]"), "-")
                                    val rawArgs = evt.optJSONObject("args") ?: JSONObject()
                                    val coercedArgs = toolByName[name]?.coerceNestedJsonStrings(rawArgs) ?: rawArgs
                                    trySend(LLMStreamChunk.ToolUseStart(id = id, name = name))
                                    trySend(LLMStreamChunk.ToolCallComplete(id = id, name = name, args = coercedArgs))
                                }
                            }
                            "usage" -> {
                                parseUsage(evt)?.let { u ->
                                    trySend(LLMStreamChunk.Usage(u))
                                }
                            }
                            "error" -> {
                                val msg = evt.optString("message", "Antigravity ACP error")
                                close(LLMError.ProviderError(msg))
                                return@launch
                            }
                            "done" -> {
                                sawDone = true
                                flushReasoning()
                                val rawStop = evt.optString("stop_reason", "end_turn").ifEmpty { "end_turn" }
                                val finalStop = if (sawToolCall) "tool_use" else rawStop
                                trySend(LLMStreamChunk.Finished(stopReason = finalStop))
                            }
                        }
                    }

                    flushReasoning()
                    if (!sawDone && started) {
                        trySend(LLMStreamChunk.Finished(stopReason = if (sawToolCall) "tool_use" else "end_turn"))
                    }
                    close()
                }
            } catch (e: Exception) {
                if (call.isCanceled()) {
                    close(LLMError.Cancelled())
                } else {
                    close(mapException(e))
                }
            }
        }

        awaitClose {
            call.cancel()
            job.cancel()
        }
    }

    private fun buildTurnRequest(payload: JSONObject, stream: Boolean): Request {
        val url = "${basePath.trimEnd('/')}/acp/turn"
        val builder = Request.Builder()
            .url(url)
            .post(payload.toString().toRequestBody("application/json; charset=utf-8".toMediaType()))
            .header("Content-Type", "application/json")
            .header("Accept", if (stream) "text/event-stream" else "application/json")
            .header("User-Agent", MinisUserAgent.DEFAULT)

        val trimmedKey = apiKey.trim()
        if (trimmedKey.isNotEmpty()) {
            builder.header("Authorization", "Bearer $trimmedKey")
        }
        return builder.build()
    }

    private fun buildTurnPayload(
        messages: List<LLMMessage>,
        systemPrompt: String?,
        imageParts: List<LLMMessage.ImagePart>,
        tools: List<AgentToolDefinition>,
        thinkingLevel: ThinkingLevel,
        stream: Boolean,
        forceOneOff: Boolean,
    ): JSONObject {
        val toolNameMap = mutableMapOf<String, String>()
        for (m in messages) {
            for (p in m.contentParts) {
                if (p is AgentContentPart.ToolUse) {
                    toolNameMap[p.id] = p.name
                }
            }
        }

        val persistedSid = sessionId?.trim()?.takeIf { OpenCodeSessionHeader.isPersistedSessionId(it) }
        val isOneOff = forceOneOff || persistedSid == null

        var kind = "prompt"
        val promptBlocks = JSONArray()
        val toolResultsArr = JSONArray()

        val last = messages.lastOrNull()
        val historyMessages = if (messages.isNotEmpty()) messages.dropLast(1) else emptyList()

        if (last != null) {
            val hasToolResults = last.role == LLMMessage.Role.USER &&
                last.contentParts.any { it is AgentContentPart.ToolResult }

            if (hasToolResults) {
                kind = "tool_results"
                for (part in last.contentParts) {
                    when (part) {
                        is AgentContentPart.ToolResult -> {
                            val resolvedName = part.name.ifEmpty { toolNameMap[part.id] ?: "tool" }
                            val item = JSONObject().apply {
                                put("id", part.id)
                                put("name", resolvedName)
                                put("content", part.content)
                                put("is_error", part.isError)
                                if (part.imageData != null) {
                                    ImageBudget.prepareForUpload(part.imageData, part.imageMimeType)?.let { up ->
                                        put("image", JSONObject().apply {
                                            put("mimeType", up.mimeType)
                                            put("data", up.base64())
                                        })
                                    }
                                }
                            }
                            toolResultsArr.put(item)
                        }
                        is AgentContentPart.Text -> {
                            if (part.text.isNotEmpty()) {
                                promptBlocks.put(JSONObject().put("type", "text").put("text", part.text))
                            }
                        }
                        is AgentContentPart.ImageData -> {
                            appendImageBlock(promptBlocks, part.data, part.mimeType)
                        }
                        else -> {}
                    }
                }
            } else {
                if (last.contentParts.isNotEmpty()) {
                    for (part in last.contentParts) {
                        when (part) {
                            is AgentContentPart.Text -> {
                                if (part.text.isNotEmpty()) {
                                    promptBlocks.put(JSONObject().put("type", "text").put("text", part.text))
                                }
                            }
                            is AgentContentPart.ImageData -> {
                                appendImageBlock(promptBlocks, part.data, part.mimeType)
                            }
                            else -> {}
                        }
                    }
                } else {
                    if (last.content.isNotEmpty()) {
                        promptBlocks.put(JSONObject().put("type", "text").put("text", last.content))
                    }
                    for (img in last.imageParts) {
                        appendImageBlock(promptBlocks, img.data, img.mimeType)
                    }
                }
                for (img in imageParts) {
                    appendImageBlock(promptBlocks, img.data, img.mimeType)
                }
            }
        }

        if (kind == "prompt" && promptBlocks.length() == 0) {
            promptBlocks.put(JSONObject().put("type", "text").put("text", "Continue."))
        }

        val seedHistory = JSONArray()
        for (msg in historyMessages) {
            val lines = mutableListOf<String>()
            if (msg.contentParts.isNotEmpty()) {
                for (part in msg.contentParts) {
                    when (part) {
                        is AgentContentPart.Text -> if (part.text.isNotEmpty()) lines.add(part.text)
                        is AgentContentPart.ToolUse -> lines.add("Called tool ${part.name} with ${part.input}")
                        is AgentContentPart.ToolResult -> {
                            val rName = part.name.ifEmpty { toolNameMap[part.id] ?: "tool" }
                            lines.add("Tool $rName returned: ${part.content}")
                        }
                        else -> {}
                    }
                }
            } else if (msg.content.isNotEmpty()) {
                lines.add(msg.content)
            }
            val combined = lines.joinToString("\n").trim()
            if (combined.isNotEmpty()) {
                seedHistory.put(
                    JSONObject()
                        .put("role", msg.role.value)
                        .put("text", combined),
                )
            }
        }

        val toolsArr = JSONArray()
        for (t in tools) {
            toolsArr.put(t.toAnthropicJson())
        }

        return JSONObject().apply {
            put("one_off", isOneOff)
            put("stream", stream)
            put("model", model.id)
            put("thinking_level", thinkingLevel.name.lowercase())
            put("kind", kind)
            put("prompt", promptBlocks)
            put("seed_history", seedHistory)
            put("tools", toolsArr)
            if (persistedSid != null) put("session_id", persistedSid)
            if (toolResultsArr.length() > 0) put("tool_results", toolResultsArr)
            if (!systemPrompt.isNullOrEmpty()) put("system_prompt", systemPrompt)
        }
    }

    private fun appendImageBlock(arr: JSONArray, bytes: ByteArray, declaredMime: String?) {
        val upload = ImageBudget.prepareForUpload(bytes, declaredMime)
        if (upload != null) {
            arr.put(
                JSONObject()
                    .put("type", "image")
                    .put("mimeType", upload.mimeType)
                    .put("data", upload.base64()),
            )
        } else {
            arr.put(JSONObject().put("type", "text").put("text", ImageBudget.UNSENDABLE_IMAGE_PLACEHOLDER))
        }
    }

    private fun parseUsage(json: JSONObject): LLMUsage? {
        val inp = json.optInt("input_tokens", 0)
        val out = json.optInt("output_tokens", 0)
        val think = json.optInt("thinking_tokens", 0)
        val cache = json.optInt("cache_read_tokens", 0)
        if (inp == 0 && out == 0 && think == 0 && cache == 0) return null
        return LLMUsage(
            inputTokens = inp,
            outputTokens = out + think,
            cacheReadInputTokens = cache.takeIf { it > 0 },
            latestContextTokens = inp + cache,
            reasoningTokens = think.takeIf { it > 0 },
        )
    }

    private fun mapHttpError(code: Int, body: String): LLMError {
        val snippet = body.take(300)
        return when {
            code == 401 || code == 403 -> LLMError.InvalidApiKey("Antigravity HTTP $code: $snippet")
            code == 429 -> LLMError.RateLimited()
            code in setOf(500, 502, 503, 504, 529) -> LLMError.TransientError("[$code] $snippet", httpStatus = code)
            else -> LLMError.ProviderError("[$code] $snippet", httpStatus = code)
        }
    }

    private fun mapException(e: Exception): LLMError {
        if (e is LLMError) return e
        com.openminis.app.provider.TlsFailure.toLLMError(e, basePath)?.let { return it }
        if (e is java.io.IOException) return LLMError.NetworkError(e)
        return LLMError.Unknown(e)
    }
}
