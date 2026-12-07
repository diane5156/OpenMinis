import Foundation
import os.log

private let logger = AppLogger(category: "AntigravityAgent")

/// AgentProvider implementation that wraps AntigravityProvider for the unified agent loop.
final class AntigravityAgentProvider: AgentProvider {

    let provider: AntigravityProvider

    var name: String { provider.name }
    var model: LLMModel { provider.model }
    var defaultMaxTokens: Int { 16_384 }

    init(provider: AntigravityProvider) {
        self.provider = provider
    }

    func streamAgentMessageClamped(
        messages: [AgentMessage],
        systemPrompt: String?,
        tools: [AgentToolDefinition],
        maxTokens: Int,
        thinkingLevel: ThinkingLevel
    ) async throws -> AsyncThrowingStream<AgentStreamEvent, Error> {
        if provider.isAgyBridgeMode {
            return try await streamBridgeAgent(
                messages: messages,
                systemPrompt: systemPrompt,
                tools: tools,
                thinkingLevel: thinkingLevel
            )
        }

        let geminiContents = convertMessages(messages)
        let geminiTools = convertTools(tools)

        let stream: AsyncThrowingStream<GeminiStreamEvent, Error>
        do {
            stream = try await provider.streamWithTools(
                contents: geminiContents,
                systemPrompt: systemPrompt,
                maxTokens: maxTokens,
                tools: geminiTools,
                thinkingLevel: thinkingLevel
            )
        } catch {
            throw provider.mapError(error)
        }

        return AsyncThrowingStream { continuation in
            let task = Task {
                var emittedTextStart = false
                var hasToolCalls = false
                var reasoningAccumulator = ""
                var emittedReasoning = false

                func flushReasoning() {
                    guard !emittedReasoning, !reasoningAccumulator.isEmpty else { return }
                    emittedReasoning = true
                    continuation.yield(.reasoningContent(reasoningAccumulator))
                }

                do {
                    for try await event in stream {
                        switch event {
                        case .textDelta(let text):
                            if !emittedTextStart {
                                continuation.yield(.contentBlockStart(.text))
                                emittedTextStart = true
                            }
                            continuation.yield(.textDelta(text))

                        case .thinkingDelta(let text):
                            reasoningAccumulator += text
                            continuation.yield(.thinkingDelta(text))

                        case .functionCall(let name, let args, let thoughtSignature):
                            emittedTextStart = false
                            hasToolCalls = true

                            let id = UUID().uuidString
                            let metadata = thoughtSignature.map { ToolCallMetadata(thoughtSignature: $0) }
                            continuation.yield(.contentBlockStart(.toolUse(id: id, name: name)))
                            continuation.yield(.toolCallComplete(id: id, name: name, args: args, metadata: metadata))

                        case .usage(let u):
                            continuation.yield(.usage(u))

                        case .responseModel(let m):
                            continuation.yield(.responseModel(m))

                        case .finishReason(let reason):
                            let mapped: AgentStopReason
                            if hasToolCalls {
                                mapped = .toolUse
                            } else {
                                mapped = switch reason {
                                case "max_tokens": .maxTokens
                                default: .endTurn
                                }
                            }
                            flushReasoning()
                            continuation.yield(.done(stopReason: mapped))

                        case .done:
                            flushReasoning()
                            continuation.yield(.done(stopReason: hasToolCalls ? .toolUse : .endTurn))
                        }
                    }
                    flushReasoning()
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: self.provider.mapError(error))
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    // MARK: - Official `agy-acp-bridge` Agent Loop Integration

    private func streamBridgeAgent(
        messages: [AgentMessage],
        systemPrompt: String?,
        tools: [AgentToolDefinition],
        thinkingLevel: ThinkingLevel
    ) async throws -> AsyncThrowingStream<AgentStreamEvent, Error> {
        let body = buildBridgeAgentPayload(
            messages: messages,
            systemPrompt: systemPrompt,
            tools: tools,
            thinkingLevel: thinkingLevel
        )
        let stream: AsyncThrowingStream<AgyBridgeStreamEvent, Error>
        do {
            stream = try await provider.streamBridgeAgentTurn(body: body)
        } catch {
            throw provider.mapError(error)
        }

        return AsyncThrowingStream { continuation in
            let task = Task {
                var emittedTextStart = false
                var hasToolCalls = false
                var reasoningAccumulator = ""
                var emittedReasoning = false
                var emittedDone = false

                func flushReasoning() {
                    guard !emittedReasoning, !reasoningAccumulator.isEmpty else { return }
                    emittedReasoning = true
                    continuation.yield(.reasoningContent(reasoningAccumulator))
                }

                do {
                    for try await event in stream {
                        switch event {
                        case .model(let m):
                            continuation.yield(.responseModel(m))

                        case .thinking(let text):
                            reasoningAccumulator += text
                            continuation.yield(.thinkingDelta(text))

                        case .text(let text):
                            if !emittedTextStart {
                                continuation.yield(.contentBlockStart(.text))
                                emittedTextStart = true
                            }
                            continuation.yield(.textDelta(text))

                        case .toolCall(let id, let name, let args):
                            emittedTextStart = false
                            hasToolCalls = true
                            continuation.yield(.contentBlockStart(.toolUse(id: id, name: name)))
                            continuation.yield(.toolCallComplete(id: id, name: name, args: args, metadata: nil))

                        case .usage(let u):
                            continuation.yield(.usage(u))

                        case .done(let reason):
                            emittedDone = true
                            flushReasoning()
                            continuation.yield(.done(stopReason: hasToolCalls ? .toolUse : reason))
                        }
                    }
                    flushReasoning()
                    if !emittedDone {
                        continuation.yield(.done(stopReason: hasToolCalls ? .toolUse : .endTurn))
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: self.provider.mapError(error))
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private func buildBridgeAgentPayload(
        messages: [AgentMessage],
        systemPrompt: String?,
        tools: [AgentToolDefinition],
        thinkingLevel: ThinkingLevel
    ) -> [String: Any] {
        var toolNameMap: [String: String] = [:]
        for msg in messages {
            for part in msg.parts {
                if case .toolUse(let id, let name, _, _) = part {
                    toolNameMap[id] = name
                }
            }
        }

        let sid = OpenCodeChannel.normalizedSessionId(provider.resolveSessionId())
        let isOneOff = (sid == nil)

        var kind = "prompt"
        var promptBlocks: [[String: Any]] = []
        var toolResultsPayload: [[String: Any]] = []
        var historyMessages = Array(messages.dropLast())

        if let last = messages.last {
            let hasToolResults = last.role == .user && last.parts.contains {
                if case .toolResult = $0 { return true }
                return false
            }

            if hasToolResults {
                kind = "tool_results"
                for part in last.parts {
                    switch part {
                    case .toolResult(let id, let name, let content, let isError, let imageData, let imageMimeType, _, _, _):
                        let resolvedName = (!name.isEmpty ? name : toolNameMap[id]) ?? "tool"
                        var item: [String: Any] = [
                            "id": id,
                            "name": resolvedName,
                            "content": content,
                            "is_error": isError,
                        ]
                        if let data = imageData {
                            item["image"] = [
                                "mimeType": imageMimeType ?? "image/jpeg",
                                "data": data.base64EncodedString(),
                            ]
                        }
                        toolResultsPayload.append(item)
                    case .text(let text) where !text.isEmpty:
                        promptBlocks.append(["type": "text", "text": text])
                    case .imageData(let data, let mimeType, _):
                        promptBlocks.append([
                            "type": "image",
                            "mimeType": mimeType,
                            "data": data.base64EncodedString(),
                        ])
                    default:
                        break
                    }
                }
            } else {
                for part in last.parts {
                    switch part {
                    case .text(let text) where !text.isEmpty:
                        promptBlocks.append(["type": "text", "text": text])
                    case .imageData(let data, let mimeType, _):
                        promptBlocks.append([
                            "type": "image",
                            "mimeType": mimeType,
                            "data": data.base64EncodedString(),
                        ])
                    default:
                        break
                    }
                }
            }
        } else {
            historyMessages = []
        }

        if kind == "prompt" && promptBlocks.isEmpty {
            promptBlocks.append(["type": "text", "text": "Continue."])
        }

        let seedHistory: [[String: Any]] = historyMessages.compactMap { msg in
            var chunks: [String] = []
            for part in msg.parts {
                switch part {
                case .text(let t) where !t.isEmpty:
                    chunks.append(t)
                case .toolUse(_, let name, let input, _):
                    chunks.append(GeminiAgentProvider.narratedToolCall(name: name, input: input))
                case .toolResult(let id, let name, let content, _, _, _, _, _, _):
                    let resolved = (!name.isEmpty ? name : toolNameMap[id]) ?? "tool"
                    chunks.append(GeminiAgentProvider.narratedToolResult(name: resolved, content: content))
                default:
                    break
                }
            }
            let combined = chunks.joined(separator: "\n")
            guard !combined.isEmpty else { return nil }
            return [
                "role": msg.role == .user ? "user" : "assistant",
                "text": combined,
            ]
        }

        var body: [String: Any] = [
            "one_off": isOneOff,
            "stream": true,
            "model": model.id,
            "thinking_level": thinkingLevel.rawValue,
            "kind": kind,
            "prompt": promptBlocks,
            "seed_history": seedHistory,
            "tools": convertBridgeTools(tools),
        ]
        if let sid {
            body["session_id"] = sid
        }
        if !toolResultsPayload.isEmpty {
            body["tool_results"] = toolResultsPayload
        }
        if let sys = systemPrompt, !sys.isEmpty {
            body["system_prompt"] = sys
        }
        return body
    }

    private func convertBridgeTools(_ tools: [AgentToolDefinition]) -> [[String: Any]] {
        tools.map { tool in
            var properties: [String: [String: Any]] = [:]
            for (name, param) in tool.parameters {
                if let schema = param.schema {
                    var prop = schema.jsonSchema(uppercaseTypes: false, bounds: true)
                    prop["description"] = param.description
                    properties[name] = prop
                    continue
                }
                var prop: [String: Any] = [
                    "type": param.type.rawValue,
                    "description": param.description,
                ]
                if let enumValues = param.enumValues {
                    prop["enum"] = enumValues
                }
                properties[name] = prop
            }
            var inputSchema: [String: Any] = [
                "type": "object",
                "properties": properties,
            ]
            if !tool.required.isEmpty {
                inputSchema["required"] = tool.required
            }
            return [
                "name": tool.name,
                "description": tool.description,
                "input_schema": inputSchema,
            ]
        }
    }

    // MARK: - Message Conversion

    /// Whether the current model is a Claude model (requires `id` on functionCall/functionResponse).
    private var isClaude: Bool { model.id.lowercased().contains("claude") }

    // Internal rather than private ONLY so ToolResultImageWireTests can pin the
    // tool-result image contract directly. See [T-openai-tool-result-image].
    func convertMessages(_ messages: [AgentMessage]) -> [[String: Any]] {
        var toolNameMap: [String: String] = [:]
        for msg in messages {
            for part in msg.parts {
                if case .toolUse(let id, let name, _, _) = part {
                    toolNameMap[id] = name
                }
            }
        }

        let requiresSig = model.id.lowercased().contains("gemini-3")
        var unsignedToolCallIds: Set<String> = []
        if requiresSig {
            for msg in messages {
                for part in msg.parts {
                    if case .toolUse(let id, _, _, _) = part {
                        if toolCallMetadataMap[id]?.thoughtSignature == nil {
                            unsignedToolCallIds.insert(id)
                        }
                    }
                }
            }
            if !unsignedToolCallIds.isEmpty {
                logger.info("[AntigravityAgent] Converting \(unsignedToolCallIds.count) unsigned tool call(s) to text")
            }
        }

        return messages.map { msg in
            let role = msg.role == .user ? "user" : "model"
            var parts: [[String: Any]] = []

            for part in msg.parts {
                switch part {
                case .text(let text):
                    parts.append(["text": text])

                case .toolUse(let id, let name, let input, _):
                    if unsignedToolCallIds.contains(id) {
                        // [T-gemini-unsigned-narration] Plain prose, not a
                        // bracketed marker the model would imitate. Shared with
                        // GeminiAgentProvider — same wire family, same hazard.
                        parts.append(["text": GeminiAgentProvider.narratedToolCall(name: name, input: input)])
                    } else {
                        let sig = toolCallMetadataMap[id]?.thoughtSignature
                        var fcPart = GeminiConversation.functionCallPart(
                            name: name, args: input, thoughtSignature: sig
                        )
                        // Claude models require an `id` field on functionCall parts.
                        if isClaude, var fc = fcPart["functionCall"] as? [String: Any] {
                            fc["id"] = "\(name)-\(id)"
                            fcPart["functionCall"] = fc
                        }
                        parts.append(fcPart)
                    }

                case .toolResult(let id, let name, let content, _, let imageData, let imageMimeType, _, _, _):
                    let resolvedName = (!name.isEmpty ? name : toolNameMap[id]) ?? "unknown"
                    if unsignedToolCallIds.contains(id) {
                        parts.append(["text": GeminiAgentProvider.narratedToolResult(name: resolvedName, content: content)])
                        if let data = imageData {
                            let mime = imageMimeType ?? "image/jpeg"
                            parts.append(["inlineData": ["mimeType": mime, "data": data.base64EncodedString()]])
                        }
                    } else {
                        var frPart = GeminiConversation.functionResponsePart(
                            name: resolvedName, response: ["result": content]
                        )
                        // Claude models require an `id` field on functionResponse parts.
                        if isClaude, var fr = frPart["functionResponse"] as? [String: Any] {
                            fr["id"] = "\(resolvedName)-\(id)"
                            frPart["functionResponse"] = fr
                        }
                        parts.append(frPart)
                        if let data = imageData {
                            let mime = imageMimeType ?? "image/jpeg"
                            parts.append(["inlineData": ["mimeType": mime, "data": data.base64EncodedString()]])
                        }
                    }

                case .imageData(let data, let mimeType, _):
                    let base64 = data.base64EncodedString()
                    parts.append(["inlineData": ["mimeType": mimeType, "data": base64]])
                }
            }

            if parts.isEmpty {
                parts.append(["text": "(empty)"])
            }

            return ["role": role, "parts": parts]
        }
    }

    // MARK: - Tool Conversion

    private func convertTools(_ tools: [AgentToolDefinition]) -> [[String: Any]] {
        tools.map { tool in
            var properties: [String: [String: Any]] = [:]
            for (name, param) in tool.parameters {
                if let schema = param.schema {
                    var prop = schema.jsonSchema(uppercaseTypes: true, bounds: false)
                    prop["description"] = param.description
                    properties[name] = prop
                    continue
                }
                var prop: [String: Any] = [
                    "type": param.type.geminiType,
                    "description": param.description,
                ]
                if let enumValues = param.enumValues {
                    prop["description"] = "\(param.description) (values: \(enumValues.joined(separator: ", ")))"
                }
                properties[name] = prop
            }

            var params: [String: Any] = [
                "type": "OBJECT",
                "properties": properties,
                "required": tool.required,
            ]
            if let ordering = tool.propertyOrdering {
                params["propertyOrdering"] = ordering
            }
            return GeminiConversation.toolDefinition(
                name: tool.name,
                description: tool.description,
                parameters: params
            )
        }
    }

    // MARK: - Thought Signature Tracking

    private var toolCallMetadataMap: [String: ToolCallMetadata] = [:]

    func recordToolCallMetadata(id: String, metadata: ToolCallMetadata?) {
        if let metadata {
            toolCallMetadataMap[id] = metadata
        }
    }

    func restoreToolCallMetadata(_ map: [String: ToolCallMetadata]) {
        toolCallMetadataMap.merge(map) { _, new in new }
    }
}
