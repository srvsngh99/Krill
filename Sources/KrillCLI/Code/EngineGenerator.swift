import Foundation
import KrillEngine
import KrillHarness
import KrillTooling

/// In-process `HarnessGenerator` backed by the loaded `InferenceEngine`. This
/// is the production binding of the loop's one seam: it picks the tool wire
/// format from the model family and accumulates the streamed completion. Greedy
/// decoding - the right default for tool-call reliability on small local models.
struct EngineGenerator: HarnessGenerator {
    let engine: InferenceEngine
    let maxTokens: Int
    /// Reports each completed generation's stats (tok/s, token counts) so a
    /// hosting surface can keep its footer live during agent runs. Called on
    /// the loop's task, after the stream finishes.
    var onStats: (@Sendable (GenerationStats) -> Void)? = nil
    /// Images for the current run's user turn. Re-sent on every iteration so
    /// the model keeps seeing them across tool rounds (the engine's media-
    /// hashed prefix cache absorbs the repeat prefill).
    var imageData: [Data] = []
    var enableThinking: Bool? = nil
    var reasoningEffort: String? = nil

    var toolFormat: ToolCalling.ToolFormat {
        ToolCalling.ToolFormat.forFamily(engine.family)
    }

    /// Append a marker when the model was CUT OFF at its token ceiling.
    ///
    /// Without this the loop cannot tell a finished answer from a severed one:
    /// a reply chopped mid-`<tool_call>` just fails to parse and looks like the
    /// model producing nonsense, and a truncated prose answer reads as complete.
    /// The marker is plain text so it survives into the transcript the user
    /// sees, and it names the flag that fixes it.
    static func annotatingTruncation(_ text: String, stats: GenerationStats?) -> String {
        guard let stats, stats.hitTokenLimit else { return text }
        return text + "\n\n[Krill: reply cut off at the token limit "
            + "(\(stats.generatedTokens) tokens). Raise it with --max-tokens.]"
    }

    func complete(messages: [[String: String]]) async -> String {
        // Serialize against every other in-process generation (foreground chat +
        // other background agents) so decodes never overlap on the single GPU.
        await GenerationGate.shared.acquire()
        defer { GenerationGate.shared.release() }
        let (stream, stats) = engine.generate(
            messages: messages, params: .greedy, maxTokens: maxTokens,
            imageData: imageData.first, imagesData: imageData,
            enableThinking: enableThinking, reasoningEffort: reasoningEffort)
        let text = await collect(stream)
        let s = stats()
        if let s { onStats?(s) }
        return Self.annotatingTruncation(text, stats: s)
    }

    /// Free generation with the tool-name slot constrained (see
    /// `OutputFormat.toolNames`). Families with no unambiguous tool-call
    /// sentinel resolve to an empty sentinel list, and the engine then decodes
    /// unconstrained - identical to `complete(messages:)`.
    func complete(
        messages: [[String: String]], constrainingToolNames toolNames: [String]
    ) async -> String {
        let sentinels = ToolCallSentinels.sentinels(for: toolFormat)
        guard !sentinels.isEmpty, !toolNames.isEmpty else {
            return await complete(messages: messages)
        }
        await GenerationGate.shared.acquire()
        defer { GenerationGate.shared.release() }
        let (stream, stats) = engine.generate(
            messages: messages, params: .greedy, maxTokens: maxTokens,
            imageData: imageData.first,
            format: .toolNames(
                sentinels: sentinels,
                nameKey: ToolCallSentinels.nameKey(for: toolFormat),
                names: toolNames),
            imagesData: imageData,
            enableThinking: enableThinking, reasoningEffort: reasoningEffort)
        let text = await collect(stream)
        let s = stats()
        if let s { onStats?(s) }
        return Self.annotatingTruncation(text, stats: s)
    }

    func complete(
        messages: [[String: String]],
        constrainingToolNames toolNames: [String],
        escalateThinking: Bool
    ) async -> String {
        guard escalateThinking else {
            return toolNames.isEmpty
                ? await complete(messages: messages)
                : await complete(messages: messages, constrainingToolNames: toolNames)
        }
        let sentinels = ToolCallSentinels.sentinels(for: toolFormat)
        let format: OutputFormat? = (!sentinels.isEmpty && !toolNames.isEmpty)
            ? .toolNames(
                sentinels: sentinels,
                nameKey: ToolCallSentinels.nameKey(for: toolFormat),
                names: toolNames)
            : nil
        await GenerationGate.shared.acquire()
        defer { GenerationGate.shared.release() }
        let (stream, stats) = engine.generate(
            messages: messages, params: .greedy, maxTokens: min(maxTokens, 2048),
            imageData: imageData.first, format: format, imagesData: imageData,
            enableThinking: true, reasoningEffort: reasoningEffort)
        let text = await collect(stream)
        let s = stats()
        if let s { onStats?(s) }
        return Self.annotatingTruncation(text, stats: s)
    }

    func completeConstrained(messages: [[String: String]], jsonSchema: String) async -> String {
        // Grammar-constrain decoding to a JSON object matching the tool's
        // parameter schema, so a small model cannot omit required fields.
        // No thinking: the grammar forces JSON from the first token.
        await GenerationGate.shared.acquire()
        defer { GenerationGate.shared.release() }
        let (stream, stats) = engine.generate(
            messages: messages, params: .greedy, maxTokens: 256,
            imageData: imageData.first,
            format: .jsonSchemaCompact(jsonSchema),
            imagesData: imageData,
            enableThinking: false)
        let text = await collect(stream)
        let s = stats()
        if let s { onStats?(s) }
        return Self.annotatingTruncation(text, stats: s)
    }

    private func collect(_ stream: AsyncStream<TokenEvent>) async -> String {
        var out = ""
        for await event in stream {
            // Honor Ctrl-C from the TUI: leaving the for-await drops the stream,
            // whose onTermination cancels the engine's decode loop on the GPU.
            if Task.isCancelled { break }
            if event.isEnd { break }
            out += event.text
        }
        return out
    }
}
