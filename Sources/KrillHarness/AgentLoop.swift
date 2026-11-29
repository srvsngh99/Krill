import Foundation
import KrillTooling
import KrillObs

/// One tool call the loop executed, with its observation.
public struct ToolInvocation: Sendable, Equatable {
    public let name: String
    public let argumentsJSON: String
    public let result: ToolResult
    public init(name: String, argumentsJSON: String, result: ToolResult) {
        self.name = name
        self.argumentsJSON = argumentsJSON
        self.result = result
    }
}

/// One iteration of the loop: the model's (cleaned) text plus any tool calls
/// it made. The final step has an empty `toolCalls`.
public struct AgentStep: Sendable {
    public let assistantText: String
    public let toolCalls: [ToolInvocation]
    public init(assistantText: String, toolCalls: [ToolInvocation]) {
        self.assistantText = assistantText
        self.toolCalls = toolCalls
    }
}

/// The full record of a run: every step, the final answer, whether the loop
/// stopped because the model was done or because it hit the iteration cap, and
/// the final message history (useful for rendering and for a follow-up turn).
public struct AgentTranscript: Sendable {
    public let steps: [AgentStep]
    public let finalText: String
    public let hitIterationLimit: Bool
    /// True when the run stopped because its Task was cancelled (Ctrl-C in the
    /// TUI), as opposed to finishing or hitting the iteration cap.
    public let wasCancelled: Bool
    /// Set when the provider failed; the run ended without a model answer.
    public let failure: String?
    public let messages: [[String: String]]

    public init(
        steps: [AgentStep],
        finalText: String,
        hitIterationLimit: Bool,
        wasCancelled: Bool = false,
        failure: String? = nil,
        messages: [[String: String]]
    ) {
        self.steps = steps
        self.finalText = finalText
        self.hitIterationLimit = hitIterationLimit
        self.wasCancelled = wasCancelled
        self.failure = failure
        self.messages = messages
    }
}

/// An incremental event emitted as the loop runs, so a live UI (the `code` TUI)
/// can render the conversation as it happens instead of waiting for the whole
/// run to finish. Events arrive in the order the loop produces them. The batch
/// `AgentTranscript` is still returned at the end - events are an additive seam,
/// not a replacement.
///
/// Note: events carry the CLEANED (reasoning-stripped, tool-marker-free)
/// assistant text per turn, not raw token deltas. Raw streaming would leak
/// `<tool_call>` markers mid-stream; a renderer shows a working indicator during
/// generation and reveals the clean turn here.
public enum AgentEvent: Sendable, Equatable {
    /// The cleaned preamble text of a turn that is about to call tools (the
    /// `toolStarted`/`toolFinished` events for that turn follow). The text may be
    /// empty when the model jumps straight to a tool call. The TERMINAL turn's
    /// text is delivered by `finalAnswer`, not here - so a consumer can render
    /// `assistantTurn` and `finalAnswer` without ever double-printing.
    case assistantTurn(text: String)
    /// A tool passed the permission gate and is about to run, with the final
    /// (possibly repaired) arguments it will run with.
    case toolStarted(name: String, argumentsJSON: String)
    /// A tool call resolved: it ran, was denied by the permission gate, or named
    /// an unknown tool (distinguish via `invocation.result.isError`).
    case toolFinished(ToolInvocation)
    /// A tool already changed the authoritative live permission box. This event
    /// is observability only; consumers must not treat it as the write mechanism.
    case permissionChanged(from: PermissionMode, to: PermissionMode)
    /// The loop ended with a final answer (a turn with no tool calls). This is
    /// the only event that carries the terminal turn's text.
    case finalAnswer(String)
    /// The loop stopped at the iteration cap without a final answer.
    case iterationLimitReached
    /// The runaway guard ended the run. Harness text for a note, not model output.
    case stopped(String)
    /// The run was cancelled (its Task was cancelled, e.g. Ctrl-C in the TUI).
    case cancelled
}

/// The core agentic loop: inject the tool system turn, then repeatedly
/// generate, parse tool calls (family-aware via `KrillTooling`), execute them,
/// feed observations back, and continue until the model answers without a tool
/// call or the iteration cap is reached.
///
/// Reuses the exact `ToolCalling` rendering/parsing the HTTP server uses, so
/// the in-process harness and the server agree on tool semantics.
public struct AgentLoop: Sendable {
    public let generator: any HarnessGenerator
    public let tools: ToolRegistry
    public let maxIterations: Int
    /// When true, a malformed tool call triggers a second, grammar-constrained
    /// pass that regenerates the bad part:
    ///   - args that do not satisfy the tool's JSON schema (the empty-`{}` failure
    ///     small local models produce) are re-emitted against the schema;
    ///   - a name outside the offered set is re-picked against an enum of the
    ///     offered names (see `resolvedCall`).
    /// This is the in-process differentiator - it is what lets a small model, or one
    /// trained on another harness's tool vocabulary, complete an agentic task instead
    /// of looping on empty arguments or an unknown tool.
    public let constrainToolArgs: Bool
    /// Permission policy consulted before every tool call. The default
    /// (`.acceptAll`) runs every tool, preserving the autonomous flow the loop
    /// shipped with; `.plan` denies mutating tools, `.ask` defers them to `gate`.
    public let permission: PermissionPolicy
    /// Optional authoritative live policy. When present it is re-read for every
    /// call, including later calls emitted in the same model turn.
    public let permissionBox: PermissionBox?
    /// Interactive approver for `.ask` decisions. When the policy returns `.ask`
    /// and this is nil, the call is denied (fail-safe: no silent execution).
    public let gate: (any PermissionGate)?
    /// Optional local session transcript (`~/.krill/sessions`). Nil records nothing.
    public let recorder: SessionRecorder?

    public init(
        generator: any HarnessGenerator,
        tools: ToolRegistry,
        maxIterations: Int = 12,
        constrainToolArgs: Bool = true,
        permission: PermissionPolicy = PermissionPolicy(),
        permissionBox: PermissionBox? = nil,
        gate: (any PermissionGate)? = nil,
        recorder: SessionRecorder? = nil
    ) {
        self.recorder = recorder
        self.generator = generator
        self.tools = tools
        self.maxIterations = max(1, maxIterations)
        self.constrainToolArgs = constrainToolArgs
        self.permission = permission
        self.permissionBox = permissionBox
        self.gate = gate
    }

    /// Run the loop to completion. Pass `onEvent` to observe progress live (the
    /// `code` TUI does); it is called synchronously from the loop in event order.
    /// Omitting it preserves the original batch behavior exactly.
    ///
    /// Pass `priorMessages` (a previous run's `transcript.messages`) to CONTINUE
    /// that conversation: the tool system turn and history are already present,
    /// so they are not re-injected - only the new `user` turn is appended. This
    /// is how the multi-turn TUI carries context across follow-up tasks. When
    /// `priorMessages` is empty, the loop starts fresh (system + user + tool
    /// injection), the original behavior.
    public func run(
        user: String,
        system: String? = nil,
        priorMessages: [[String: String]] = [],
        onEvent: (@Sendable (AgentEvent) -> Void)? = nil
    ) async -> AgentTranscript {
        let format = generator.toolFormat
        let specs = tools.specs()
        let hasTools = !specs.isEmpty

        var messages: [[String: String]]
        if priorMessages.isEmpty {
            messages = []
            if let system, !system.isEmpty {
                messages.append(["role": "system", "content": system])
            }
            messages.append(["role": "user", "content": user])
            messages = ToolCalling.injectToolSystem(into: messages, tools: specs, format: format)
        } else {
            // Continue an existing conversation: tools/history already injected.
            messages = priorMessages
            messages.append(["role": "user", "content": user])
        }

        recorder?.user(user)

        var steps: [AgentStep] = []
        var finalText = ""
        var hitLimit = false
        var cancelled = false
        var failure: String?

        // Runaway guard: calls to skip until the next new mutation, mutations that
        // already succeeded once, and a total tool-call budget.
        var executedSignatures = Set<String>()
        var succeededMutations = Set<String>()
        var executedToolCalls = 0
        let maxToolCalls = maxIterations * 4

        var iteration = 0
        while true {
            // Cooperative cancellation: when the enclosing Task is cancelled
            // (the `code` TUI does this on Ctrl-C), stop between turns rather
            // than starting another generation. The generator is expected to
            // honor cancellation too, so an in-flight turn returns promptly.
            if Task.isCancelled {
                cancelled = true
                break
            }
            if iteration >= maxIterations {
                hitLimit = true
                break
            }
            iteration += 1

            // Constrain the tool-name slot at sampling time so an unknown tool
            // name cannot be produced (layer 0 of 3; see `resolvedCall` for the
            // recovery layers that cover backends and families this cannot).
            // Gated on the same flag as the repair passes: `--no-constrain-args`
            // means "no grammar in my tool calls", and it would be surprising for
            // it to leave a mask installed on every decode.
            let output = constrainToolArgs
                ? await generator.complete(messages: messages, constrainingToolNames: tools.names)
                : await generator.complete(messages: messages)
            if Task.isCancelled {
                cancelled = true
                break
            }
            if let message = HarnessFailure.message(in: output) {
                failure = message
                recorder?.stop(reason: "provider_error")
                break
            }
            let (calls, cleaned) = ToolCalling.extractIfToolsOffered(
                from: output, hasTools: hasTools, format: format,
                knownToolNames: specs.map { $0.name }, tools: specs)
            // Reasoning (`<think>`, Gemma channels) is stripped for display and for a
            // stored final answer; a tool-call turn keeps the raw `output` in history
            // so the model sees the calls it made.
            let visible = strippedForDisplay(cleaned)

            if calls.isEmpty {
                finalText = visible
                messages.append(["role": "assistant", "content": visible])
                steps.append(AgentStep(assistantText: visible, toolCalls: []))
                recorder?.assistant(visible)
                recorder?.stop(reason: "final_answer")
                onEvent?(.finalAnswer(visible))
                break
            }

            // Runaway guard: a turn of only repeats (same call, no new mutation since)
            // or a spent budget ends the run. Signatures carry the posture, so a retry
            // after `request_execute` promotes the run is not a repeat.
            let posture = permissionBox?.effective ?? permission.mode
            let freshCalls = calls.filter {
                !executedSignatures.contains(toolSignature($0, posture: posture))
            }
            let remaining = maxToolCalls - executedToolCalls
            if freshCalls.isEmpty || remaining <= 0 {
                finalText = visible
                messages.append(["role": "assistant", "content": visible])
                steps.append(AgentStep(assistantText: visible, toolCalls: []))
                recorder?.assistant(visible)
                recorder?.stop(reason: freshCalls.isEmpty ? "repeat_guard" : "tool_budget")
                onEvent?(.finalAnswer(visible))
                onEvent?(.stopped(freshCalls.isEmpty
                    ? "the model repeated tool calls it had already made, with nothing changed since"
                    : "the tool-call budget for this task is spent"))
                break
            }
            recorder?.assistant(visible, toolCalls: min(calls.count, remaining))
            onEvent?(.assistantTurn(text: visible))

            // Keep the model's raw tool call in its own conversation turn.
            messages.append(["role": "assistant", "content": output])
            var invocations: [ToolInvocation] = []
            for rawCall in calls {
                if Task.isCancelled { break }
                // Resolve the name BEFORE anything records or reports it, so the
                // permission gate, the observation fed back, and the emitted event
                // all agree on the tool that actually ran.
                let call = await resolvedCall(rawCall, offered: tools.names, history: messages)
                let effectiveBeforeCall = permissionBox?.effective ?? permission.mode
                // Feed `result` back as the observation, record the invocation,
                // and emit it, whether the tool ran, was denied, or was unknown.
                func record(args: String, _ result: ToolResult, ms: Int = 0) {
                    recorder?.toolCall(name: call.name, arguments: args)
                    recorder?.toolResult(name: call.name, content: result.content, isError: result.isError, ms: ms)
                    let invocation = ToolInvocation(
                        name: call.name, argumentsJSON: args, result: result)
                    invocations.append(invocation)
                    if format == .lfm3 || format == .glm4MoeLite || format == .mellum {
                        messages.append(["role": "tool", "content": result.content])
                    } else {
                        messages.append([
                            "role": "user",
                            "content": "Tool result (\(call.name)):\n\(result.content)",
                        ])
                    }
                    onEvent?(.toolFinished(invocation))
                    if case .permissionMode(let mode)? = result.effect {
                        onEvent?(.permissionChanged(from: effectiveBeforeCall, to: mode))
                    }
                }

                let signature = toolSignature(rawCall, posture: effectiveBeforeCall)
                guard executedSignatures.insert(signature).inserted else {
                    record(args: call.argumentsJSON, ToolResult(
                        content: "Skipped: this exact call was already made and nothing has changed since.",
                        isError: false))
                    continue
                }
                // Only calls that get past the repeat guard spend the budget.
                guard executedToolCalls < maxToolCalls else { break }
                executedToolCalls += 1

                guard let tool = tools.tool(named: call.name), let spec = tools.spec(named: call.name) else {
                    recorder?.permission(tool: call.name, decision: "unknown_tool")
                    record(args: call.argumentsJSON,
                           ToolResult(content: "Error: unknown tool '\(call.name)'. "
                               + "Available tools: \(tools.names.joined(separator: ", ")).",
                               isError: true))
                    continue
                }

                // Decide before repairing so a denied tool costs no extra generation;
                // the denial is fed back so the model can adapt. bash is the exception:
                // its read-only check must see the repaired command.
                let isBash = tool is BashTool
                var argsJSON = isBash
                    ? await repairedArgs(for: call, spec: spec, history: messages) : call.argumentsJSON
                let decision = (permissionBox?.policy ?? permission).decision(
                    toolName: call.name, isReadOnly: tool.isReadOnly, isFileEdit: tool.isFileEdit,
                    canRequestExecute: tools.tool(named: "request_execute") != nil,
                    bashCommand: isBash ? Self.command(in: argsJSON) : nil)
                if case .deny(let reason) = decision {
                    recorder?.permission(tool: call.name, decision: "deny", reason: reason)
                    record(args: call.argumentsJSON,
                           ToolResult(content: "Permission denied: \(reason)", isError: true))
                    continue
                }

                if !isBash { argsJSON = await repairedArgs(for: call, spec: spec, history: messages) }

                if case .ask = decision {
                    let approved = await (gate?.approve(
                        toolName: call.name, argumentsJSON: argsJSON) ?? false)
                    if Task.isCancelled { break }
                    recorder?.permission(tool: call.name, decision: approved ? "ask_approved" : "ask_declined")
                    if !approved {
                        record(args: argsJSON, ToolResult(
                            content: gate == nil
                                ? "Permission denied: no terminal was available to ask the user to approve '\(call.name)'."
                                : "Permission denied: the user declined to run '\(call.name)'.",
                            isError: true))
                        continue
                    }
                }

                if case .allow = decision { recorder?.permission(tool: call.name, decision: "allow") }
                onEvent?(.toolStarted(name: call.name, argumentsJSON: argsJSON))
                let t0 = DispatchTime.now().uptimeNanoseconds
                let result = await tool.run(argumentsJSON: argsJSON)
                record(args: argsJSON, result, ms: Int((DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000))
                // A first-time successful mutation makes earlier calls worth re-running
                // (test, fix, re-test), even later in this same turn.
                if !tool.isReadOnly && !result.isError && succeededMutations.insert(signature).inserted {
                    executedSignatures = [signature]
                }
            }
            // A cancel or spent budget can leave calls unanswered; answer them so the
            // next turn never sees a call without a result.
            for call in calls.dropFirst(invocations.count) {
                messages.append([
                    "role": "user",
                    "content": "Tool result (\(call.name)):\nNot run: the turn was stopped before this call.",
                ])
            }
            steps.append(AgentStep(assistantText: visible, toolCalls: invocations))
        }

        if cancelled { recorder?.stop(reason: "cancelled"); onEvent?(.cancelled) }
        else if hitLimit { recorder?.stop(reason: "iteration_limit"); onEvent?(.iterationLimitReached) }

        return AgentTranscript(
            steps: steps, finalText: finalText,
            hitIterationLimit: hitLimit, wasCancelled: cancelled, failure: failure, messages: messages)
    }

    /// Stable identity for a parsed call: name + raw arguments. Two calls with
    /// the same signature are treated as the same action for the runaway guard.
    private func toolSignature(
        _ call: ToolCalling.ParsedToolCall, posture: PermissionMode
    ) -> String {
        posture.rawValue + "\u{1}" + call.name + "\u{1}" + call.argumentsJSON
    }

    /// Strip ALL reasoning blocks from text bound for the display surface.
    /// `ReasoningParser.strip` removes every Gemma channel but only the FIRST
    /// `<think>`/`<thinking>` block per call (the shared server/streaming
    /// convention). Small local models - the target of `krill code` - can emit
    /// several reasoning blocks in one turn, so apply `strip` to a fixpoint:
    /// each pass removes one more block and strictly shrinks the text, so this
    /// terminates. Keeping the loop here (not in the shared parser) leaves the
    /// server/streaming single-block semantics untouched.
    private func strippedForDisplay(_ text: String) -> String {
        var visible = text
        while true {
            let next = ReasoningParser.strip(visible).visible
            if next == visible { return visible }
            visible = next
        }
    }

    /// Resolve a tool call whose name is not in the offered set.
    ///
    /// A wrong name is usually not a hallucination: a model fine-tuned on another
    /// harness's vocabulary names the right capability with the wrong word, which is
    /// how `gemma-4-12b-agentic` asked for `Read` when this harness offers
    /// `read_file`. Three layers handle it. See `docs/TOOL_NAME_RESOLUTION.md`.
    ///
    /// 0. PREVENTION, at sampling time: the generation above constrains the
    ///    tool-name slot to the offered set (`OutputFormat.toolNames`), so on a
    ///    masking backend whose family has an unambiguous tool-call sentinel an
    ///    unknown name is never produced and this function is never needed.
    /// 1. Deterministic normalization (casing, separators, namespace prefixes, and a
    ///    small closed alias table) already ran in the parser - no model call.
    /// 2. If the name is STILL unknown, ask the model to re-pick, grammar-constrained
    ///    to an enum of the offered names.
    ///
    /// Layers 1 and 2 are not redundant: they cover what layer 0 structurally cannot -
    /// families with no sentinel (`.pythonic`, bare-JSON `.llama`), backends that
    /// cannot mask logits, and the server's OpenAI-compatible path.
    ///
    /// Fail-open at every step: if the re-pick does not yield an offered tool, the
    /// original call is returned unchanged and the caller's "unknown tool" result
    /// still reaches the model, which is the conventional recovery signal.
    private func resolvedCall(
        _ call: ToolCalling.ParsedToolCall,
        offered: [String],
        history: [[String: String]]
    ) async -> ToolCalling.ParsedToolCall {
        guard constrainToolArgs, !offered.contains(call.name), !offered.isEmpty
        else { return call }

        let repairMessages = history + [[
            "role": "user",
            "content": ToolCalling.toolNameRegenPrompt(requested: call.name, offered: offered),
        ]]
        let reply = await generator.completeConstrained(
            messages: repairMessages,
            jsonSchema: ToolCalling.toolNameEnumSchema(offered: offered))
        guard let name = ToolCalling.parseRepairedToolName(reply, offered: offered)
        else {
            recorder?.retry(kind: "tool_name_repair", tool: call.name, detail: "failed")
            return call
        }
        recorder?.retry(kind: "tool_name_repair", tool: call.name, detail: "repicked as \(name)")
        return ToolCalling.ParsedToolCall(name: name, argumentsJSON: call.argumentsJSON)
    }

    private static func command(in argumentsJSON: String) -> String {
        guard let data = argumentsJSON.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return "" }
        return obj["command"] as? String ?? ""
    }

    /// Selective, fail-open two-pass arg repair: if the model's free-form args
    /// already satisfy the schema (the common case for capable models), use
    /// them unchanged. Otherwise ask the model to re-emit ONLY the args object,
    /// grammar-constrained to the schema so required fields cannot be omitted,
    /// and accept the regenerated args only if they now satisfy the schema.
    private func repairedArgs(
        for call: ToolCalling.ParsedToolCall,
        spec: ServerToolSpec,
        history: [[String: String]]
    ) async -> String {
        guard constrainToolArgs,
              !ToolCalling.argsSatisfySchema(
                argumentsJSON: call.argumentsJSON, parametersJSON: spec.parametersJSON)
        else { return call.argumentsJSON }

        let repairMessages = history + [["role": "user", "content": ToolCalling.argsRegenPrompt(tool: spec)]]
        let repaired = await generator.completeConstrained(
            messages: repairMessages, jsonSchema: spec.parametersJSON)
        let ok = ToolCalling.argsSatisfySchema(
            argumentsJSON: repaired, parametersJSON: spec.parametersJSON)
        recorder?.retry(kind: "arg_repair", tool: spec.name, detail: ok ? "accepted" : "rejected")
        return ok ? repaired : call.argumentsJSON
    }
}
