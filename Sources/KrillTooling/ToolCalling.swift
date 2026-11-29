import Foundation
import KrillRegistry

/// Model-agnostic tool/function calling (WS-D D1).
///
/// Krill does not depend on any single model's native tool-call template.
/// Instead it injects a compact instruction + the tool JSON-schemas as a
/// system turn and asks the model to emit a sentinel-wrapped call:
///
///     <tool_call>{"name": "...", "arguments": { ... }}</tool_call>
///
/// This convention (Hermes/Qwen-style) works acceptably across the Llama /
/// Qwen / Mistral / Gemma / Phi families Krill serves. Parsing is tolerant
/// of three shapes: `<tool_call>…</tool_call>`, the legacy Gemma
/// `<|tool_call|>…<tool_call|>`, and a bare leading JSON object that has
/// both `name` and `arguments`.
///
/// Pure and Sendable so it is unit-testable without a model or a channel.
public enum ToolCalling {

    public struct ParsedToolCall: Equatable, Sendable {
        public let name: String
        /// Arguments as a JSON *string* (OpenAI wants a string; Ollama wants
        /// the decoded object - callers convert as needed).
        public let argumentsJSON: String

        public init(name: String, argumentsJSON: String) {
            self.name = name
            self.argumentsJSON = argumentsJSON
        }
    }

    /// Wire format a model family was fine-tuned on. Tool calling is
    /// irreducibly model-specific at the token level: there is no universal
    /// format, so the public API stays family-agnostic while this enum
    /// selects the concrete adapter for rendering and parsing.
    ///
    /// - `.gemma4`: native special-token format
    ///   (`<|tool>`/`<|tool_call>call:name{json}`/`<|tool_response>`,
    ///   token ids 46-51) the Gemma 4 checkpoint was trained on; pinned by
    ///   the model's own `tokenizer_config.json` `response_schema`.
    /// - `.hermes`: the generic `<tool_call>{"name",…,"arguments"}…` prompt.
    ///   This matches what Qwen 2.5/3 emit and works acceptably on
    ///   Llama/Mistral; it is the fallback for families without a native
    ///   adapter, NOT a universal default.
    public enum ToolFormat: Sendable {
        case hermes
        case gemma4
        case llama
        case qwen
        case qwenXML
        case lfm3
        case glm4MoeLite
        case laguna
        case mellum
        case mistral
        case phi
        /// Pythonic calls: `name(arg=val)`, `tools.name(arg=val)`, and fenced
        /// ```tool_code / ```python blocks. This is Gemma 3/4's OFFICIAL
        /// function-calling form and what several agentic fine-tunes emit. Like
        /// vLLM's `pythonic` tool-call parser; selectable per-alias.
        case pythonic

        /// Resolve the wire format from the loaded model family
        /// (`InferenceEngine.family`).
        ///
        /// The family-to-template decision is owned by the registry's
        /// `ModelAdapter.chatTemplate` (WS3); this method only maps
        /// the registry's module-neutral `ChatTemplatePolicy` onto
        /// the concrete renderer/parser in this module. A new family
        /// declares its template in `ModelAdapter`, not here - which
        /// is why, e.g., `.moe` resolving to `.qwen` lives there.
        ///
        /// `family` is the loader string from `InferenceEngine.family`,
        /// resolved to a `ModelFamily` by `rawValue`. Every loader
        /// string - `gemma4`, `llama`, `qwen`, `qwen2_5_vl`, `moe`,
        /// `mistral`, `gemma`, `phi`, `glm` - equals its
        /// `ModelFamily.rawValue`, so the resolution always
        /// round-trips.
        ///
        /// A nil or unrecognized family string falls back to
        /// `.hermes`, matching the registry's own default.
        public static func forFamily(_ family: String?) -> ToolFormat {
            guard let family,
                  let modelFamily = ModelFamily(rawValue: family) else {
                return .hermes
            }
            switch ModelAdapter(family: modelFamily).chatTemplate {
            case .hermes: return .hermes
            case .gemma4: return .gemma4
            case .llama: return .llama
            case .qwen: return .qwen
            case .qwenXML: return .qwenXML
            case .lfm3: return .lfm3
            case .glm4MoeLite: return .glm4MoeLite
            case .laguna: return .laguna
            case .mellum: return .mellum
            case .mistral: return .mistral
            case .phi: return .phi
            }
        }

        /// Map a per-alias override string (registry `ResolvedModel.toolFormat`)
        /// onto a format. Returns nil for an unknown string.
        public static func forName(_ s: String) -> ToolFormat? {
            switch s.lowercased() {
            case "hermes": return .hermes
            case "gemma4": return .gemma4
            case "llama": return .llama
            case "qwen": return .qwen
            case "qwenxml": return .qwenXML
            case "lfm3": return .lfm3
            case "glm4_moe_lite": return .glm4MoeLite
            case "laguna", "poolside_v1": return .laguna
            case "mellum": return .mellum
            case "mistral": return .mistral
            case "phi": return .phi
            case "pythonic": return .pythonic
            default: return nil
            }
        }

        /// Resolve the PARSE format for a specific model: a per-alias override
        /// (`AliasMap.resolve(name).toolFormat`) wins; otherwise the family
        /// default. Inject still uses `forFamily`, so a pythonic-pinned model
        /// keeps its trained prompt and only its PARSER changes (vLLM-style).
        public static func forModel(_ modelName: String?, family: String?) -> ToolFormat {
            if let modelName,
               let override = AliasMap.resolve(modelName)?.toolFormat,
               let fmt = forName(override) {
                return fmt
            }
            return forFamily(family)
        }

        public var usesToolRole: Bool { [.lfm3, .qwenXML, .glm4MoeLite, .laguna, .mellum].contains(self) }
    }

    // Gemma 4 native tool special-token ids (added_tokens in the
    // checkpoint's tokenizer.json; emitted as ids, never as text, exactly
    // like the turn markers 105/106/107).
    static let g4ToolOpen = 46     // <|tool>
    static let g4ToolClose = 47    // <tool|>
    static let g4RespOpen = 50     // <|tool_response>
    static let g4RespClose = 51    // <tool_response|>

    // MARK: - Prompt injection

    static func toolSystemPrompt(_ tools: [ServerToolSpec]) -> String {
        var lines = [
            "You can call tools. The available tools are listed as JSON schemas:",
            "",
        ]
        for t in tools {
            lines.append(
                "{\"name\": \"\(t.name)\", \"description\": \"\(escapeForPrompt(t.description))\", \"parameters\": \(t.parametersJSON)}")
        }
        lines.append("")
        lines.append("To call a tool, output ONLY this exact line and nothing else - no explanation, no code fences, do not repeat the schema:")
        lines.append("<tool_call>{\"name\": \"<tool-name>\", \"arguments\": {<the actual argument values>}}</tool_call>")
        lines.append("`arguments` must be the concrete values for this request, not the schema.")
        lines.append("Use multiple <tool_call> lines to call multiple tools.")
        lines.append("If no tool is needed, just answer the user normally with no <tool_call>.")
        return lines.joined(separator: "\n")
    }

    /// Prepare messages so the model sees tools in the format it was trained
    /// on. `format` defaults to `.hermes` so existing callers/tests keep
    /// their exact behavior; the server passes the resolved family adapter.
    public static func injectToolSystem(
        into messages: [[String: String]],
        tools: [ServerToolSpec],
        format: ToolFormat = .hermes
    ) -> [[String: String]] {
        guard !tools.isEmpty else { return messages }
        let hadSystem = messages.contains { $0["role"] == "system" }
        let injected: [[String: String]]
        switch format {
        case .hermes:
            injected = injectHermes(into: messages, tools: tools)
        case .gemma4:
            injected = injectGemma4(into: messages, tools: tools)
        case .llama:
            injected = injectLlama(into: messages, tools: tools)
        case .qwen:
            injected = injectQwen(into: messages, tools: tools)
        case .qwenXML:
            return injectQwen(into: xmlToolHistory(messages), tools: tools, xml: true)
        case .laguna:
            return injectLaguna(into: messages, tools: tools)
        case .mellum:
            return injectQwen(into: messages, tools: tools)
        case .lfm3:
            return injectLFM3(into: messages, tools: tools, addDirective: !hadSystem)
        case .glm4MoeLite:
            return injectGlm4MoeLite(into: messages, tools: tools)
        case .mistral:
            injected = injectMistral(into: messages, tools: tools)
        case .phi:
            injected = injectPhi(into: messages, tools: tools)
        case .pythonic:
            // `.pythonic` is a PARSE-only override (vLLM-style): inject always
            // resolves via `forFamily`, which never yields `.pythonic`, so a
            // pythonic-pinned model is still prompted in its trained family
            // format. This arm is defensive; the generic Hermes block is a safe
            // tool prompt if a caller ever forces pythonic injection.
            injected = injectHermes(into: messages, tools: tools)
        }
        // When the caller brought no system prompt of its own, add a short
        // agentic directive so models that tend to over-call (Mistral, Ornith)
        // stop once they have results instead of looping. Clients that supply
        // their own system prompt keep full control.
        guard !hadSystem else { return injected }
        return appendingAgenticDirective(to: injected)
    }

    /// One-line behavior nudge appended to the tool system turn: call only when
    /// needed, then answer and stop. Curbs the compulsive re-calling some
    /// families show in a multi-step agent loop.
    static let agenticToolDirective =
        "Use tools only when needed. Once you have the tool results, "
        + "reply with the final answer and do not call any more tools."

    private static func appendingAgenticDirective(
        to messages: [[String: String]]
    ) -> [[String: String]] {
        var out = messages
        if let i = out.firstIndex(where: { $0["role"] == "system" }) {
            out[i]["content"] = (out[i]["content"] ?? "") + "\n\n" + agenticToolDirective
            return out
        }
        // No system turn (Gemma 4's `tools` role, Mistral's user-turn tools):
        // hang the nudge off the last user turn so the native structure - and
        // the leading tools turn - stays intact.
        if let i = out.lastIndex(where: { $0["role"] == "user" }) {
            out[i]["content"] = (out[i]["content"] ?? "") + "\n\n" + agenticToolDirective
        }
        return out
    }

    // MARK: - Forced (grammar-constrained) tool calls

    /// Build a JSON-schema string that a forced tool call must match, for
    /// `tool_choice = required | {function:name}`. Decoding is constrained to
    /// this schema so the emitted call is valid + name-correct (best-effort:
    /// the mask fails open if no valid token is available), and
    /// (for a single resolved tool) argument-schema-correct.
    ///
    /// Shape: `{"type":"object","properties":{"name":{...},"arguments":{...}},
    ///          "required":["name","arguments"],"additionalProperties":false}`
    /// - single resolved tool  -> name is `const`, arguments = the tool's own
    ///   parameter schema (full constraint).
    /// - multiple tools (`required`) -> name is `enum` of tool names, arguments
    ///   = any object (the schema grammar has no `oneOf`, so per-name argument
    ///   schemas cannot be expressed; name is still pinned to a valid tool).
    /// Returns nil when no tool resolves (caller falls back to unconstrained).
    public static func forcedToolCallSchema(
        tools: [ServerToolSpec], choice: ServerToolChoice
    ) -> String? {
        let candidates: [ServerToolSpec]
        switch choice {
        case .function(let name):
            guard let t = tools.first(where: { $0.name == name }) else { return nil }
            candidates = [t]
        case .required:
            guard !tools.isEmpty else { return nil }
            candidates = tools
        case .auto, .none:
            return nil
        }

        let nameSchema: [String: Any]
        let argsSchema: Any
        if candidates.count == 1 {
            nameSchema = ["const": candidates[0].name]
            // Embed the tool's own parameter schema (parsed) as the arguments
            // constraint; fall back to a bare object if it does not parse.
            if let data = candidates[0].parametersJSON.data(using: .utf8),
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                argsSchema = obj
            } else {
                argsSchema = ["type": "object"]
            }
        } else {
            nameSchema = ["enum": candidates.map { $0.name }]
            argsSchema = ["type": "object"]
        }

        let schema: [String: Any] = [
            "type": "object",
            "properties": ["name": nameSchema, "arguments": argsSchema],
            "required": ["name", "arguments"],
            "additionalProperties": false,
        ]
        guard let out = try? JSONSerialization.data(withJSONObject: schema),
              let str = String(data: out, encoding: .utf8) else { return nil }
        return str
    }

    /// System turn for a forced tool call: list the tool schemas and instruct a
    /// bare-JSON `{"name","arguments"}` object (no family sentinel - decoding is
    /// schema-constrained, so the bare object is the whole output and parses
    /// directly). Used only when `tool_choice` forces a call.
    static func forcedToolSystemPrompt(
        tools: [ServerToolSpec], choice: ServerToolChoice
    ) -> String {
        var lines = ["You must call a tool. Available tools (JSON schemas):", ""]
        for t in tools {
            lines.append(
                "{\"name\": \"\(escapeForPrompt(t.name))\", \"description\": \"\(escapeForPrompt(t.description))\", \"parameters\": \(t.parametersJSON)}")
        }
        lines.append("")
        if case .function(let name) = choice {
            lines.append("Call the tool named \"\(escapeForPrompt(name))\".")
        }
        lines.append("Respond with ONLY a single JSON object of the form:")
        lines.append("{\"name\": \"<tool-name>\", \"arguments\": {<concrete argument values>}}")
        lines.append("No prose, no code fences, no sentinels - just the JSON object.")
        return lines.joined(separator: "\n")
    }

    /// Inject the forced-tool system turn (replaces the family-specific
    /// injection when `tool_choice` forces a call).
    public static func injectForcedToolSystem(
        into messages: [[String: String]],
        tools: [ServerToolSpec],
        choice: ServerToolChoice
    ) -> [[String: String]] {
        guard !tools.isEmpty else { return messages }
        let sys = forcedToolSystemPrompt(tools: tools, choice: choice)
        // Prepend as a system turn (merge with an existing leading system msg).
        var out = messages
        if let first = out.first, first["role"] == "system" {
            out[0] = ["role": "system", "content": (first["content"] ?? "") + "\n\n" + sys]
        } else {
            out.insert(["role": "system", "content": sys], at: 0)
        }
        return out
    }

    /// Parse the bare, schema-constrained JSON object emitted for a forced
    /// tool call into a `ParsedToolCall`. Tolerant of surrounding whitespace
    /// and a stray code fence. Returns nil if it is not a `{name,arguments}`
    /// object.
    public static func parseForcedToolCall(_ text: String) -> ParsedToolCall? {
        var s = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.hasPrefix("```") {
            s = s.replacingOccurrences(of: "```json", with: "")
                 .replacingOccurrences(of: "```", with: "")
                 .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        // Take from the first '{' to the last '}' (constrained output is a bare
        // object, but be defensive).
        guard let lo = s.firstIndex(of: "{"), let hi = s.lastIndex(of: "}"), lo < hi else {
            return nil
        }
        let objStr = String(s[lo...hi])
        guard let data = objStr.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let name = obj["name"] as? String else { return nil }
        let argsValue = obj["arguments"] ?? [String: Any]()
        let argsJSON: String
        if let argsData = try? JSONSerialization.data(
            withJSONObject: argsValue, options: .withoutEscapingSlashes),
           let str = String(data: argsData, encoding: .utf8) {
            argsJSON = str
        } else {
            argsJSON = "{}"
        }
        return ParsedToolCall(name: name, argumentsJSON: argsJSON)
    }

    // MARK: - Auto tool-call argument constraining (two-pass)

    /// Gate for the two-pass argument constraint: does `argumentsJSON` satisfy
    /// the tool's `parametersJSON` schema well enough to pass through? True
    /// when the args parse as a JSON object AND every `required` key in the
    /// schema is present. Tools with no required keys always pass (an empty
    /// object is valid for them, so there is nothing to re-generate).
    ///
    /// This is intentionally a presence check, not full type validation - it
    /// targets the dominant small-model failure (empty `{}` / missing required
    /// fields, e.g. codex's shell tool missing `cmd`) without forcing a second
    /// pass on otherwise-usable arguments. Pure + unit-testable.
    public static func argsSatisfySchema(argumentsJSON: String, parametersJSON: String) -> Bool {
        guard let argsData = argumentsJSON.data(using: .utf8),
              let args = try? JSONSerialization.jsonObject(with: argsData) as? [String: Any]
        else { return false }  // not even a JSON object -> must re-generate
        guard let schemaData = parametersJSON.data(using: .utf8),
              let schema = try? JSONSerialization.jsonObject(with: schemaData) as? [String: Any],
              let required = schema["required"] as? [String], !required.isEmpty
        else { return true }   // no required keys -> nothing to enforce
        return required.allSatisfy { args[$0] != nil }
    }

    /// Instruction turn for pass 2: ask the model for ONLY the JSON arguments
    /// object for `tool`. Decoding is grammar-constrained to the tool's
    /// parameter schema, so this only needs to orient the model.
    public static func argsRegenPrompt(tool: ServerToolSpec) -> String {
        return "Now output ONLY the JSON arguments object to call the tool "
            + "\"\(escapeForPrompt(tool.name))\". Its parameter schema is: "
            + "\(tool.parametersJSON). Respond with a single JSON object giving "
            + "concrete values for the required arguments - no prose, no code fences."
    }

    /// Ask the model to re-pick a tool by name from the offered set.
    ///
    /// Paired with `toolNameEnumSchema`, which constrains the reply so a name
    /// outside the offered set is not representable - the same "make it
    /// unrepresentable rather than repair it after the fact" approach the
    /// arguments path takes.
    public static func toolNameRegenPrompt(requested: String, offered: [String]) -> String {
        return "The tool \"\(escapeForPrompt(requested))\" does not exist. The available "
            + "tools are: \(offered.map { escapeForPrompt($0) }.joined(separator: ", ")). "
            + "Pick the one that performs the action you intended and respond with a "
            + "single JSON object of the form {\"tool\": \"<name>\"} - no prose, no code fences."
    }

    /// JSON Schema constraining a reply to `{"tool": "<one of the offered names>"}`.
    public static func toolNameEnumSchema(offered: [String]) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let names = (try? encoder.encode(offered)).flatMap { String(data: $0, encoding: .utf8) }
            ?? "[]"
        return #"{"type":"object","properties":{"tool":{"enum":\#(names)}},"required":["tool"]}"#
    }

    /// Pull the `tool` field out of a `toolNameEnumSchema` reply, accepting it only
    /// when it names an offered tool. Returns nil otherwise so callers can fail open.
    public static func parseRepairedToolName(_ text: String, offered: [String]) -> String? {
        guard let objectJSON = parseArgsObject(text),
              let data = objectJSON.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let name = obj["tool"] as? String,
              offered.contains(name)
        else { return nil }
        return name
    }

    /// Parse a bare arguments object (pass-2 output) into a compact JSON
    /// string. Tolerant of surrounding whitespace and a stray code fence.
    /// Returns nil if no JSON object is present.
    public static func parseArgsObject(_ text: String) -> String? {
        var s = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.hasPrefix("```") {
            s = s.replacingOccurrences(of: "```json", with: "")
                 .replacingOccurrences(of: "```", with: "")
                 .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard let lo = s.firstIndex(of: "{"), let hi = s.lastIndex(of: "}"), lo < hi else {
            return nil
        }
        let objStr = String(s[lo...hi])
        guard let data = objStr.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let out = try? JSONSerialization.data(withJSONObject: obj, options: .withoutEscapingSlashes),
              let str = String(data: out, encoding: .utf8) else { return nil }
        return str
    }

    /// Llama 3.x native path. The Llama checkpoint ships a full chat
    /// template whose `tools_in_user_message` branch (default) prepends an
    /// exact instruction + the tool JSON schemas to the first user message;
    /// the model then emits a bare `{"name":…, "parameters":…}` object (no
    /// sentinel). swift-transformers does not pass `tools` into the Jinja
    /// context ("not supported yet"), so we reproduce that branch's output
    /// verbatim as message text - byte-for-byte what the model was trained
    /// on - instead of the foreign Hermes prompt.
    private static func injectLlama(
        into messages: [[String: String]],
        tools: [ServerToolSpec]
    ) -> [[String: String]] {
        // Mirror Ollama's llama3.2 template exactly: each tool is the
        // compact `{"type":"function","function":{…}}` JSON, one per line.
        var schemas: [String] = []
        for t in tools {
            let params = (try? JSONSerialization.jsonObject(
                with: Data(t.parametersJSON.utf8))) ?? [String: Any]()
            let fn: [String: Any] = [
                "type": "function",
                "function": ["name": t.name, "description": t.description,
                             "parameters": params],
            ]
            if let d = try? JSONSerialization.data(withJSONObject: fn),
               let s = String(data: d, encoding: .utf8) {
                schemas.append(s)
            }
        }
        // The tool block Ollama splices into the LAST user turn.
        let toolBlock =
            "Given the following functions, please respond with a JSON for a function call "
            + "with its proper arguments that best answers the given prompt.\n\n"
            + "Respond in the format {\"name\": function name, \"parameters\": "
            + "dictionary of argument name and its value}. Do not use variables.\n\n"
            + schemas.map { "\($0)\n" }.joined(separator: "\n") + "\n"

        // System guidance Ollama prepends when tools are present - without
        // it the small model over-triggers and never answers after a result.
        let sysGuide =
            "When you receive a tool call response, use the output to format "
            + "an answer to the orginal user question.\n\n"
            + "You are a helpful assistant with tool calling capabilities."

        // Un-transform the canonical Hermes turns first (so role detection
        // below sees real `assistant`/`ipython` turns), then locate the
        // last user turn to receive the tool block.
        var work: [[String: String]] = []
        for var m in messages {
            let role = m["role"] ?? "user"
            let content = m["content"] ?? ""
            if role == "user",
               let inner = between(content, "<tool_response>", "</tool_response>") {
                let result = stripNormalizerNamePrefix(inner)
                work.append(["role": "ipython", "content": result])
                continue
            }
            if role == "assistant", content.contains("<tool_call>") {
                let (calls, rest) = extractHermes(from: content)
                if !calls.isEmpty {
                    // Map ALL calls (Ollama's llama3.2 template emits one
                    // {"name","parameters"} object per ToolCall), matching
                    // injectGemma4's multi-call handling.
                    let native = calls.map {
                        "{\"name\": \"\($0.name)\", \"parameters\": \($0.argumentsJSON)}"
                    }.joined(separator: "\n")
                    m["content"] = rest.isEmpty ? native : rest + "\n" + native
                }
            }
            work.append(m)
        }
        let lastUser = work.lastIndex { ($0["role"] ?? "user") == "user" }

        var out: [[String: String]] = []
        if let first = work.first, first["role"] == "system" {
            out.append(["role": "system",
                        "content": (first["content"] ?? "") + "\n\n" + sysGuide])
        } else {
            out.append(["role": "system", "content": sysGuide])
        }
        for (i, m) in work.enumerated() {
            if i == 0, m["role"] == "system" { continue }
            if i == lastUser {
                out.append(["role": "user",
                            "content": toolBlock + (m["content"] ?? "")])
            } else {
                out.append(m)
            }
        }
        if lastUser == nil {
            out.append(["role": "user", "content": toolBlock])
        }
        return out
    }

    /// Qwen 2.5 / 3 native path. The call/result sentinels ARE the Hermes
    /// `<tool_call>{"name","arguments"}</tool_call>` convention (so the parser
    /// and history un-transform are shared), but the model was fine-tuned on a
    /// SPECIFIC tool-definition block - the chat template's `# Tools` section
    /// with the schemas inside `<tools></tools>` XML tags - not on the generic
    /// Hermes instruction. swift-transformers drops the `tools` Jinja variable,
    /// so (like the Llama/Mistral paths) we reproduce that block verbatim into
    /// the system message, byte-for-byte what the official template renders and
    /// what Ollama sends. The earlier generic Hermes prompt elicited tool calls
    /// less reliably on the same weights (BENCHMARK_ISSUES #6); the canonical
    /// format aligns the call decision with Ollama.
    private static func injectQwen(
        into messages: [[String: String]],
        tools: [ServerToolSpec],
        xml: Bool = false
    ) -> [[String: String]] {
        // Each tool is the OpenAI `{"type":"function","function":{…}}` spec, one
        // per line inside <tools>, exactly as `tool | tojson` renders it.
        var schemas: [String] = []
        for t in tools {
            let params = (try? JSONSerialization.jsonObject(
                with: Data(t.parametersJSON.utf8))) ?? [String: Any]()
            let fn: [String: Any] = [
                "type": "function",
                "function": ["name": t.name, "description": t.description,
                             "parameters": params],
            ]
            let schema = xml ? toolJSON(fn) : (try? JSONSerialization.data(withJSONObject: fn))
                .map { String(decoding: $0, as: UTF8.self) }
            if let s = schema {
                schemas.append(s)
            }
        }
        if xml {
            var out = messages
            let hasSystem = out.first?["role"] == "system"
            let system = (out.first?["content"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            var prompt = "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
                + schemas.joined(separator: "\n") + "\n</tools>\n\n" + qwenXMLToolInstructions
            if hasSystem {
                if !system.isEmpty { prompt += "\n\n" + system }
                out[0]["content"] = prompt
            } else {
                out.insert(["role": "system", "content": prompt], at: 0)
            }
            return out
        }
        // The official template's tool block. The closing `<|im_end|>` is added
        // by the chat-template turn wrapper, so it is intentionally omitted here.
        let block =
            "# Tools\n\nYou may call one or more functions to assist with the user query."
            + "\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>"
            + schemas.map { "\n" + $0 }.joined()
            + "\n</tools>\n\nFor each function call, return a json object with function name and"
            + " arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
            + "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"

        var out = messages
        if let first = out.first, first["role"] == "system" {
            // Append the block to the existing system content, matching the
            // template's `{system}\n\n# Tools...` layout.
            out[0]["content"] = (first["content"] ?? "") + "\n\n" + block
        } else {
            // No system turn: carry the block as the system message. We do NOT
            // splice in the official template's "You are Qwen..." default, since
            // the `.qwen` tool format also serves non-Qwen MoE checkpoints
            // (OLMoE / DeepSeek-V2 / Mixtral); the `# Tools` block is the part
            // the model keys on for the call decision.
            out.insert(["role": "system", "content": block], at: 0)
        }
        return out
    }

    private static let qwenXMLToolInstructions = """
        If you choose to call a function ONLY reply in the following format with NO suffix:

        <tool_call>
        <function=example_function_name>
        <parameter=example_parameter_1>
        value_1
        </parameter>
        <parameter=example_parameter_2>
        This is the value for the second parameter
        that can span
        multiple lines
        </parameter>
        </function>
        </tool_call>

        <IMPORTANT>
        Reminder:
        - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
        - Required parameters MUST be specified
        - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
        - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
        </IMPORTANT>
        """

    /// Mistral native path. Mistral 7B Instruct v0.3 / Nemo / Small were
    /// fine-tuned on `[AVAILABLE_TOOLS][ … ][/AVAILABLE_TOOLS]` (the tool
    /// schemas, immediately before the final user `[INST]`), emit calls as
    /// `[TOOL_CALLS][{"name":…,"arguments":{…}}]`, and take results back as
    /// `[TOOL_RESULTS]{"content":…}[/TOOL_RESULTS]`. The checkpoint ships a
    /// chat template that renders the `[INST]` turns but - like every family
    /// here - swift-transformers drops the `tools`, so we splice the tool
    /// block into the last genuine user turn as text (`[AVAILABLE_TOOLS]` and
    /// friends are added tokens that re-encode to their special ids 5-9) and
    /// un-transform the canonical Hermes history back to Mistral's native
    /// call/result shapes.
    private static func injectMistral(
        into messages: [[String: String]],
        tools: [ServerToolSpec]
    ) -> [[String: String]] {
        // [AVAILABLE_TOOLS] is a JSON array of
        // {"type":"function","function":{name,description,parameters}}.
        var schemas: [String] = []
        for t in tools {
            let params = (try? JSONSerialization.jsonObject(
                with: Data(t.parametersJSON.utf8))) ?? [String: Any]()
            let fn: [String: Any] = [
                "type": "function",
                "function": ["name": t.name, "description": t.description,
                             "parameters": params],
            ]
            if let d = try? JSONSerialization.data(withJSONObject: fn),
               let s = String(data: d, encoding: .utf8) {
                schemas.append(s)
            }
        }
        // Match Ollama's `[AVAILABLE_TOOLS] {tools}[/AVAILABLE_TOOLS]` byte
        // layout (space after the open tag) so the model sees the same input
        // it does under Ollama.
        let toolBlock = "[AVAILABLE_TOOLS] [" + schemas.joined(separator: ", ")
            + "][/AVAILABLE_TOOLS]"

        // Un-transform the canonical Hermes turns normalizeToolTurns produced
        // back into Mistral-native text.
        var work: [[String: String]] = []
        for var m in messages {
            let role = m["role"] ?? "user"
            let content = m["content"] ?? ""
            if role == "user",
               let inner = between(content, "<tool_response>", "</tool_response>") {
                let result = stripNormalizerNamePrefix(inner)
                let payload = (try? JSONSerialization.data(
                    withJSONObject: ["content": result]))
                    .flatMap { String(data: $0, encoding: .utf8) }
                    ?? "{\"content\": \"\"}"
                m["content"] = "[TOOL_RESULTS]\(payload)[/TOOL_RESULTS]"
                work.append(m)
                continue
            }
            if role == "assistant", content.contains("<tool_call>") {
                let (calls, rest) = extractHermes(from: content)
                if !calls.isEmpty {
                    let arr = calls.map {
                        "{\"name\": \"\($0.name)\", \"arguments\": \($0.argumentsJSON)}"
                    }.joined(separator: ", ")
                    let native = "[TOOL_CALLS][\(arr)]"
                    m["content"] = rest.isEmpty ? native : rest + native
                }
            }
            work.append(m)
        }

        // Splice the tool block as a prefix to the last GENUINE user turn (not
        // a `[TOOL_RESULTS]` turn), mirroring Mistral's "tools before the last
        // user query" placement.
        let lastUser = work.lastIndex {
            ($0["role"] ?? "user") == "user"
                && !($0["content"] ?? "").hasPrefix("[TOOL_RESULTS]")
        }
        var out: [[String: String]] = []
        for (i, m) in work.enumerated() {
            if i == lastUser {
                out.append(["role": "user",
                            "content": toolBlock + (m["content"] ?? "")])
            } else {
                out.append(m)
            }
        }
        if lastUser == nil {
            out.append(["role": "user", "content": toolBlock])
        }
        return out
    }

    /// Phi-3.5 / Phi-4 native path. The Phi checkpoints were fine-tuned to
    /// receive tool definitions inside the system turn, wrapped in
    /// `<|tool|> … <|/tool|>` as a JSON array of bare
    /// `{name,description,parameters}` objects, and to emit calls as
    /// `<|tool_call|>[{"name":…,"arguments":{…}}]<|/tool_call|>`. The
    /// checkpoint's chat template renders the `<|system|>`/`<|user|>` turns
    /// but (like the other families) drops `tools`, so we bake the
    /// `<|tool|>…<|/tool|>` block into the system message content - the added
    /// tokens re-encode to their special ids - and un-transform the canonical
    /// Hermes history into Phi's native call shape.
    private static func injectPhi(
        into messages: [[String: String]],
        tools: [ServerToolSpec]
    ) -> [[String: String]] {
        // Ollama renders Phi's `<|tool|>` block from the same wrapped
        // `[{"type":"function","function":{name,description,parameters}}]`
        // array it uses everywhere; mirror that exact shape so the model sees
        // identical input to the parity baseline.
        var schemas: [String] = []
        for t in tools {
            let params = (try? JSONSerialization.jsonObject(
                with: Data(t.parametersJSON.utf8))) ?? [String: Any]()
            let fn: [String: Any] = [
                "type": "function",
                "function": ["name": t.name, "description": t.description,
                             "parameters": params],
            ]
            if let d = try? JSONSerialization.data(withJSONObject: fn),
               let s = String(data: d, encoding: .utf8) {
                schemas.append(s)
            }
        }
        let toolDef = "<|tool|>[" + schemas.joined(separator: ", ") + "]<|/tool|>"

        var work: [[String: String]] = []
        for var m in messages {
            let role = m["role"] ?? "user"
            let content = m["content"] ?? ""
            if role == "user",
               let inner = between(content, "<tool_response>", "</tool_response>") {
                // Feed the tool result back as a plain user turn: Phi's chat
                // template renders `<|user|>…<|end|>`, and a `tool` role would
                // collide with the `<|tool|>` definition token.
                m["content"] = stripNormalizerNamePrefix(inner)
                work.append(m)
                continue
            }
            if role == "assistant", content.contains("<tool_call>") {
                let (calls, rest) = extractHermes(from: content)
                if !calls.isEmpty {
                    let arr = calls.map {
                        "{\"name\": \"\($0.name)\", \"arguments\": \($0.argumentsJSON)}"
                    }.joined(separator: ", ")
                    let native = "<|tool_call|>[\(arr)]<|/tool_call|>"
                    m["content"] = rest.isEmpty ? native : rest + native
                }
            }
            work.append(m)
        }

        // Bake the tool definitions into the system turn (create one if none).
        var out: [[String: String]] = []
        if let first = work.first, first["role"] == "system" {
            out.append(["role": "system",
                        "content": (first["content"] ?? "") + toolDef])
            out.append(contentsOf: work.dropFirst())
        } else {
            // Ollama's exact default system text when tools are present.
            out.append(["role": "system",
                        "content": "You are a helpful assistant with some tools." + toolDef])
            out.append(contentsOf: work)
        }
        return out
    }

    /// Generic Hermes/Qwen path - unchanged. Prepend the tool instruction;
    /// if a leading system message exists, append to it so a single system
    /// turn is preserved.
    private static func injectHermes(
        into messages: [[String: String]],
        tools: [ServerToolSpec]
    ) -> [[String: String]] {
        let block = toolSystemPrompt(tools)
        var out = messages
        if let first = out.first, first["role"] == "system" {
            out[0]["content"] = (first["content"] ?? "") + "\n\n" + block
        } else {
            out.insert(["role": "system", "content": block], at: 0)
        }
        return out
    }

    /// Gemma 4 native path. The model was fine-tuned on its own tool
    /// special tokens, so we inject NO foreign instruction (that prompt is
    /// exactly what corrupts Gemma 4 - see docs/NATIVE_TOOL_CALLING_PLAN.md).
    /// Instead we:
    ///  - emit the tool schemas as a `tools` role message that
    ///    `formatGemma4TokenIds` frames with `<|tool>`…`<tool|>` (ids 46/47),
    ///  - un-transform the canonical Hermes turns that `normalizeToolTurns`
    ///    produced for multi-step history back into native shapes so the
    ///    `<|tool_response>` (ids 50/51) framing and native call text apply.
    private static func injectGemma4(
        into messages: [[String: String]],
        tools: [ServerToolSpec]
    ) -> [[String: String]] {
        let schemas = tools.map {
            "{\"name\": \"\($0.name)\", \"description\": \"\(escapeForPrompt($0.description))\", \"parameters\": \($0.parametersJSON)}"
        }.joined(separator: ", ")
        var out: [[String: String]] = [["role": "tools", "content": "[\(schemas)]"]]

        for var m in messages {
            let role = m["role"] ?? "user"
            let content = m["content"] ?? ""
            // `normalizeToolTurns` rewrote tool results to a user turn whose
            // content is exactly `<tool_response>[name=… ]RESULT</tool_response>`.
            if role == "user",
               let inner = between(content, "<tool_response>", "</tool_response>") {
                let result = stripNormalizerNamePrefix(inner)
                out.append(["role": "tool", "content": result])
                continue
            }
            // …and assistant tool calls to `<tool_call>{name,arguments}</tool_call>`
            // lines. Re-render them in Gemma's native `call:NAME{args}` form
            // so the model sees its own prior calls correctly.
            if role == "assistant", content.contains("<tool_call>") {
                let (calls, rest) = extractHermes(from: content)
                if !calls.isEmpty {
                    let native = calls.map { "<|tool_call>call:\($0.name)\($0.argumentsJSON)<tool_call|>" }
                        .joined()
                    m["content"] = rest.isEmpty ? native : rest + "\n" + native
                }
            }
            out.append(m)
        }
        return out
    }

    /// Drop the `name=<tool> ` prefix that `normalizeToolTurns` prepends to
    /// a tool-result body. Anchored with `hasPrefix` so a result whose own
    /// content contains `name=` mid-string is never truncated.
    private static func stripNormalizerNamePrefix(_ s: String) -> String {
        guard s.hasPrefix("name="), let sp = s.firstIndex(of: " ")
        else { return s }
        return String(s[s.index(after: sp)...])
    }

    /// Inner text between the first `open` and the next `close`, or nil.
    private static func between(_ s: String, _ open: String, _ close: String)
        -> String?
    {
        guard let o = s.range(of: open),
              let c = s.range(of: close, range: o.upperBound ..< s.endIndex)
        else { return nil }
        return String(s[o.upperBound ..< c.lowerBound])
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: - Extraction

    private static let pairs: [(open: String, close: String)] = [
        ("<tool_call>", "</tool_call>"),
        ("<|tool_call|>", "<tool_call|>"),
    ]

    public static func extractToolCalls(
        from text: String, format: ToolFormat = .hermes,
        knownToolNames: [String] = [], tools: [ServerToolSpec] = []
    ) -> (calls: [ParsedToolCall], cleanedText: String) {
        var result: (calls: [ParsedToolCall], cleanedText: String)
        switch format {
        case .hermes: result = extractHermes(from: text)
        case .gemma4: result = extractGemma4(from: text)
        case .llama: result = extractLlama(from: text)
        case .qwen: result = extractQwen(from: text)
        case .laguna:
            result = extractXML(from: text, tools: tools, callPattern: lagunaCall, parameterPattern: lagunaArgument)
        case .lfm3, .qwenXML:
            result = extractXML(from: text, tools: tools, callPattern: xmlToolCall, parameterPattern: xmlToolParameter)
        case .glm4MoeLite:
            result = extractXML(from: text, tools: tools, callPattern: glm4MoeLiteCall, parameterPattern: glm4MoeLiteParameter)
        case .mellum:
            let visible = text.drop(while: \.isWhitespace).hasPrefix("<think>")
                ? ReasoningParser.strip(text).visible : text
            result = extractHermes(from: visible, taggedOnly: true)
        case .mistral: result = extractMistral(from: text)
        case .phi: result = extractPhi(from: text)
        case .pythonic: result = extractPythonic(from: text, known: knownToolNames)
        }
        // Robust default: when the native parser found nothing and we know the
        // offered tool names, try the pythonic form (Gemma's official
        // function-calling, and what some agentic fine-tunes emit). Gated on the
        // names so a stray `func(...)` in prose is never a false call.
        if result.calls.isEmpty, !knownToolNames.isEmpty, format != .pythonic, !format.usesToolRole {
            let py = extractPythonic(from: text, known: knownToolNames)
            if !py.calls.isEmpty { result = py }
        }
        // Canonicalize tool-name casing to the offered set (`Multiply` ->
        // `multiply`) so a casing slip is never an "unknown tool".
        if !knownToolNames.isEmpty {
            result.calls = canonicalizeNames(result.calls, known: knownToolNames)
        }
        return result
    }

    /// Extract tool calls only when the request actually offered tools.
    /// The family-aware extractors (esp. `.llama`/`.qwen`) treat a bare
    /// `{"name","arguments"|"parameters"}` object as a native call, so
    /// running them on a no-tools turn would misclassify ordinary JSON
    /// output as a tool call (e.g. an Anthropic `tool_use` block). With no
    /// tools offered there can be no tool calls by definition.
    public static func extractIfToolsOffered(
        from text: String, hasTools: Bool, format: ToolFormat,
        knownToolNames: [String] = [], tools: [ServerToolSpec] = []
    ) -> (calls: [ParsedToolCall], cleanedText: String) {
        guard hasTools else { return ([], text) }
        return extractToolCalls(from: text, format: format, knownToolNames: knownToolNames, tools: tools)
    }

    private static let xmlToolCall = try! NSRegularExpression(
        pattern: #"(?s)<tool_call>\s*<function=([^>\r\n]+)>(.*?)</function>\s*</tool_call>"#)
    private static let xmlToolParameter = try! NSRegularExpression(
        pattern: #"(?s)\s*<parameter=([^>\r\n]+)>\r?\n?(.*?)\r?\n?</parameter>(?=\s*(?:<parameter=|\z))"#)
    private static let glm4MoeLiteCall = try! NSRegularExpression(
        pattern: #"(?s)<tool_call>\s*([^\s<>{}]+)\s*((?:<arg_key>.*?)?)</tool_call>"#)
    private static let glm4MoeLiteParameter = try! NSRegularExpression(
        pattern: #"(?s)\s*<arg_key>([^<>]+)</arg_key>\s*<arg_value>(.*?)</arg_value>(?=\s*(?:<arg_key>|\z))"#)
    private static let jsonToolCall = try! NSRegularExpression(
        pattern: #"(?s)<tool_call>\s*(\{.*?\})\s*</tool_call>"#)

    private static let lagunaCall = try! NSRegularExpression(
        pattern: #"(?s)<tool_call>\s*([\w.-]+)(.*?)</tool_call>"#)
    private static let lagunaArgument = try! NSRegularExpression(
        pattern: #"(?s)\s*<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>"#)

    private static func injectLaguna(
        into messages: [[String: String]], tools: [ServerToolSpec]
    ) -> [[String: String]] {
        let schemas = tools.map { tool in
            let params = (try? JSONSerialization.jsonObject(with: Data(tool.parametersJSON.utf8))) ?? [:]
            let fields = "\"name\": " + lagunaJSON(tool.name) + ", \"description\": " + lagunaJSON(tool.description)
                + ", \"parameters\": " + lagunaJSON(params)
            return "{\"type\": \"function\", \"function\": {" + fields + "}}"
        }.joined(separator: "\n")
        let history = rewriteXMLHistory(messages) { name, args in
            let parameters = args.keys.sorted().compactMap { key -> String? in
                guard let arg = args[key] else { return nil }
                return "<arg_key>\(key)</arg_key>\n<arg_value>\((arg as? String) ?? lagunaJSON(arg))</arg_value>\n"
            }.joined()
            return "<tool_call>\(name)\n\(parameters)</tool_call>"
        }
        return history + [["role": "tools", "content": schemas]]
    }

    private static func lagunaJSON(_ value: Any) -> String {
        if let object = value as? [String: Any] {
            let fields = object.sorted { $0.key < $1.key }.map { lagunaJSON($0.key) + ": " + lagunaJSON($0.value) }
            return "{" + fields.joined(separator: ", ") + "}"
        }
        if let array = value as? [Any] {
            return "[" + array.map(lagunaJSON).joined(separator: ", ") + "]"
        }
        return toolJSON(value) ?? "null"
    }

    private static func injectGlm4MoeLite(
        into messages: [[String: String]], tools: [ServerToolSpec]
    ) -> [[String: String]] {
        let schemas = tools.compactMap { tool -> String? in
            let params = (try? JSONSerialization.jsonObject(with: Data(tool.parametersJSON.utf8))) ?? [:]
            return toolJSON(["type": "function", "function": [
                "name": tool.name, "description": tool.description, "parameters": params,
            ]])
        }
        let block = """

        # Tools

        You may call one or more functions to assist with the user query.

        You are provided with function signatures within <tools></tools> XML tags:
        <tools>
        \(schemas.joined(separator: "\n"))
        </tools>

        For each function call, output the function name and arguments within the following XML format:
        <tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>
        """
        return [["role": "tools", "content": block]] + rewriteXMLHistory(messages) { name, args in
            let parameters = args.keys.sorted().compactMap { key -> String? in
                guard let arg = args[key], let value = (arg as? String) ?? toolJSON(arg) else { return nil }
                return "<arg_key>\(key)</arg_key><arg_value>\(value)</arg_value>"
            }.joined()
            return "<tool_call>\(name)\(parameters)</tool_call>"
        }
    }

    private static func injectLFM3(
        into messages: [[String: String]], tools: [ServerToolSpec], addDirective: Bool
    ) -> [[String: String]] {
        let schemas = tools.compactMap { tool -> String? in
            let params = (try? JSONSerialization.jsonObject(with: Data(tool.parametersJSON.utf8))) ?? [:]
            return toolJSON(["name": tool.name, "description": tool.description, "parameters": params])
        }
        let block = "<tools>\n" + schemas.joined(separator: "\n") + "\n</tools>"
        var out = xmlToolHistory(messages)
        if out.first?["role"] != "system" { out.insert(["role": "system"], at: 0) }
        let system = addDirective ? agenticToolDirective : out[0]["content"] ?? ""
        let trimmed = system.trimmingCharacters(in: .whitespacesAndNewlines)
        out[0]["content"] = trimmed.isEmpty ? block : trimmed + "\n\n" + block
        return out
    }

    private static func xmlToolHistory(_ messages: [[String: String]]) -> [[String: String]] {
        rewriteXMLHistory(messages) { name, args in
            let parameters = args.keys.sorted().compactMap { key -> String? in
                guard let arg = args[key], let value = (arg as? String) ?? toolJSON(arg) else { return nil }
                return "<parameter=\(key)>\n\(value)\n</parameter>\n"
            }.joined()
            return "<tool_call>\n<function=\(name)>\n" + parameters + "</function>\n</tool_call>"
        }
    }

    private static func rewriteXMLHistory(
        _ messages: [[String: String]], render: (String, [String: Any]) -> String
    ) -> [[String: String]] {
        messages.map { message in
            guard let content = message["content"] else { return message }
            var converted = message
            if message["role"] == "user", content.hasPrefix("<tool_response>"),
               content.hasSuffix("</tool_response>") {
                let result = content.dropFirst("<tool_response>".count).dropLast("</tool_response>".count)
                converted["role"] = "tool"
                converted["content"] = stripNormalizerNamePrefix(String(result))
            } else if message["role"] == "assistant" {
                var rendered = ""
                var cursor = content.startIndex
                for match in jsonToolCall.matches(in: content, range: NSRange(content.startIndex..., in: content)) {
                    guard let callRange = Range(match.range, in: content),
                          let jsonRange = Range(match.range(at: 1), in: content),
                          let call = parseCallJSON(String(content[jsonRange])),
                          let args = try? JSONSerialization.jsonObject(with: Data(call.argumentsJSON.utf8)) as? [String: Any]
                    else { continue }
                    rendered += content[cursor ..< callRange.lowerBound]
                    rendered += render(call.name, args)
                    cursor = callRange.upperBound
                }
                converted["content"] = rendered + content[cursor...]
            }
            return converted
        }
    }

    private static func extractXML(
        from text: String, tools: [ServerToolSpec],
        callPattern: NSRegularExpression, parameterPattern: NSRegularExpression
    ) -> (calls: [ParsedToolCall], cleanedText: String) {
        let visible = ReasoningParser.strip(text).visible
        var calls: [ParsedToolCall] = []
        var cleaned = ""
        var cursor = visible.startIndex
        for match in callPattern.matches(in: visible, range: NSRange(visible.startIndex..., in: visible)) {
            guard let range = Range(match.range, in: visible),
                  let nameRange = Range(match.range(at: 1), in: visible),
                  let bodyRange = Range(match.range(at: 2), in: visible) else { continue }
            let name = visible[nameRange].trimmingCharacters(in: .whitespacesAndNewlines)
            let body = String(visible[bodyRange])
            let schema = tools.first { $0.name.caseInsensitiveCompare(name) == .orderedSame }
            guard !name.isEmpty, let args = xmlArguments(body, schema: schema, pattern: parameterPattern),
                  let json = toolJSON(args) else { continue }
            calls.append(ParsedToolCall(name: name, argumentsJSON: json))
            cleaned += visible[cursor ..< range.lowerBound]
            cursor = range.upperBound
        }
        cleaned += visible[cursor...]
        return (calls, cleaned.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    private static func xmlArguments(
        _ body: String, schema: ServerToolSpec?, pattern: NSRegularExpression
    ) -> [String: Any]? {
        let schemaObject = schema.flatMap { try? JSONSerialization.jsonObject(with: Data($0.parametersJSON.utf8)) }
        let properties = (schemaObject as? [String: Any])?["properties"] as? [String: [String: Any]]
        var arguments: [String: Any] = [:]
        var cursor = body.startIndex
        for match in pattern.matches(in: body, range: NSRange(body.startIndex..., in: body)) {
            guard let range = Range(match.range, in: body), range.lowerBound == cursor,
                  let keyRange = Range(match.range(at: 1), in: body),
                  let valueRange = Range(match.range(at: 2), in: body) else { return nil }
            let key = body[keyRange].trimmingCharacters(in: .whitespacesAndNewlines)
            guard !key.isEmpty, arguments[key] == nil else { return nil }
            let value = String(body[valueRange])
            let isString = properties?[key]?["type"] as? String == "string"
            let decoded = isString ? nil : try? JSONSerialization.jsonObject(
                with: Data(value.utf8), options: .fragmentsAllowed)
            arguments[key] = decoded ?? value
            cursor = range.upperBound
        }
        return body[cursor...].allSatisfy(\.isWhitespace) ? arguments : nil
    }

    private static func toolJSON(_ value: Any) -> String? {
        (try? JSONSerialization.data(withJSONObject: value, options: [.fragmentsAllowed, .sortedKeys, .withoutEscapingSlashes]))
            .map { String(decoding: $0, as: UTF8.self) }
    }

    /// Qwen 2.5/3 parser: the Hermes extractor, plus a leading-junk-tolerant
    /// bare-JSON fallback (the model sometimes emits a stray prefix like
    /// `>{…}` or partial `<tool_call` markers before the object). Scoped to
    /// `.qwen` so the validated Hermes/Gemma paths are unaffected.
    static func extractQwen(from text: String)
        -> (calls: [ParsedToolCall], cleanedText: String)
    {
        let h = extractHermes(from: text)
        if !h.calls.isEmpty { return h }
        // Scan every balanced object; collect ALL with `name` +
        // `arguments`, ignoring leading prose/markers. Collecting all (not
        // the first) keeps multi-tool responses intact, matching Hermes.
        var calls: [ParsedToolCall] = []
        var scan = Substring(text)
        while let (json, end) = firstJSONObject(in: scan), !json.isEmpty {
            if json.contains("\"arguments\""), let c = parseCallJSON(json),
               !c.name.isEmpty {
                calls.append(c)
            }
            scan = scan[end...]
        }
        return calls.isEmpty ? h : (calls, "")
    }

    /// Llama 3.x native parser. The model emits a bare
    /// `{"name": …, "parameters": …}` object (Llama uses `parameters`, not
    /// `arguments`; `<|python_tag|>` may prefix it for the code env). Falls
    /// back to the Hermes sentinel because the small 1B checkpoint
    /// sometimes emits `<tool_call>…</tool_call>` instead.
    /// Interprets a JSON object as a tool CALL - a string `name` plus actual
    /// `parameters`/`arguments` values - and rejects an echoed tool SCHEMA
    /// (which carries a `description`, the `type:"function"` wrapper, or a
    /// JSON-schema args body like `{"type":"object","properties":…}`).
    private static func callObject(_ obj: [String: Any]) -> ParsedToolCall? {
        guard let name = obj["name"] as? String, !name.isEmpty,
              (obj["type"] as? String) != "function",
              obj["description"] == nil,
              let argsAny = obj["parameters"] ?? obj["arguments"] else { return nil }
        if let argsObj = argsAny as? [String: Any],
           (argsObj["type"] as? String) == "object", argsObj["properties"] != nil {
            return nil   // an echoed schema body, not a concrete call
        }
        let argsString: String
        if let s = argsAny as? String {
            argsString = s
        } else if let d = try? JSONSerialization.data(withJSONObject: argsAny, options: .withoutEscapingSlashes) {
            argsString = String(data: d, encoding: .utf8) ?? "{}"
        } else {
            argsString = "{}"
        }
        return ParsedToolCall(name: name, argumentsJSON: argsString)
    }

    static func extractLlama(from text: String)
        -> (calls: [ParsedToolCall], cleanedText: String)
    {
        var cleaned = text
        if let r = cleaned.range(of: "<|python_tag|>") {
            cleaned.removeSubrange(cleaned.startIndex ..< r.upperBound)
        }
        // Strip ```json / ``` fences the 1B model loves to add.
        cleaned = cleaned.replacingOccurrences(of: "```json", with: "")
            .replacingOccurrences(of: "```", with: "")

        // Collect EVERY balanced object that is a call: a string `name` +
        // `parameters`/`arguments`, and NOT an echoed schema (those carry a
        // top-level `type:"function"` or a nested `function`). Collecting
        // all (not the first) keeps multi-tool responses intact, matching
        // the Hermes path.
        var calls: [ParsedToolCall] = []
        var scan = Substring(cleaned)
        while let (json, end) = firstJSONObject(in: scan), !json.isEmpty {
            if let data = json.data(using: .utf8),
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                // A call can be the object itself, or nested under `function`
                // (OpenAI-style `{"function":{"name":…,"parameters":…}}`).
                if let call = callObject(obj)
                    ?? (obj["function"] as? [String: Any]).flatMap(callObject) {
                    calls.append(call)
                }
            }
            scan = scan[end...]
        }
        if !calls.isEmpty { return (calls, "") }
        // 1B fallback: it sometimes emits the Hermes sentinel anyway.
        return extractHermes(from: text)
    }

    /// Mistral native parser. The model emits `[TOOL_CALLS]` followed by a
    /// JSON array of `{"name":…,"arguments":{…}}` objects. Tolerant of a
    /// quantized model that drops the marker and emits a bare call array, and
    /// falls back to the Hermes sentinel.
    static func extractMistral(from text: String)
        -> (calls: [ParsedToolCall], cleanedText: String)
    {
        if let r = text.range(of: "[TOOL_CALLS]") {
            let calls = parseCallArray(text[r.upperBound...])
            if !calls.isEmpty {
                let cleaned = String(text[..<r.lowerBound])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                return (calls, cleaned)
            }
        }
        let bare = parseCallArray(Substring(text))
        if !bare.isEmpty { return (bare, "") }
        return extractHermes(from: text)
    }

    /// Phi-3.5 / Phi-4 native parser. The model wraps calls in
    /// `<|tool_call|> … <|/tool_call|>` around a JSON array of
    /// `{"name":…,"arguments":{…}}` objects (some builds prefix `functools`
    /// or drop the wrapper). Falls back to a bare call array, then Hermes.
    static func extractPhi(from text: String)
        -> (calls: [ParsedToolCall], cleanedText: String)
    {
        if let r = text.range(of: "<|tool_call|>") {
            let after = text[r.upperBound...]
            // Body runs to the close marker if present, else to end.
            let bodyEnd = after.range(of: "<|/tool_call|>")
            let body = after[after.startIndex ..< (bodyEnd?.lowerBound ?? after.endIndex)]
            let calls = parseCallArray(body)
            if !calls.isEmpty {
                var cleaned = String(text[..<r.lowerBound])
                if let e = bodyEnd { cleaned += String(after[e.upperBound...]) }
                return (calls, cleaned.trimmingCharacters(in: .whitespacesAndNewlines))
            }
        }
        let bare = parseCallArray(Substring(text))
        if !bare.isEmpty { return (bare, "") }
        return extractHermes(from: text)
    }

    /// Parse the first balanced JSON array of `{"name":…,"arguments":…}` call
    /// objects in `s` (shared by the Mistral `[TOOL_CALLS]` and Phi
    /// `<|tool_call|>` parsers). Tolerant of leading prose; accepts
    /// `parameters` as an alias for `arguments`. Falls back to a single bare
    /// call object when there is no array.
    private static func parseCallArray(_ s: Substring) -> [ParsedToolCall] {
        guard let start = s.firstIndex(of: "[") else {
            if let (json, _) = firstJSONObject(in: s),
               json.contains("\"arguments\""), let c = parseCallJSON(json) {
                return [c]
            }
            return []
        }
        // Find the balanced `]` that closes the array (string-literal aware).
        var depth = 0, inStr = false, esc = false
        var i = start
        var end: Substring.Index?
        while i < s.endIndex {
            let ch = s[i]
            if inStr {
                if esc { esc = false }
                else if ch == "\\" { esc = true }
                else if ch == "\"" { inStr = false }
            } else if ch == "\"" { inStr = true }
            else if ch == "[" { depth += 1 }
            else if ch == "]" {
                depth -= 1
                if depth == 0 { end = s.index(after: i); break }
            }
            i = s.index(after: i)
        }
        guard let e = end,
              let data = String(s[start ..< e]).data(using: .utf8),
              let arr = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]]
        else { return [] }
        var calls: [ParsedToolCall] = []
        for obj in arr {
            guard let name = obj["name"] as? String, !name.isEmpty else { continue }
            let argsAny = obj["arguments"] ?? obj["parameters"]
            let argsString: String
            if let str = argsAny as? String {
                argsString = str
            } else if let a = argsAny,
                      let d = try? JSONSerialization.data(withJSONObject: a, options: .withoutEscapingSlashes) {
                argsString = String(data: d, encoding: .utf8) ?? "{}"
            } else {
                argsString = "{}"
            }
            calls.append(ParsedToolCall(name: name, argumentsJSON: argsString))
        }
        return calls
    }

    /// Gemma 4 native parser. Implements the grammar pinned by the
    /// checkpoint's `response_schema`: iterate `<|tool_call> … <tool_call|>`,
    /// each body is `call:NAME{json-args}`; a leading
    /// `<|channel>thought\n…<channel|>` (or `<|think|>…`) segment is reasoning
    /// and is stripped from user-visible content. Tolerant of a missing
    /// `call:` prefix or close sentinel (small models drop both).
    static func extractGemma4(from text: String)
        -> (calls: [ParsedToolCall], cleanedText: String)
    {
        // Strip reasoning channels from visible output (shared with the
        // non-tool response path via ReasoningParser).
        var cleaned = ReasoningParser.stripGemmaChannels(text).visible
        // Some Gemma fine-tunes emit a special-token quote `<|"|>` inside arg
        // blobs (e.g. `{city:<|"|>Tokyo<|"|>}`); normalize it to a real quote so
        // the arg JSON parses.
        cleaned = cleaned.replacingOccurrences(of: "<|\"|>", with: "\"")

        var calls: [ParsedToolCall] = []
        while let s = cleaned.range(of: "<|tool_call>") {
            let after = cleaned[s.upperBound...]
            // Body runs to the close sentinel if present, else to end.
            let bodyEnd = after.range(of: "<tool_call|>")
            let body = String(after[after.startIndex ..< (bodyEnd?.lowerBound ?? after.endIndex)])
            if let call = parseGemma4Call(body) { calls.append(call) }
            let removeEnd = bodyEnd?.upperBound ?? cleaned.endIndex
            cleaned.removeSubrange(s.lowerBound ..< removeEnd)
        }

        // Fallback: a bare `call:NAME{…}` with no sentinels.
        if calls.isEmpty,
           let r = cleaned.range(of: "call:"),
           let call = parseGemma4Call(String(cleaned[r.lowerBound...])) {
            calls.append(call)
            cleaned = String(cleaned[..<r.lowerBound])
        }

        return (calls, cleaned.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    /// Parse one Gemma 4 call body: optional `call:` prefix, a `\w+` name,
    /// then the first balanced JSON object (the arguments).
    private static func parseGemma4Call(_ raw: String) -> ParsedToolCall? {
        var s = Substring(raw.trimmingCharacters(in: .whitespacesAndNewlines))
        if s.hasPrefix("call:") { s = s.dropFirst(5) }
        s = Substring(s.trimmingCharacters(in: .whitespacesAndNewlines))
        // Name: a quoted string, or leading word chars. The 2B model is
        // sloppy and emits all of: `add{…}`, `"add": {…}`,
        // `"multiply", "parameters": {…}` - so read the name, then take the
        // FIRST balanced object anywhere after it as the arguments
        // (Ollama's `gemma4-tool-call` parser is similarly tolerant).
        let name: String
        if let q = s.first, q == "\"" || q == "'" {
            let body = s.dropFirst()
            guard let end = body.firstIndex(of: q) else { return nil }
            name = String(body[body.startIndex ..< end])
        } else {
            name = String(s.prefix { $0.isLetter || $0.isNumber || $0 == "_" })
        }
        guard !name.isEmpty else { return nil }
        let rest = s
        var argsString = "{}"
        if let (blob, _) = firstJSONObject(in: rest) {
            // Gemma 4's `x-parser: gemma4-tool-call` arg blob is NOT strict
            // JSON: keys are often bare (`{a:12, "b":30}`) and literals may
            // be Python-style. Normalize to JSON so the OpenAI/Ollama
            // shapers (which JSON-decode it) get real values, not `{}`.
            let json = normalizeGemma4Args(blob)
            if let d = json.data(using: .utf8),
               (try? JSONSerialization.jsonObject(with: d)) != nil {
                argsString = json
            }
        }
        return ParsedToolCall(name: name, argumentsJSON: argsString)
    }

    /// Convert Gemma 4's relaxed arg syntax to strict JSON: quote bare
    /// object keys, convert single-quoted strings to double-quoted, and map
    /// Python `True`/`False`/`None` to JSON. String-aware so quotes/braces
    /// inside string values are never rewritten.
    static func normalizeGemma4Args(_ blob: String) -> String {
        var out = ""
        let chars = Array(blob)
        var i = 0
        var inStr = false
        var delim: Character = "\""
        func skipWS(_ j: Int) -> Int {
            var k = j
            while k < chars.count, chars[k] == " " || chars[k] == "\n"
                || chars[k] == "\t" { k += 1 }
            return k
        }
        while i < chars.count {
            let c = chars[i]
            if inStr {
                if c == "\\", i + 1 < chars.count {
                    out.append(c); out.append(chars[i + 1]); i += 2; continue
                }
                if c == delim { out.append("\""); inStr = false; i += 1; continue }
                if c == "\"" { out.append("\\\"") } else { out.append(c) }
                i += 1
                continue
            }
            if c == "\"" || c == "'" {
                delim = c; inStr = true; out.append("\""); i += 1; continue
            }
            if c.isLetter || c == "_" {
                var j = i
                while j < chars.count,
                      chars[j].isLetter || chars[j].isNumber || chars[j] == "_" {
                    j += 1
                }
                let word = String(chars[i ..< j])
                let next = skipWS(j)
                if next < chars.count, chars[next] == ":" {
                    out += "\"\(word)\""              // bare object key
                } else {
                    switch word {
                    case "True", "true": out += "true"
                    case "False", "false": out += "false"
                    case "None", "null": out += "null"
                    default: out += "\"\(word)\""    // bare string value
                    }
                }
                i = j
                continue
            }
            out.append(c)
            i += 1
        }
        return out
    }

    static func extractHermes(from text: String, taggedOnly: Bool = false)
        -> (calls: [ParsedToolCall], cleanedText: String)
    {
        var calls: [ParsedToolCall] = []
        var cleaned = text

        // For each opening sentinel, extract the first balanced JSON object
        // after it - tolerating a missing close tag, surrounding backticks,
        // and trailing punctuation (small models routinely do all three).
        for (open, close) in taggedOnly ? Array(pairs.prefix(1)) : pairs {
            while let s = cleaned.range(of: open) {
                let after = cleaned[s.upperBound...]
                guard let (json, jsonEnd) = Self.firstJSONObject(in: after) else {
                    // No JSON after the marker - drop the bare marker so it
                    // doesn't leak into user-visible content.
                    cleaned.removeSubrange(s.lowerBound ..< s.upperBound)
                    continue
                }
                if let c = parseCallJSON(json) { calls.append(c) }
                // Remove from the open marker through the JSON end, plus an
                // optional matching close tag / trailing junk on that span.
                var removeEnd = jsonEnd
                let tail = cleaned[jsonEnd...]
                if let cr = tail.range(of: close),
                   cr.lowerBound == tail.startIndex
                       || tail[tail.startIndex ..< cr.lowerBound]
                           .allSatisfy({ " `;\n\t".contains($0) })
                {
                    removeEnd = cr.upperBound
                }
                cleaned.removeSubrange(s.lowerBound ..< removeEnd)
            }
        }

        if !taggedOnly, calls.isEmpty {
            // Fenced ```json block whose object has BOTH `name` and
            // `arguments`. Requiring `arguments` avoids mistaking an echoed
            // tool *schema* (which has `parameters`/`properties`, not
            // `arguments`) for an actual call.
            if let f = cleaned.range(of: "```"),
               let e = cleaned.range(of: "```", range: f.upperBound ..< cleaned.endIndex)
            {
                var body = String(cleaned[f.upperBound ..< e.lowerBound])
                if body.hasPrefix("json") { body.removeFirst(4) }
                body = body.trimmingCharacters(in: .whitespacesAndNewlines)
                if body.contains("\"arguments\""), let c = parseCallJSON(body) {
                    calls.append(c)
                    cleaned.removeSubrange(f.lowerBound ..< e.upperBound)
                }
            }
        }

        if !taggedOnly, calls.isEmpty {
            // Bare JSON object with name + arguments (no sentinel).
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.hasPrefix("{"), trimmed.contains("\"arguments\""),
               let c = parseCallJSON(trimmed), !c.name.isEmpty {
                calls.append(c)
                cleaned = ""
            }
        }

        return (calls, cleaned.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    /// Find the first balanced `{...}` JSON object in `s` (string-literal
    /// aware so braces inside quotes don't miscount). Returns the object
    /// substring and the index just past its closing brace.
    private static func firstJSONObject(in s: Substring)
        -> (json: String, end: Substring.Index)?
    {
        guard let start = s.firstIndex(of: "{") else { return nil }
        var depth = 0
        var inStr = false
        var esc = false
        var i = start
        while i < s.endIndex {
            let ch = s[i]
            if inStr {
                if esc { esc = false }
                else if ch == "\\" { esc = true }
                else if ch == "\"" { inStr = false }
            } else {
                if ch == "\"" { inStr = true }
                else if ch == "{" { depth += 1 }
                else if ch == "}" {
                    depth -= 1
                    if depth == 0 {
                        let end = s.index(after: i)
                        return (String(s[start ..< end]), end)
                    }
                }
            }
            i = s.index(after: i)
        }
        return nil
    }

    private static func parseCallJSON(_ json: String) -> ParsedToolCall? {
        guard let data = json.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let name = obj["name"] as? String, !name.isEmpty
        else { return nil }

        let argsString: String
        // Accept `parameters` as an alias for `arguments` (Llama/Hermes mixed
        // emitters use either) so a `{name, parameters}` object is not dropped.
        if let a = obj["arguments"] ?? obj["parameters"] {
            if let s = a as? String {
                argsString = s
            } else if let d = try? JSONSerialization.data(withJSONObject: a, options: .withoutEscapingSlashes) {
                argsString = String(data: d, encoding: .utf8) ?? "{}"
            } else {
                argsString = "{}"
            }
        } else {
            argsString = "{}"
        }
        return ParsedToolCall(name: name, argumentsJSON: argsString)
    }

    // MARK: - Pythonic parser + cross-format normalization

    /// Canonicalize parsed tool-name casing to the offered set: `Multiply` ->
    /// `multiply`. Names that already match exactly, or have no case-insensitive
    /// match, are left untouched.
    static func canonicalizeNames(_ calls: [ParsedToolCall], known: [String])
        -> [ParsedToolCall]
    {
        guard !known.isEmpty else { return calls }
        let exact = Set(known)
        var lower: [String: String] = [:]
        for k in known where lower[k.lowercased()] == nil { lower[k.lowercased()] = k }
        return calls.map { c in
            if exact.contains(c.name) { return c }
            if let canon = recoverKnownName(c.name, lower), canon != c.name {
                return ParsedToolCall(name: canon, argumentsJSON: c.argumentsJSON)
            }
            return c
        }
    }

    /// Resolve a parsed tool name to an OFFERED tool, tolerating casing and the
    /// namespaced/mangled names some fine-tunes emit: `Multiply`,
    /// `tools.get_weather`, and the arg-baked `tools__get_weather__city__Paris`
    /// / `tools__add__a__b__10__10` form. Gated on `knownLower` so only an
    /// offered tool is ever returned (never a hallucinated name).
    private static func recoverKnownName(_ raw: String, _ knownLower: [String: String])
        -> String?
    {
        if let c = knownLower[raw.lowercased()] { return c }          // exact / case-only
        var s = raw
        for p in ["tools__", "tools.", "functions__", "functions.",
                  "tool_calls__", "tool__", "tool."] {
            if s.lowercased().hasPrefix(p) { s = String(s.dropFirst(p.count)); break }
        }
        if let c = knownLower[s.lowercased()] { return c }
        // Separator-insensitive: `WriteFile` / `write-file` -> `write_file`.
        // Squash `_`/`-` out of both sides so a CamelCase or kebab-case slip
        // still resolves to the offered snake_case name. Only a UNIQUE hit
        // resolves: if two offered tools squash identically the match is
        // ambiguous, and guessing (e.g. alphabetically) would silently
        // dispatch the wrong tool - fall through instead.
        let squashed = squash(s)
        let squashHits = knownLower.values.filter { squash($0) == squashed }
        if squashHits.count == 1 { return squashHits[0] }
        // Split on the `__`/`.` separators the manglers use; a single `_` inside
        // a real tool name (e.g. get_weather) is preserved. Return the first
        // segment that is itself an offered tool.
        let segments = s.components(separatedBy: "__")
            .flatMap { $0.components(separatedBy: ".") }
        for seg in segments where !seg.isEmpty {
            if let c = knownLower[seg.lowercased()] { return c }
        }
        // Last resort: models fine-tuned on the widely-published Claude Code tool
        // vocabulary emit `Read`/`Edit`/`Bash` for what this harness offers as
        // `read_file`/`edit_file`/`bash`. Those are different WORDS, not casing or
        // separator slips, so none of the rules above can bridge them and the agent
        // died on its first tool call with "unknown tool 'Read'". Still gated on
        // `knownLower`, so an alias only resolves to a tool actually on offer.
        if let target = agentToolAliases[s.lowercased()],
           let c = knownLower[target] {
            return c
        }
        return nil
    }

    /// Claude-Code-style tool names -> this harness's equivalents. Lowercased keys;
    /// every VALUE must be a real registered tool name, or the entry is dead weight
    /// that silently never fires. `AliasTargetsAreRealToolsTests` pins that against
    /// the actual `ToolRegistry`, so renaming a tool fails the build rather than
    /// quietly rotting this table.
    ///
    /// Deliberately a small, closed set of well-known synonyms - not fuzzy matching.
    /// The guarantee that an unknown name resolves correctly comes from the
    /// grammar-constrained re-pick in `AgentLoop`, not from guessing here.
    static let agentToolAliases: [String: String] = [
        "read": "read_file",
        "readfile": "read_file",
        "write": "write_file",
        "edit": "edit_file",
        "multiedit": "multi_edit",
        "str_replace_editor": "edit_file",
        "str_replace_based_edit_tool": "edit_file",
        "ls": "list_dir",
        "listdir": "list_dir",
        "task": "dispatch_agent",
        "agent": "dispatch_agent",
        "webfetch": "web_fetch",
        "fetch": "web_fetch",
        "websearch": "web_search",
        "search": "web_search",
        "question": "ask_user",
        "askuserquestion": "ask_user",
        "ask": "ask_user",
        "exitplanmode": "request_execute",
        "plan_exit": "request_execute",
        "exitplan": "request_execute",
        "approve_plan": "request_execute",
        "start_implementing": "request_execute",
        "shell": "bash",
        "run_command": "bash",
        "terminal": "bash",
    ]

    private static func squash(_ s: String) -> String {
        s.lowercased().filter { $0 != "_" && $0 != "-" }
    }

    /// Pythonic tool-call parser. Recognizes `name(arg=val, ...)`,
    /// `tools.name(arg=val)`, fenced ```tool_code / ```python blocks, and
    /// `[f(...), g(...)]` lists (Gemma 3/4's official function-calling form, and
    /// what some agentic fine-tunes emit). Emits a call ONLY when the
    /// dotted-tail identifier is in `known` (the offered tools), so arbitrary
    /// `func(...)` in prose/code is never a false positive. Python kwargs map to
    /// a JSON object; positional args (no `=`) are skipped.
    static func extractPythonic(from text: String, known: [String])
        -> (calls: [ParsedToolCall], cleanedText: String)
    {
        guard !known.isEmpty else { return ([], text) }
        let knownLower = Set(known.map { $0.lowercased() })
        var body = ReasoningParser.stripGemmaChannels(text).visible
        for fence in ["```tool_code", "```python", "```json", "```"] {
            body = body.replacingOccurrences(of: fence, with: " ")
        }
        let chars = Array(body)
        let n = chars.count
        func isIdentStart(_ c: Character) -> Bool { c.isLetter || c == "_" }
        func isIdent(_ c: Character) -> Bool {
            c.isLetter || c.isNumber || c == "_" || c == "."
        }
        var calls: [ParsedToolCall] = []
        var i = 0
        while i < n {
            guard isIdentStart(chars[i]) else { i += 1; continue }
            var j = i
            while j < n && isIdent(chars[j]) { j += 1 }
            var k = j
            while k < n && chars[k] == " " { k += 1 }
            guard k < n && chars[k] == "(" else { i = j; continue }
            let raw = String(chars[i ..< j])
            let name = raw.split(separator: ".").last.map(String.init) ?? raw
            guard knownLower.contains(name.lowercased()) else { i = j; continue }
            guard let (inner, end) = balancedParen(chars, k) else { i = j; continue }
            calls.append(ParsedToolCall(name: name, argumentsJSON: pyKwargsToJSON(inner)))
            i = end
        }
        return (calls, calls.isEmpty ? text : "")
    }

    /// From `chars[open] == "("`, return the text between the parens and the
    /// index just past the matching `)`, string-literal aware. nil if unbalanced.
    private static func balancedParen(_ chars: [Character], _ open: Int)
        -> (inner: String, end: Int)?
    {
        var depth = 0
        var inStr = false
        var q: Character = "\""
        var esc = false
        var i = open
        let start = open + 1
        while i < chars.count {
            let c = chars[i]
            if inStr {
                if esc { esc = false } else if c == "\\" { esc = true }
                else if c == q { inStr = false }
            } else {
                if c == "\"" || c == "'" { inStr = true; q = c }
                else if c == "(" { depth += 1 }
                else if c == ")" {
                    depth -= 1
                    if depth == 0 { return (String(chars[start ..< i]), i + 1) }
                }
            }
            i += 1
        }
        return nil
    }

    /// `key=val, key2=val2` (Python kwargs) -> JSON object. Positional args
    /// (no top-level `=`) are skipped. Bracket/string aware.
    private static func pyKwargsToJSON(_ s: String) -> String {
        var pairs: [String] = []
        for part in splitTopLevel(s, on: ",") {
            let p = part.trimmingCharacters(in: .whitespacesAndNewlines)
            if p.isEmpty { continue }
            guard let (key, val) = splitKV(p), !key.isEmpty else { continue }
            pairs.append("\(jsonStringLiteral(key)): \(pyValueToJSON(val))")
        }
        return "{" + pairs.joined(separator: ", ") + "}"
    }

    /// Split on `sep` at bracket-depth 0, outside string literals.
    private static func splitTopLevel(_ s: String, on sep: Character) -> [String] {
        var out: [String] = []
        var cur = ""
        var depth = 0
        var inStr = false
        var q: Character = "\""
        var esc = false
        for c in s {
            if inStr {
                cur.append(c)
                if esc { esc = false } else if c == "\\" { esc = true }
                else if c == q { inStr = false }
                continue
            }
            switch c {
            case "\"", "'": inStr = true; q = c; cur.append(c)
            case "(", "[", "{": depth += 1; cur.append(c)
            case ")", "]", "}": depth -= 1; cur.append(c)
            case sep where depth == 0: out.append(cur); cur = ""
            default: cur.append(c)
            }
        }
        if !cur.trimmingCharacters(in: .whitespaces).isEmpty { out.append(cur) }
        return out
    }

    /// Split `key=value` on the first top-level `=` (not `==`/`!=`/`<=`/`>=`).
    private static func splitKV(_ p: String) -> (key: String, value: String)? {
        let chars = Array(p)
        var depth = 0
        var inStr = false
        var q: Character = "\""
        var esc = false
        var i = 0
        while i < chars.count {
            let c = chars[i]
            if inStr {
                if esc { esc = false } else if c == "\\" { esc = true }
                else if c == q { inStr = false }
            } else {
                if c == "\"" || c == "'" { inStr = true; q = c }
                else if c == "(" || c == "[" || c == "{" { depth += 1 }
                else if c == ")" || c == "]" || c == "}" { depth -= 1 }
                else if c == "=" && depth == 0 {
                    let prev = i > 0 ? chars[i - 1] : " "
                    let next = i + 1 < chars.count ? chars[i + 1] : " "
                    if prev != "=" && prev != "!" && prev != "<" && prev != ">" && next != "=" {
                        return (String(chars[0 ..< i]).trimmingCharacters(in: .whitespaces),
                                String(chars[(i + 1)...]).trimmingCharacters(in: .whitespaces))
                    }
                }
            }
            i += 1
        }
        return nil
    }

    /// A single Python value -> JSON: quoted string, int/float, True/False/None,
    /// best-effort list/dict, else a JSON string.
    private static func pyValueToJSON(_ v0: String) -> String {
        let v = v0.trimmingCharacters(in: .whitespacesAndNewlines)
        if v.isEmpty { return "\"\"" }
        if v.count >= 2, let f = v.first, let l = v.last,
           (f == "\"" && l == "\"") || (f == "'" && l == "'") {
            return jsonStringLiteral(String(v.dropFirst().dropLast()))
        }
        switch v {
        case "True", "true": return "true"
        case "False", "false": return "false"
        case "None", "null": return "null"
        default: break
        }
        if Int(v) != nil || Double(v) != nil { return v }
        if v.hasPrefix("[") || v.hasPrefix("{") {
            let norm = normalizeGemma4Args(v)
            if let d = norm.data(using: .utf8),
               (try? JSONSerialization.jsonObject(with: d)) != nil {
                return norm
            }
        }
        return jsonStringLiteral(v)
    }

    /// Encode a string as a JSON string literal (with surrounding quotes).
    private static func jsonStringLiteral(_ s: String) -> String {
        if let d = try? JSONSerialization.data(withJSONObject: [s], options: .withoutEscapingSlashes),
           let arr = String(data: d, encoding: .utf8) {
            return String(arr.dropFirst().dropLast())   // strip the [ ] of the array
        }
        return "\"\""
    }

    // MARK: - Response shaping

    /// OpenAI `message.tool_calls` array (arguments as a JSON string).
    public static func openAIToolCalls(_ calls: [ParsedToolCall]) -> [[String: Any]] {
        calls.enumerated().map { i, c in
            [
                "id": "call_\(randomId())\(i)",
                "type": "function",
                "function": ["name": c.name, "arguments": c.argumentsJSON],
            ]
        }
    }

    /// Ollama `message.tool_calls` array (arguments as a decoded object).
    public static func ollamaToolCalls(_ calls: [ParsedToolCall]) -> [[String: Any]] {
        calls.map { c in
            let argsObj = (try? JSONSerialization.jsonObject(
                with: Data(c.argumentsJSON.utf8))) ?? [String: Any]()
            return ["function": ["name": c.name, "arguments": argsObj]]
        }
    }

    private static func randomId() -> String {
        String(UUID().uuidString.prefix(8)).lowercased()
    }

    private static func escapeForPrompt(_ s: String) -> String {
        s.replacingOccurrences(of: "\"", with: "'")
            .replacingOccurrences(of: "\n", with: " ")
    }
}
