import Foundation

extension KrillTokenizer {
    public static func lagunaPrompt(
        messages: [[String: String]], enableThinking: Bool,
        addGenerationPrompt: Bool = true
    ) -> String {
        let system = messages.first?["role"] == "system"
            ? (messages[0]["content"] ?? "")
            : "You are a helpful, conversationally-fluent assistant made by Poolside. You are here to be helpful to users through natural language conversations."
        let tools = messages.last { $0["role"] == "tools" }?["content"] ?? ""
        var prompt = "〈|EOS|〉"
        if !system.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !tools.isEmpty {
            prompt += "<system>\n"
            if let end = system.lastIndex(where: { !$0.isWhitespace }) {
                prompt += "\n" + system[...end]
            }
            if !tools.isEmpty {
                prompt += "\n\n### Tools\n\n"
                    + "You may call functions to assist with the user query.\n"
                    + "All available function signatures are listed below:\n"
                    + "<available_tools>\n" + tools + "\n</available_tools>\n\n"
                if enableThinking {
                    prompt += "Wrap your thinking in '<think>', '</think>' tags, followed by a function call. "
                }
                prompt += "For each function call, return an unescaped XML-like object with function name and arguments within '<tool_call>' and '</tool_call>' tags, like here:\n"
                if enableThinking { prompt += "<think> your thoughts here </think>\n" }
                prompt += "<tool_call>function-name\n<arg_key>argument-key</arg_key>\n"
                    + "<arg_value>value-of-argument-key</arg_value>\n</tool_call>"
            }
            prompt += "\n</system>\n"
        }

        for (index, message) in messages.enumerated() {
            var content = message["content"] ?? ""
            switch message["role"] {
            case "user":
                prompt += "<user>\n" + content + "\n</user>\n"
            case "system" where index != 0:
                prompt += "<system>\n" + content + "\n</system>\n"
            case "tool":
                prompt += "<tool_response>\n" + content + "\n</tool_response>\n"
            case "assistant":
                var reasoning = message["reasoning"] ?? message["reasoning_content"] ?? ""
                let parts = content.components(separatedBy: "</think>")
                if parts.count > 1 {
                    if reasoning.isEmpty {
                        let extracted = parts[0].components(separatedBy: "<think>").last ?? ""
                        reasoning = extracted.trimmingCharacters(in: CharacterSet(charactersIn: "\n"))
                    }
                    content = parts.last ?? ""
                }
                content = content.trimmingCharacters(in: .whitespacesAndNewlines)
                prompt += "<assistant>\n"
                if reasoning.isEmpty {
                    prompt += "</think>\n"
                } else {
                    prompt += "<think>\n" + reasoning.trimmingCharacters(in: .whitespacesAndNewlines) + "\n</think>\n"
                }
                if !content.isEmpty { prompt += content + "\n" }
                prompt += "</assistant>\n"
            default:
                break
            }
        }
        if addGenerationPrompt {
            prompt += "<assistant>\n" + (enableThinking ? "<think>" : "</think>")
        }
        return prompt
    }
}
