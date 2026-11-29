import XCTest
@testable import KrillTokenizer

final class LagunaTemplateTests: XCTestCase {
    func testGenerationPromptMatchesBothReasoningModes() {
        let messages = [
            ["role": "system", "content": "  Help.  "],
            ["role": "user", "content": " Check. "],
        ]
        let prefix = """
        〈|EOS|〉<system>

          Help.
        </system>
        <user>
         Check.\(" ")
        </user>
        <assistant>

        """
        XCTAssertEqual(KrillTokenizer.lagunaPrompt(messages: messages, enableThinking: true), prefix + "<think>")
        XCTAssertEqual(KrillTokenizer.lagunaPrompt(messages: messages, enableThinking: false), prefix + "</think>")
        XCTAssertTrue(KrillTokenizer.lagunaPrompt(messages: [], enableThinking: false).contains("made by Poolside"))
    }

    func testRendersToolHeaderAndHistoryWithReasoning() {
        let schema = #"{"type":"function","function":{"name":"inspect"}}"#
        let call = "<tool_call>inspect\n<arg_key>id</arg_key>\n<arg_value>123</arg_value>\n</tool_call>"
        let messages = [
            ["role": "system", "content": ""],
            ["role": "user", "content": "Check."],
            ["role": "assistant", "content": "<think>Reason.</think>\n" + call],
            ["role": "tool", "content": "Found it."],
            ["role": "system", "content": "One more instruction."],
            ["role": "tools", "content": schema],
        ]
        let rendered = KrillTokenizer.lagunaPrompt(messages: messages, enableThinking: true)
        let expected = """
        〈|EOS|〉<system>


        ### Tools

        You may call functions to assist with the user query.
        All available function signatures are listed below:
        <available_tools>
        \(schema)
        </available_tools>

        Wrap your thinking in '<think>', '</think>' tags, followed by a function call. For each function call, return an unescaped XML-like object with function name and arguments within '<tool_call>' and '</tool_call>' tags, like here:
        <think> your thoughts here </think>
        <tool_call>function-name
        <arg_key>argument-key</arg_key>
        <arg_value>value-of-argument-key</arg_value>
        </tool_call>
        </system>
        <user>
        Check.
        </user>
        <assistant>
        <think>
        Reason.
        </think>
        \(call)
        </assistant>
        <tool_response>
        Found it.
        </tool_response>
        <system>
        One more instruction.
        </system>
        <assistant>
        <think>
        """
        XCTAssertEqual(rendered, expected)
        let disabled = KrillTokenizer.lagunaPrompt(messages: messages, enableThinking: false, addGenerationPrompt: false)
        XCTAssertFalse(disabled.contains("Wrap your thinking"))
        XCTAssertTrue(disabled.contains("<think>\nReason.\n</think>\n"))
        XCTAssertTrue(disabled.hasSuffix("One more instruction.\n</system>\n"))
    }

    func testCheckpointTokenizerPreservesSpecialTokens() async throws {
        guard let directory = ProcessInfo.processInfo.environment["KRILL_LAGUNA_MODEL_DIR"] else {
            throw XCTSkip("Set KRILL_LAGUNA_MODEL_DIR to the Laguna MLX checkpoint directory.")
        }
        let tokenizer = try await KrillTokenizer(from: URL(fileURLWithPath: directory, isDirectory: true))
        let prefix = [
            2, 97, 6453, 99, 350, 2505, 515, 330, 6408, 81, 12123, 1009, 8286, 10167, 18263, 2637,
            565, 30810, 638, 83, 1239, 515, 1973, 367, 445, 6408, 367, 1667, 1388, 5882, 2930, 22746,
            83, 268, 532, 6453, 99, 268, 97, 1437, 99, 268, 3708, 83, 268, 532, 1437, 99, 268, 23, 268,
        ]
        for (thinking, suffixID) in [(true, 18), (false, 19)] {
            let prompt = KrillTokenizer.lagunaPrompt(messages: [["role": "user", "content": "Check."]],
                                                     enableThinking: thinking)
            let ids = tokenizer.encodeWithoutSpecialTokens(prompt)
            XCTAssertEqual(ids, prefix + [suffixID])
        }
        for (id, text) in [(19, "</think>"), (25, "<tool_call>"), (26, "</tool_call>")] {
            XCTAssertEqual(tokenizer.decodeForOutput(token: id), text)
        }
    }
}
