import XCTest
@testable import KrillTokenizer

final class Glm4MoeLiteTemplateTests: XCTestCase {
    func testDefaultAndDisabledThinkingMatchReference() {
        let messages = [
            ["role": "system", "content": "Help."],
            ["role": "user", "content": " Hi! "],
        ]
        let prefix = "[gMASK]<sop><|system|>Help.<|user|> Hi! <|assistant|>"
        XCTAssertEqual(KrillTokenizer.glm4MoeLitePrompt(messages: messages), prefix + "<think>")
        XCTAssertEqual(
            KrillTokenizer.glm4MoeLitePrompt(messages: messages, enableThinking: false), prefix + "</think>")
    }

    func testToolTurnKeepsCurrentReasoningAndGroupsObservations() {
        let call = "<tool_call>inspect<arg_key>id</arg_key><arg_value>123</arg_value></tool_call>"
        let messages = [
            ["role": "user", "content": "Previous"],
            ["role": "assistant", "content": "<think>Old thoughts.</think> Previous answer. "],
            ["role": "user", "content": "Inspect 123."],
            ["role": "assistant", "content": call, "reasoning_content": " Check the item. "],
            ["role": "tool", "content": "Found."],
            ["role": "tool", "content": "Verified."],
        ]
        let expected = "[gMASK]<sop><|user|>Previous<|assistant|></think>Previous answer."
            + "<|user|>Inspect 123.<|assistant|><think>Check the item.</think>" + call
            + "<|observation|><tool_response>Found.</tool_response><tool_response>Verified.</tool_response>"
            + "<|assistant|><think>"
        XCTAssertEqual(KrillTokenizer.glm4MoeLitePrompt(messages: messages), expected)
        XCTAssertEqual(
            KrillTokenizer.glm4MoeLitePrompt(messages: messages, clearThinking: false),
            expected.replacingOccurrences(of: "</think>Previous answer.", with: "<think>Old thoughts.</think>Previous answer."))
    }

    func testPublishedTokenizerSpecialIDs() async throws {
        guard let directory = ProcessInfo.processInfo.environment["KRILL_GLM47_FLASH_MODEL_DIR"] else {
            throw XCTSkip("Set KRILL_GLM47_FLASH_MODEL_DIR to the downloaded GLM-4.7-Flash MLX checkpoint.")
        }
        let tokenizer = try await KrillTokenizer(from: URL(fileURLWithPath: directory, isDirectory: true))
        let messages = [["role": "user", "content": ""]]
        for (enabled, id) in [(true, 154841), (false, 154842)] {
            let prompt = KrillTokenizer.glm4MoeLitePrompt(messages: messages, enableThinking: enabled)
            XCTAssertEqual(tokenizer.encodeWithoutSpecialTokens(prompt), [154822, 154824, 154827, 154828, id])
        }
        XCTAssertEqual(tokenizer.decodeForOutput(token: 154842), "</think>")
        XCTAssertEqual(tokenizer.decodeForOutput(token: 154843), "<tool_call>")
        XCTAssertEqual(tokenizer.decodeForOutput(token: 154847), "<arg_key>")
    }
}
