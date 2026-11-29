import KrillTokenizer
import XCTest

final class MellumTemplateTests: XCTestCase {
    func testThinkingSwitchMatchesGenerationCue() {
        let messages = [["role": "user", "content": "Hello."]]
        let expected = "<|im_start|>user\nHello.<|im_end|>\n<|im_start|>assistant\n"
        XCTAssertEqual(KrillTokenizer.mellumPrompt(messages: messages), expected)
        XCTAssertEqual(KrillTokenizer.mellumPrompt(messages: messages, enableThinking: true), expected)
        XCTAssertEqual(KrillTokenizer.mellumPrompt(messages: messages, enableThinking: false),
                       expected + "<think>\n\n</think>\n\n")
    }

    func testKeepsCurrentReasoningAndGroupsToolResults() {
        let messages = [
            ["role": "system", "content": "Help."],
            ["role": "user", "content": "Earlier."],
            ["role": "assistant", "content": "<think>discarded</think>\nEarlier answer."],
            ["role": "user", "content": "Inspect."],
            ["role": "assistant", "content": #"<tool_call>{"name": "inspect", "arguments": {}}</tool_call>"#,
             "reasoning_content": "Check it."],
            ["role": "tool", "content": "First"],
            ["role": "user", "content": "<tool_response>name=inspect Second\nline</tool_response>"],
        ]
        XCTAssertEqual(KrillTokenizer.mellumPrompt(messages: messages), """
            <|im_start|>system
            Help.<|im_end|>
            <|im_start|>user
            Earlier.<|im_end|>
            <|im_start|>assistant
            Earlier answer.<|im_end|>
            <|im_start|>user
            Inspect.<|im_end|>
            <|im_start|>assistant
            <think>
            Check it.
            </think>

            <tool_call>
            {"name": "inspect", "arguments": {}}
            </tool_call><|im_end|>
            <|im_start|>user
            <tool_response>
            First
            </tool_response>
            <tool_response>
            Second
            line
            </tool_response><|im_end|>
            <|im_start|>assistant

            """)
    }
}
