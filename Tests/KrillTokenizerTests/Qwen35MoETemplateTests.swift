import XCTest
@testable import KrillTokenizer

final class Qwen35MoETemplateTests: XCTestCase {
    func testThinkingSwitchUsesOrnithScaffold() {
        let messages = [
            ["role": "system", "content": "  Help.  "],
            ["role": "user", "content": " Check 12345. "],
        ]
        let expected = """
        <|im_start|>system
        Help.<|im_end|>
        <|im_start|>user
        Check 12345.<|im_end|>
        <|im_start|>assistant
        <think>

        """
        XCTAssertEqual(KrillTokenizer.qwen35MoEPrompt(messages: messages, enableThinking: true), expected)
        XCTAssertEqual(KrillTokenizer.qwen35MoEPrompt(messages: messages, enableThinking: false),
                       expected + "\n</think>\n\n")
    }

    func testAssistantReasoningAndConsecutiveToolResponsesMatchOrnithTurns() {
        let messages = [
            ["role": "user", "content": "Inspect two files."],
            ["role": "assistant", "content": "<think>\nI'll inspect them.\n</think>\n\n"
                + "<tool_call>\n<function=inspect>\n</function>\n</tool_call>"],
            ["role": "tool", "content": "First file."],
            ["role": "tool", "content": "Second file."],
            ["role": "assistant", "reasoning_content": "Both files are available.", "content": "Done."],
        ]
        let expected = """
        <|im_start|>user
        Inspect two files.<|im_end|>
        <|im_start|>assistant
        <think>
        I'll inspect them.
        </think>

        <tool_call>
        <function=inspect>
        </function>
        </tool_call><|im_end|>
        <|im_start|>user
        <tool_response>
        First file.
        </tool_response>
        <tool_response>
        Second file.
        </tool_response><|im_end|>
        <|im_start|>assistant
        <think>
        Both files are available.
        </think>

        Done.<|im_end|>
        <|im_start|>assistant
        <think>

        """
        XCTAssertEqual(KrillTokenizer.qwen35MoEPrompt(messages: messages, enableThinking: true), expected)
    }
}
