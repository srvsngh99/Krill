import XCTest
@testable import KrillTokenizer

final class LFM3TemplateTests: XCTestCase {
    private let messages = [
        ["role": "system", "content": "  Help.  "],
        ["role": "user", "content": " Check 12345. "],
    ]

    func testDefaultAndDisabledThinkingMatchReference() {
        let expected = """
        <|startoftext|><|im_start|>system
        Help.<|im_end|>
        <|im_start|>user
        Check 12345.<|im_end|>
        <|im_start|>assistant
        <think>
        """
        XCTAssertEqual(KrillTokenizer.lfm3Prompt(messages: messages), expected)
        XCTAssertEqual(KrillTokenizer.lfm3Prompt(messages: messages, enableThinking: false), expected + "</think>")
    }

    func testToolTurnPreservesCurrentReasoningAndDropsOlderReasoning() {
        let call = """
        <tool_call>
        <function=get_weather>
        <parameter=city>
        Paris
        </parameter>
        </function>
        </tool_call>
        """
        let transcript = [
            ["role": "user", "content": "Old"],
            ["role": "assistant", "content": "<think>Old reasoning.</think>Old answer."],
            ["role": "user", "content": "Paris weather?"],
            ["role": "assistant", "content": "<think>I should check.</think>" + call],
            ["role": "tool", "content": "Sunny."],
        ]
        let expected = """
        <|startoftext|><|im_start|>user
        Old<|im_end|>
        <|im_start|>assistant
        <think></think>Old answer.<|im_end|>
        <|im_start|>user
        Paris weather?<|im_end|>
        <|im_start|>assistant
        <think>I should check.</think>\(call)<|im_end|>
        <|im_start|>tool
        <tool_response>
        Sunny.
        </tool_response><|im_end|>
        <|im_start|>assistant
        <think>
        """
        XCTAssertEqual(KrillTokenizer.lfm3Prompt(messages: transcript), expected)
    }

    func testOfficialTokenizerMatchesReferenceTokenIDs() async throws {
        guard let directory = ProcessInfo.processInfo.environment["KRILL_LFM3_MODEL_DIR"] else {
            throw XCTSkip("Set KRILL_LFM3_MODEL_DIR to the LFM3 MLX checkpoint directory.")
        }
        let tokenizer = try await KrillTokenizer(from: URL(fileURLWithPath: directory, isDirectory: true))
        let expected = [
            124894, 124899, 23630, 207, 32721, 22, 124900, 207, 124899, 5922, 207,
            12108, 229, 9792, 2136, 22, 124900, 207, 124899, 63514, 207, 124901,
        ]
        XCTAssertEqual(tokenizer.encodeWithoutSpecialTokens(KrillTokenizer.lfm3Prompt(messages: messages)), expected)
        let disabled = KrillTokenizer.lfm3Prompt(messages: messages, enableThinking: false)
        XCTAssertEqual(tokenizer.encodeWithoutSpecialTokens(disabled), expected + [124902])
        XCTAssertEqual(tokenizer.decodeForOutput(token: 124902), "</think>")
        XCTAssertEqual(tokenizer.decodeForOutput(token: 125019), "<tool_call>")
        XCTAssertEqual(tokenizer.decodeForOutput(token: 125020), "</tool_call>")
    }
}
