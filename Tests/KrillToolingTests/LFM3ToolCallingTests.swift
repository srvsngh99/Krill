import XCTest
@testable import KrillTooling

final class LFM3ToolCallingTests: XCTestCase {
    private let tool = ServerToolSpec(
        name: "inspect", description: "Inspect an item.",
        parametersJSON: #"{"type":"object","properties":{"id":{"type":"string"},"count":{"type":"integer"}}}"#)

    func testParsesMultipleCallsWithTypedAndMultilineParameters() throws {
        let output = """
        <think><tool_call><function=ignore></function></tool_call></think>
        I will check.
        <tool_call>
        <function=inspect>
        <parameter=id>
        123
        </parameter>
        <parameter=count>
        2
        </parameter>
        <parameter=options>
        {"active":true,"values":[1,2]}
        </parameter>
        <parameter=query>
          first
        second
        </parameter>
        </function>
        </tool_call>
        <tool_call><function=finish></function></tool_call>
        Done.
        """
        let format = ToolCalling.ToolFormat.forFamily("lfm3")
        let result = ToolCalling.extractToolCalls(from: output, format: format, tools: [tool])
        XCTAssertEqual(format, .lfm3)
        XCTAssertFalse(ToolCallSentinels.supportsNameConstraint(format))
        XCTAssertEqual(result.calls.map(\.name), ["inspect", "finish"])
        XCTAssertEqual(result.cleanedText.split(whereSeparator: \.isNewline), ["I will check.", "Done."])
        let args = try XCTUnwrap(result.calls.first?.argumentsJSON)
        let parsed = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(args.utf8)) as? [String: Any])
        XCTAssertEqual(parsed["id"] as? String, "123")
        XCTAssertEqual(parsed["count"] as? Int, 2)
        XCTAssertEqual(parsed["query"] as? String, "  first\nsecond")
        let options = try XCTUnwrap(parsed["options"] as? [String: Any])
        XCTAssertEqual(options["active"] as? Bool, true)
        XCTAssertEqual(options["values"] as? [Int], [1, 2])
        XCTAssertEqual(result.calls.last?.argumentsJSON, "{}")
    }

    func testRejectsIncompleteAndMalformedCalls() {
        for input in [
            "<tool_call><function=inspect>",
            "<tool_call><function=inspect><parameter=id>123</function></tool_call>",
            "<tool_call><function=inspect><parameter=id>1</parameter><parameter=id>2</parameter></function></tool_call>",
        ] {
            let result = ToolCalling.extractToolCalls(from: input, format: .lfm3)
            XCTAssertTrue(result.calls.isEmpty)
            XCTAssertEqual(result.cleanedText, input)
        }
    }

    func testInjectsNativeSchemasAndConvertsToolHistory() throws {
        let messages = [
            ["role": "system", "content": "Help."],
            ["role": "user", "content": "Inspect 123."],
            ["role": "assistant", "content": #"<tool_call>{"name":"inspect","arguments":{"id":"123"}}</tool_call>"#],
            ["role": "user", "content": "<tool_response>name=inspect Found it.</tool_response>"],
        ]
        let history = ToolCalling.injectToolSystem(into: messages, tools: [tool], format: .lfm3)
        let system = try XCTUnwrap(history.first?["content"])
        XCTAssertTrue(system.hasPrefix("Help.\n\n<tools>\n"))
        XCTAssertTrue(system.hasSuffix("\n</tools>"))
        let schema = try XCTUnwrap(system.split(separator: "\n").dropFirst(2).first)
        let parsed = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(schema.utf8)) as? [String: Any])
        XCTAssertEqual(parsed["name"] as? String, "inspect")
        XCTAssertEqual(parsed["description"] as? String, "Inspect an item.")
        XCTAssertNotNil(parsed["parameters"])
        XCTAssertEqual(history[2]["content"], """
        <tool_call>
        <function=inspect>
        <parameter=id>
        123
        </parameter>
        </function>
        </tool_call>
        """)
        XCTAssertEqual(history[3], ["role": "tool", "content": "Found it."])
    }
}
