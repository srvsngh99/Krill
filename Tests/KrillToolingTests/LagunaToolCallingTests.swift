import XCTest
@testable import KrillTooling

final class LagunaToolCallingTests: XCTestCase {
    private let tool = ServerToolSpec(
        name: "inspect", description: "Inspect an item.",
        parametersJSON: #"{"type":"object","properties":{"id":{"type":"string"},"count":{"type":"integer"}}}"#)

    func testParsesNativeCallsAndSchemaTypedArguments() throws {
        let text = """
        <think><tool_call>hidden</tool_call></think>
        I will check.
        <tool_call>Inspect
        <arg_key>id</arg_key>
        <arg_value>123</arg_value>
        <arg_key>count</arg_key><arg_value>2</arg_value>
        <arg_key>opts</arg_key><arg_value>{"enabled":true,"items":[1,2]}</arg_value>
        <arg_key>query</arg_key><arg_value>  first
        second</arg_value>
        </tool_call>
        <tool_call>finish</tool_call>
        Done.
        """
        let format = ToolCalling.ToolFormat.forFamily("laguna")
        XCTAssertEqual(format, .laguna)
        XCTAssertEqual(ToolCalling.ToolFormat.forName("poolside_v1"), format)
        XCTAssertFalse(ToolCallSentinels.supportsNameConstraint(format))
        let result = ToolCalling.extractToolCalls(from: text, format: format,
                                                 knownToolNames: ["inspect", "finish"], tools: [tool])
        XCTAssertEqual(result.calls.map(\.name), ["inspect", "finish"])
        XCTAssertEqual(result.cleanedText.split(whereSeparator: \.isNewline), ["I will check.", "Done."])
        let args = try XCTUnwrap(result.calls.first?.argumentsJSON)
        let parsed = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(args.utf8)) as? [String: Any])
        XCTAssertEqual(parsed["id"] as? String, "123")
        XCTAssertEqual(parsed["count"] as? Int, 2)
        XCTAssertEqual(parsed["query"] as? String, "  first\nsecond")
        let opts = try XCTUnwrap(parsed["opts"] as? [String: Any])
        XCTAssertEqual(opts["enabled"] as? Bool, true)
        XCTAssertEqual(opts["items"] as? [Int], [1, 2])
        XCTAssertEqual(result.calls.last?.argumentsJSON, "{}")
    }

    func testRejectsMalformedAndIncompleteCalls() {
        for text in [
            "<tool_call>inspect",
            "<tool_call>inspect\n<arg_key>id</arg_key></tool_call>",
            "<tool_call>inspect\n<arg_key>id</arg_key><arg_value>123</arg_value>junk</tool_call>",
        ] {
            let result = ToolCalling.extractToolCalls(from: text, format: .laguna)
            XCTAssertTrue(result.calls.isEmpty)
            XCTAssertEqual(result.cleanedText, text)
        }
    }

    func testToolSchemasAndHistoryUseNativeFormat() throws {
        let history = [
            ["role": "system", "content": "Help."],
            ["role": "assistant", "content": #"<tool_call>{"name":"inspect","arguments":{"id":"123"}}</tool_call>"#],
            ["role": "user", "content": "<tool_response>name=inspect Found it.</tool_response>"],
        ]
        let injected = ToolCalling.injectToolSystem(into: history, tools: [tool], format: .laguna)
        XCTAssertEqual(injected[0], history[0])
        XCTAssertEqual(injected[1]["content"], "<tool_call>inspect\n<arg_key>id</arg_key>\n<arg_value>123</arg_value>\n</tool_call>")
        XCTAssertEqual(injected[2], ["role": "tool", "content": "Found it."])
        XCTAssertEqual(injected.last?["role"], "tools")
        let schema = try XCTUnwrap(injected.last?["content"])
        XCTAssertEqual(schema, #"{"type": "function", "function": {"name": "inspect", "description": "Inspect an item.", "parameters": {"properties": {"count": {"type": "integer"}, "id": {"type": "string"}}, "type": "object"}}}"#)
    }
}
