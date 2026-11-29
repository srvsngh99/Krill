import XCTest
@testable import KrillTooling

final class Qwen35MoEToolCallingTests: XCTestCase {
    private let tool = ServerToolSpec(
        name: "inspect", description: "Inspect an item.",
        parametersJSON: #"{"type":"object","properties":{"id":{"type":"string"},"count":{"type":"integer"}}}"#)

    func testNativeCallsKeepParameterTypesAndIgnoreReasoning() {
        let format = ToolCalling.ToolFormat.forFamily("qwen3_5_moe")
        XCTAssertEqual(format, .qwenXML)
        XCTAssertTrue(format.usesToolRole)
        XCTAssertFalse(ToolCallSentinels.supportsNameConstraint(format))
        let output = """
        <think><tool_call><function=ignore></function></tool_call></think>
        Checking.
        <tool_call>
        <function=inspect>
        <parameter=id>
        123
        </parameter>
        <parameter=count>
        2
        </parameter>
        <parameter=query>
        first
        second
        </parameter>
        </function>
        </tool_call>
        <tool_call><function=finish></function></tool_call>
        """
        let result = ToolCalling.extractToolCalls(from: output, format: format, tools: [tool])
        XCTAssertEqual(result.cleanedText, "Checking.")
        XCTAssertEqual(result.calls.map(\.name), ["inspect", "finish"])
        XCTAssertEqual(result.calls.first?.argumentsJSON, #"{"count":2,"id":"123","query":"first\nsecond"}"#)
        XCTAssertEqual(result.calls.last?.argumentsJSON, "{}")
        XCTAssertTrue(ToolCalling.extractToolCalls(
            from: "<tool_call><function=inspect>", format: format, tools: [tool]).calls.isEmpty)
    }

    func testToolsPrecedeSystemAndNormalizedHistoryUsesNativeXML() throws {
        let messages = [
            ["role": "system", "content": "Help."],
            ["role": "user", "content": "Inspect 123."],
            ["role": "assistant", "content": #"<tool_call>{"name":"inspect","arguments":{"id":"123"}}</tool_call>"#],
            ["role": "user", "content": "<tool_response>name=inspect Found it.</tool_response>"],
        ]
        let history = ToolCalling.injectToolSystem(into: messages, tools: [tool], format: .qwenXML)
        let system = try XCTUnwrap(history.first?["content"])
        XCTAssertTrue(system.hasPrefix("# Tools\n\nYou have access to the following functions:\n\n<tools>\n"))
        XCTAssertTrue(system.hasSuffix("</IMPORTANT>\n\nHelp."))
        let schema = try XCTUnwrap(system.components(separatedBy: "\n").dropFirst(5).first)
        let parsed = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(schema.utf8)) as? [String: Any])
        XCTAssertEqual(parsed["type"] as? String, "function")
        XCTAssertEqual((parsed["function"] as? [String: Any])?["name"] as? String, "inspect")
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
