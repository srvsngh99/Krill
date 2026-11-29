import XCTest
@testable import KrillTooling

final class Glm4MoeLiteToolCallingTests: XCTestCase {
    private let tool = ServerToolSpec(
        name: "inspect", description: "Inspect an item.",
        parametersJSON: #"{"type":"object","properties":{"id":{"type":"string"},"limit":{"type":"integer"}}}"#)

    func testParsesNativeCallsAndSkipsReasoning() throws {
        let output = """
        <think><tool_call>ignore</tool_call></think>
        Checking.
        <tool_call>Inspect
        <arg_key>id</arg_key><arg_value>123</arg_value>
        <arg_key>limit</arg_key><arg_value>2</arg_value>
        <arg_key>settings</arg_key><arg_value>{"ok":true,"items":[1,2]}</arg_value>
        <arg_key>note</arg_key><arg_value>first
        second</arg_value>
        </tool_call>
        <tool_call>finish</tool_call>
        Done.
        """
        let format = ToolCalling.ToolFormat.forFamily("glm4_moe_lite")
        let result = ToolCalling.extractToolCalls(
            from: output, format: format, knownToolNames: ["inspect", "finish"], tools: [tool])
        XCTAssertEqual(format, .glm4MoeLite)
        XCTAssertFalse(ToolCallSentinels.supportsNameConstraint(format))
        XCTAssertEqual(result.calls.map(\.name), ["inspect", "finish"])
        XCTAssertEqual(result.cleanedText.split(whereSeparator: \.isNewline), ["Checking.", "Done."])
        let json = try XCTUnwrap(result.calls.first?.argumentsJSON)
        let args = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        XCTAssertEqual(args["id"] as? String, "123")
        XCTAssertEqual(args["limit"] as? Int, 2)
        XCTAssertEqual(args["note"] as? String, "first\nsecond")
        let settings = try XCTUnwrap(args["settings"] as? [String: Any])
        XCTAssertEqual(settings["ok"] as? Bool, true)
        XCTAssertEqual(settings["items"] as? [Int], [1, 2])
        XCTAssertEqual(result.calls.last?.argumentsJSON, "{}")
    }

    func testRejectsMalformedCallsAndPlainText() {
        for input in [
            "<tool_call>inspect",
            "<tool_call>inspect<arg_key>id</arg_key><arg_value>123</tool_call>",
            "<tool_call>inspect<arg_key>id</arg_key><arg_value>1</arg_value><arg_key>id</arg_key><arg_value>2</arg_value></tool_call>",
            "Call inspect(id=123) to look it up.",
        ] {
            let result = ToolCalling.extractToolCalls(from: input, format: .glm4MoeLite, knownToolNames: ["inspect"])
            XCTAssertTrue(result.calls.isEmpty)
            XCTAssertEqual(result.cleanedText, input)
        }
    }

    func testInjectsToolSchemasAndRewritesNormalizedHistory() throws {
        let native = "<tool_call>inspect<arg_key>id</arg_key><arg_value>123</arg_value></tool_call>"
        let messages = [
            ["role": "system", "content": "Help."],
            ["role": "user", "content": "Inspect 123."],
            ["role": "assistant", "content": #"<tool_call>{"name":"inspect","arguments":{"id":"123"}}</tool_call>"#],
            ["role": "user", "content": "<tool_response>name=inspect Found it.</tool_response>"],
            ["role": "assistant", "content": native],
        ]
        let history = ToolCalling.injectToolSystem(into: messages, tools: [tool], format: .glm4MoeLite)
        XCTAssertEqual(history.first?["role"], "tools")
        let header = try XCTUnwrap(history.first?["content"])
        XCTAssertTrue(header.hasPrefix("\n# Tools\n"))
        let schema = try XCTUnwrap(header.split(separator: "\n").first { $0.hasPrefix("{") })
        let data = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(schema.utf8)) as? [String: Any])
        XCTAssertEqual(data["type"] as? String, "function")
        let function = try XCTUnwrap(data["function"] as? [String: Any])
        XCTAssertEqual(function["name"] as? String, "inspect")
        XCTAssertNotNil(function["parameters"])
        XCTAssertEqual(history[3]["content"], native)
        XCTAssertEqual(history[4], ["role": "tool", "content": "Found it."])
        XCTAssertEqual(history[5]["content"], native)
    }
}
