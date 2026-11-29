import XCTest
@testable import KrillTooling

final class MellumToolCallingTests: XCTestCase {
    func testNativeToolCallsExcludeReasoningAndBareJSON() throws {
        let format = ToolCalling.ToolFormat.forFamily("mellum")
        XCTAssertEqual(format, .mellum)
        XCTAssertEqual(ToolCallSentinels.sentinels(for: format), ["<tool_call>"])
        let result = ToolCalling.extractToolCalls(from: """
            <think><tool_call>{"name":"ignored","arguments":{}}</tool_call></think>
            Checking.
            <tool_call>
            {"name":"inspect","arguments":{"path":"a.swift","lines":[1,2]}}
            </tool_call>
            <tool_call>
            {"name":"finish","arguments":{}}
            </tool_call>
            """, format: format)
        XCTAssertEqual(result.cleanedText, "Checking.")
        XCTAssertEqual(result.calls.map(\.name), ["inspect", "finish"])
        let args = try XCTUnwrap(result.calls.first?.argumentsJSON)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(args.utf8)) as? [String: Any])
        XCTAssertEqual(object["path"] as? String, "a.swift")
        XCTAssertEqual(object["lines"] as? [Int], [1, 2])
        let bare = #"{"name":"inspect","arguments":{}}"#
        let plain = ToolCalling.extractToolCalls(from: bare, format: format, knownToolNames: ["inspect"])
        XCTAssertTrue(plain.calls.isEmpty)
        XCTAssertEqual(plain.cleanedText, bare)
    }

    func testNativeToolDefinitionBlock() throws {
        let tool = ServerToolSpec(
            name: "inspect", description: "Read an item.", parametersJSON: #"{"type":"object"}"#)
        let messages = ToolCalling.injectToolSystem(
            into: [["role": "system", "content": "Help."]],
            tools: [tool], format: .mellum)
        let content = try XCTUnwrap(messages.first?["content"])
        XCTAssertTrue(content.hasPrefix("""
            Help.

            # Tools

            You may call one or more functions to assist with the user query.
            """))
        XCTAssertTrue(content.hasSuffix("""
            </tools>

            For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
            <tool_call>
            {"name": <function-name>, "arguments": <args-json-object>}
            </tool_call>
            """))
        let schemaLine = try XCTUnwrap(content.split(separator: "\n").first { $0.hasPrefix("{") })
        let schema = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(schemaLine.utf8)) as? [String: Any])
        XCTAssertEqual(schema["type"] as? String, "function")
        XCTAssertEqual((schema["function"] as? [String: Any])?["name"] as? String, "inspect")
    }

    func testToolArgumentsPreserveLiteralThinkingTags() throws {
        let output = #"<tool_call>{"name":"write_file","arguments":{"content":"<think>example</think>"}}</tool_call>"#
        let calls = ToolCalling.extractToolCalls(from: output, format: .mellum).calls
        let args = try XCTUnwrap(calls.first?.argumentsJSON)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(args.utf8)) as? [String: String])
        XCTAssertEqual(object["content"], "<think>example</think>")
    }
}
