import XCTest
@testable import KrillHarness
import KrillTooling

/// Deterministic generator: returns scripted outputs in order, records the last
/// message history it was handed (to assert tool observations were fed back).
private actor MockGenerator: HarnessGenerator {
    nonisolated let toolFormat: ToolCalling.ToolFormat
    private let responses: [String]
    private var idx = 0
    private(set) var lastMessages: [[String: String]] = []
    private(set) var callCount = 0

    init(toolFormat: ToolCalling.ToolFormat = .hermes, responses: [String]) {
        self.toolFormat = toolFormat
        self.responses = responses
    }

    func complete(messages: [[String: String]]) async -> String {
        lastMessages = messages
        callCount += 1
        defer { idx += 1 }
        return idx < responses.count ? responses[idx] : "Done."
    }

    func recordedCallCount() async -> Int { callCount }
    func recordedMessages() async -> [[String: String]] { lastMessages }
}

/// A tool that echoes back a fixed observation regardless of input.
private struct StubTool: Tool {
    let name: String
    let description = "test stub"
    let parametersJSON = #"{"type":"object","properties":{"command":{"type":"string"}}}"#
    let reply: String
    let asError: Bool
    let isReadOnly: Bool
    let isFileEdit: Bool
    init(
        name: String = "bash", reply: String = "ok", asError: Bool = false,
        isReadOnly: Bool = false, isFileEdit: Bool = false
    ) {
        self.name = name
        self.reply = reply
        self.asError = asError
        self.isReadOnly = isReadOnly
        self.isFileEdit = isFileEdit
    }
    func run(argumentsJSON: String) async -> ToolResult {
        ToolResult(content: reply, isError: asError)
    }
}

/// An edit tool whose first call fails and every later call succeeds.
private final class FailsOnceEditTool: Tool, @unchecked Sendable {
    let name = "edit_file"
    let description = "test stub"
    let parametersJSON = #"{"type":"object","properties":{"command":{"type":"string"}}}"#
    let isReadOnly = false
    let isFileEdit = true
    private var calls = 0
    func run(argumentsJSON: String) async -> ToolResult {
        calls += 1
        return ToolResult(content: calls == 1 ? "failed" : "ok", isError: calls == 1)
    }
}

private final class RanFlag: @unchecked Sendable { var value = false }

private struct FlagTool: Tool {
    let name = "bash"
    let description = "test stub"
    let parametersJSON = #"{"type":"object","properties":{"command":{"type":"string"}}}"#
    let isReadOnly = false
    let isFileEdit = false
    let flag: RanFlag
    func run(argumentsJSON: String) async -> ToolResult {
        flag.value = true
        return ToolResult(content: "ok", isError: false)
    }
}

/// Waits for cancellation, then approves, like a "y" typed after Ctrl-C.
private struct ApproveAfterCancelGate: PermissionGate {
    func approve(toolName: String, argumentsJSON: String) async -> Bool {
        try? await Task.sleep(for: .seconds(30))
        return true
    }
}

private func hermesCall(_ name: String, _ argsJSON: String) -> String {
    "<tool_call>{\"name\": \"\(name)\", \"arguments\": \(argsJSON)}</tool_call>"
}

private final class LoopQuestionGate: UserQuestionGate, @unchecked Sendable {
    private let lock = NSLock()
    private let answers: [UserAnswer]
    private var index = 0
    private(set) var count = 0

    init(_ answers: [UserAnswer]) { self.answers = answers }
    func ask(_ question: UserQuestion) async -> UserAnswer { next() }
    private func next() -> UserAnswer {
        lock.lock(); defer { lock.unlock() }
        count += 1
        guard index < answers.count else { return .declinedAnswer }
        defer { index += 1 }
        return answers[index]
    }
    func cancelPending() {}
}

/// Generator that records whether the grammar-constrained repair pass fired and
/// returns a canned constrained reply.
private actor RepairMockGenerator: HarnessGenerator {
    nonisolated let toolFormat: ToolCalling.ToolFormat = .hermes
    private let freeResponses: [String]
    private let constrainedReply: String
    private var idx = 0
    private(set) var constrainedCalls = 0

    init(freeResponses: [String], constrainedReply: String) {
        self.freeResponses = freeResponses
        self.constrainedReply = constrainedReply
    }
    func complete(messages: [[String: String]]) async -> String {
        defer { idx += 1 }
        return idx < freeResponses.count ? freeResponses[idx] : "done"
    }
    func completeConstrained(messages: [[String: String]], jsonSchema: String) async -> String {
        constrainedCalls += 1
        return constrainedReply
    }
    func recordedConstrainedCalls() async -> Int { constrainedCalls }
}

/// Tool whose schema makes `command` required, so `{}` fails the schema check
/// (the empty-args case). Echoes the args it received so tests can assert which
/// args actually ran.
private struct RequiredArgTool: Tool {
    let name = "bash"
    let description = "test stub with a required argument"
    let parametersJSON = #"{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}"#
    func run(argumentsJSON: String) async -> ToolResult { ToolResult(content: "ARGS=\(argumentsJSON)") }
}

/// Pins dynamic dispatch of the tool-name constrained overload through the
/// `any HarnessGenerator` existential stored by AgentLoop.
private actor ToolNameDispatchGenerator: HarnessGenerator {
    nonisolated let toolFormat: ToolCalling.ToolFormat = .hermes
    private var constrainedCalls = 0

    func complete(messages: [[String: String]]) async -> String { "wrong overload" }
    func complete(
        messages: [[String: String]], constrainingToolNames toolNames: [String]
    ) async -> String {
        constrainedCalls += 1
        return "done"
    }
    func calls() -> Int { constrainedCalls }
}

final class AgentLoopTests: XCTestCase {

    func testLFM3XMLCallFeedsBackNativeToolTurn() async {
        let call = "<think>Check the item.</think><tool_call><function=inspect>"
            + "<parameter=command>123</parameter></function></tool_call>"
        let generator = MockGenerator(toolFormat: .lfm3, responses: [call, "Found it."])
        let loop = AgentLoop(
            generator: generator, tools: ToolRegistry([StubTool(name: "inspect", reply: "Item 123")]))
        let transcript = await loop.run(user: "Inspect item 123.")
        let history = await generator.recordedMessages()

        XCTAssertEqual(transcript.finalText, "Found it.")
        XCTAssertEqual(transcript.steps.first?.toolCalls.first?.argumentsJSON, #"{"command":"123"}"#)
        XCTAssertEqual(Array(history.suffix(2)), [
            ["role": "assistant", "content": call],
            ["role": "tool", "content": "Item 123"],
        ])
    }

    func testLagunaXMLCallFeedsBackNativeToolTurn() async {
        let call = "<think>Check.</think><tool_call>inspect\n"
            + "<arg_key>command</arg_key><arg_value>123</arg_value></tool_call>"
        let generator = MockGenerator(toolFormat: .laguna, responses: [call, "Found it."])
        let loop = AgentLoop(
            generator: generator, tools: ToolRegistry([StubTool(name: "inspect", reply: "Item 123")]))
        let transcript = await loop.run(user: "Inspect item 123.")
        let history = await generator.recordedMessages()

        XCTAssertEqual(transcript.finalText, "Found it.")
        XCTAssertEqual(transcript.steps.first?.toolCalls.first?.argumentsJSON, #"{"command":"123"}"#)
        XCTAssertEqual(Array(history.suffix(2)), [
            ["role": "assistant", "content": call],
            ["role": "tool", "content": "Item 123"],
        ])
    }

    func testToolNameConstraintDynamicallyDispatchesThroughExistential() async {
        let generator = ToolNameDispatchGenerator()
        let loop = AgentLoop(
            generator: generator,
            tools: ToolRegistry([StubTool(name: "read_file", isReadOnly: true)]))
        _ = await loop.run(user: "go")
        let calls = await generator.calls()
        XCTAssertEqual(calls, 1, "the engine-backed constrained overload must not be bypassed")
    }

    func testNoToolCallReturnsFinalAnswerDirectly() async {
        let gen = MockGenerator(responses: ["The answer is 4."])
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([StubTool()]))
        let t = await loop.run(user: "What is 2+2?")

        XCTAssertEqual(t.finalText, "The answer is 4.")
        XCTAssertFalse(t.hitIterationLimit)
        XCTAssertEqual(t.steps.count, 1)
        XCTAssertTrue(t.steps[0].toolCalls.isEmpty)
        let calls = await gen.recordedCallCount()
        XCTAssertEqual(calls, 1, "should generate once when no tool is called")
    }

    func testSingleToolCallThenFinalAnswer() async {
        let gen = MockGenerator(responses: [
            "Let me check.\n" + hermesCall("bash", #"{"command":"echo hi"}"#),
            "The file says hi.",
        ])
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([StubTool(reply: "hi")]))
        let t = await loop.run(user: "run echo hi")

        XCTAssertEqual(t.finalText, "The file says hi.")
        XCTAssertFalse(t.hitIterationLimit)
        XCTAssertEqual(t.steps.count, 2)
        XCTAssertEqual(t.steps[0].toolCalls.count, 1)
        let inv = t.steps[0].toolCalls[0]
        XCTAssertEqual(inv.name, "bash")
        XCTAssertEqual(inv.argumentsJSON, #"{"command":"echo hi"}"#)
        XCTAssertEqual(inv.result.content, "hi")
        XCTAssertFalse(inv.result.isError)
        XCTAssertTrue(t.steps[1].toolCalls.isEmpty)
    }

    func testToolObservationIsFedBackToTheModel() async {
        let gen = MockGenerator(responses: [
            hermesCall("bash", #"{"command":"echo hi"}"#),
            "done",
        ])
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([StubTool(reply: "OBSERVED_42")]))
        _ = await loop.run(user: "go")

        // On the 2nd generation the history must contain the tool observation.
        let msgs = await gen.recordedMessages()
        XCTAssertTrue(
            msgs.contains { ($0["content"] ?? "").contains("OBSERVED_42") },
            "the tool result must be fed back into the next generation's messages")
    }

    func testUnknownToolYieldsErrorObservationAndContinues() async {
        // An unresolvable name now gets one grammar-constrained re-pick before the
        // loop gives up. `MockGenerator` does not override `completeConstrained`,
        // so that attempt falls back to unconstrained generation and consumes a
        // scripted response; it returns prose rather than {"tool": "..."}, so
        // resolution fails open and the unknown-tool observation still reaches the
        // model exactly as before.
        let gen = MockGenerator(responses: [
            hermesCall("nonexistent", #"{}"#),
            "I am not sure which tool to use",  // consumed by the re-pick attempt
            "recovered",
        ])
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([StubTool()]))
        let t = await loop.run(user: "go")

        XCTAssertEqual(t.finalText, "recovered")
        let inv = t.steps[0].toolCalls[0]
        XCTAssertEqual(inv.name, "nonexistent")
        XCTAssertTrue(inv.result.isError)
        XCTAssertTrue(inv.result.content.contains("unknown tool"))
    }

    func testIterationCapStopsAnInfiniteToolLoop() async {
        // Model that ALWAYS calls a tool (varying args so the runaway dedupe
        // does not trip first): the iteration cap must stop it.
        let always = (0 ..< 20).map { hermesCall("bash", "{\"command\":\"loop\($0)\"}") }
        let gen = MockGenerator(responses: always)
        let loop = AgentLoop(
            generator: gen, tools: ToolRegistry([StubTool()]), maxIterations: 3)
        let t = await loop.run(user: "go")

        XCTAssertTrue(t.hitIterationLimit)
        XCTAssertEqual(t.steps.count, 3, "should stop exactly at the cap")
        XCTAssertEqual(t.finalText, "")
    }

    func testRunawayGuardStopsRepeatedIdenticalCalls() async {
        // A model re-emitting the SAME (name, args) call is looping; the runaway
        // guard must stop it BEFORE the iteration cap, without erroring.
        let same = Array(repeating: hermesCall("bash", #"{"command":"loop"}"#), count: 20)
        let gen = MockGenerator(responses: same)
        let loop = AgentLoop(
            generator: gen, tools: ToolRegistry([StubTool()]), maxIterations: 10)
        let t = await loop.run(user: "go")

        XCTAssertFalse(t.hitIterationLimit, "dedupe should stop before the iteration cap")
        // 1st turn runs the call; 2nd turn is an exact repeat -> guard trips.
        XCTAssertEqual(t.steps.count, 2)
        XCTAssertEqual(t.steps[0].toolCalls.count, 1)
        XCTAssertTrue(t.steps[1].toolCalls.isEmpty)
    }

    func testRepeatGuardAllowsRerunAfterASuccessfulEdit() async {
        // Run the test, edit the file, re-run the same test: the re-run follows
        // a mutation, so it is progress and must execute (found driving
        // `krill code --provider codex`, which stopped silently here).
        let test = hermesCall("bash", #"{"command":"python3 test.py"}"#)
        let gen = MockGenerator(responses: [
            test, hermesCall("edit_file", #"{"command":"fix"}"#), test, "fixed",
        ])
        let loop = AgentLoop(
            generator: gen,
            tools: ToolRegistry([StubTool(), StubTool(name: "edit_file", isFileEdit: true)]))
        let t = await loop.run(user: "go")

        XCTAssertEqual(t.steps.map { $0.toolCalls.map(\.name) }, [["bash"], ["edit_file"], ["bash"], []])
        XCTAssertEqual(t.finalText, "fixed")
    }

    func testRepeatGuardAllowsRerunAfterAnEditInTheSameTurn() async {
        let test = hermesCall("bash", #"{"command":"pytest"}"#)
        let gen = MockGenerator(responses: [
            hermesCall("edit_file", #"{"command":"fix1"}"#) + test,
            hermesCall("edit_file", #"{"command":"fix2"}"#) + test,
            "done",
        ])
        let loop = AgentLoop(
            generator: gen,
            tools: ToolRegistry([StubTool(), StubTool(name: "edit_file", isFileEdit: true)]))
        let t = await loop.run(user: "go")

        XCTAssertEqual(t.steps.map { $0.toolCalls.map(\.name) },
                       [["edit_file", "bash"], ["edit_file", "bash"], []])
        XCTAssertTrue(t.steps[1].toolCalls.allSatisfy { !$0.result.isError })
    }

    func testFirstSuccessAfterAFailedEditStillCountsAsProgress() async {
        let editE = hermesCall("edit_file", #"{"command":"E"}"#)
        let test = hermesCall("bash", #"{"command":"pytest"}"#)
        let gen = MockGenerator(responses: [
            editE, hermesCall("edit_file", #"{"command":"F"}"#), test, editE, test, "done",
        ])
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([StubTool(), FailsOnceEditTool()]))
        let t = await loop.run(user: "go")

        XCTAssertEqual(t.steps.map(\.toolCalls.count), [1, 1, 1, 1, 1, 0])
        XCTAssertEqual(t.steps[4].toolCalls.first?.result.content, "ok")
    }

    func testSameTurnRepeatGetsASkippedResult() async {
        let read = hermesCall("read_file", #"{"command":"a"}"#)
        let gen = MockGenerator(responses: [read + read, "done"])
        let loop = AgentLoop(
            generator: gen, tools: ToolRegistry([StubTool(name: "read_file", isReadOnly: true)]))
        let t = await loop.run(user: "go")

        XCTAssertEqual(t.steps[0].toolCalls.count, 2)
        XCTAssertTrue(t.steps[0].toolCalls[1].result.content.hasPrefix("Skipped:"))
        XCTAssertFalse(t.steps[0].toolCalls[1].result.isError, "a skip is a note, not a failure")
    }

    func testSkippedRepeatsDoNotSpendTheBudget() async {
        let a = hermesCall("bash", #"{"command":"a"}"#)
        let turn = a + a + a + a + hermesCall("bash", #"{"command":"b"}"#)
            + hermesCall("bash", #"{"command":"c"}"#)
        let loop = AgentLoop(
            generator: MockGenerator(responses: [turn, "done"]),
            tools: ToolRegistry([StubTool()]), maxIterations: 1)
        let t = await loop.run(user: "go")

        XCTAssertEqual(t.steps[0].toolCalls.count, 6, "3 runs + 3 skips fit the 1*4 budget")
        XCTAssertEqual(t.steps[0].toolCalls.filter { $0.result.content.hasPrefix("Skipped:") }.count, 3)
    }

    func testRepeatGuardStillTripsAfterOnlyReadOnlyCalls() async {
        let read = hermesCall("read_file", #"{"command":"a"}"#)
        let gen = MockGenerator(responses: [read, hermesCall("read_file", #"{"command":"b"}"#), read])
        let loop = AgentLoop(
            generator: gen, tools: ToolRegistry([StubTool(name: "read_file", isReadOnly: true)]))
        let t = await loop.run(user: "go")

        XCTAssertEqual(t.steps.count, 3)
        XCTAssertTrue(t.steps[2].toolCalls.isEmpty)
    }

    func testRepeatGuardStillTripsOnAlternatingSuccessfulCommands() async {
        let a = hermesCall("bash", #"{"command":"ls"}"#)
        let b = hermesCall("bash", #"{"command":"git status"}"#)
        let gen = MockGenerator(responses: Array(repeating: [a, b], count: 10).flatMap { $0 })
        let loop = AgentLoop(
            generator: gen, tools: ToolRegistry([StubTool()]), maxIterations: 12)
        let t = await loop.run(user: "go")

        XCTAssertFalse(t.hitIterationLimit)
        XCTAssertEqual(t.steps.map(\.toolCalls.count), [1, 1, 1, 0])
    }

    func testDeniedEditRetriedAfterSameTurnPromotionRuns() async {
        let box = PermissionBox(mode: .plan)
        let gate = LoopQuestionGate([UserAnswer(optionIndex: 0)])
        let write = hermesCall("write_file", #"{"command":"content"}"#)
        let loop = AgentLoop(
            generator: MockGenerator(responses: [
                write + hermesCall("request_execute", #"{"summary":"Write it"}"#) + write, "done",
            ]),
            tools: ToolRegistry([
                RequestExecuteTool(box: box, gate: gate),
                StubTool(name: "write_file", reply: "WROTE", isFileEdit: true),
            ]),
            permission: PermissionPolicy(mode: .plan),
            permissionBox: box)
        let t = await loop.run(user: "go")

        XCTAssertTrue(t.steps[0].toolCalls[0].result.content.contains("Permission denied"))
        XCTAssertEqual(t.steps[0].toolCalls[2].result.content, "WROTE")
    }

    func testRunawayGuardCapsCallsInOneTurn() async {
        // One turn emitting many distinct calls is clamped by the total budget
        // (maxIterations * 4), so a spam generation cannot run unbounded.
        let many = (0 ..< 20).map { hermesCall("bash", "{\"command\":\"c\($0)\"}") }.joined()
        let gen = MockGenerator(responses: [many, "done"])
        let loop = AgentLoop(
            generator: gen, tools: ToolRegistry([StubTool()]), maxIterations: 3)
        let t = await loop.run(user: "go")

        XCTAssertEqual(t.steps[0].toolCalls.count, 12, "20-call turn clamped to the 3*4 budget")
    }

    func testEmptyArgsAreRepairedViaConstrainedPass() async {
        // The model emits an empty-args call (the small-model failure); the
        // schema-constrained second pass must repair it and the tool runs with
        // the repaired args.
        let gen = RepairMockGenerator(
            freeResponses: [hermesCall("bash", "{}"), "all done"],
            constrainedReply: #"{"command":"echo hi"}"#)
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([RequiredArgTool()]))
        let t = await loop.run(user: "go")

        let inv = t.steps[0].toolCalls[0]
        XCTAssertEqual(inv.argumentsJSON, #"{"command":"echo hi"}"#, "empty args must be repaired")
        XCTAssertTrue(inv.result.content.contains("echo hi"), "tool must run with repaired args")
        let calls = await gen.recordedConstrainedCalls()
        XCTAssertEqual(calls, 1, "the constrained repair pass should fire exactly once")
    }

    func testValidArgsSkipTheConstrainedPass() async {
        // Capable model: args already satisfy the schema, so no repair (the gate
        // is selective / fail-open).
        let gen = RepairMockGenerator(
            freeResponses: [hermesCall("bash", #"{"command":"ls"}"#), "done"],
            constrainedReply: #"{"command":"SHOULD_NOT_BE_USED"}"#)
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([RequiredArgTool()]))
        let t = await loop.run(user: "go")

        XCTAssertEqual(t.steps[0].toolCalls[0].argumentsJSON, #"{"command":"ls"}"#)
        let calls = await gen.recordedConstrainedCalls()
        XCTAssertEqual(calls, 0, "valid args must not trigger a repair pass")
    }

    func testFailOpenKeepsOriginalArgsWhenRepairAlsoFails() async {
        // The constrained pass returns args that STILL fail the schema (and are
        // structurally distinct from the original, so the assertion proves the
        // ORIGINAL was kept, not coincidence); the loop must fall back to the
        // original args (fail-open), not run garbage.
        let gen = RepairMockGenerator(
            freeResponses: [hermesCall("bash", "{}"), "done"],
            constrainedReply: #"{"wrong_field":"x"}"#)
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([RequiredArgTool()]))
        let t = await loop.run(user: "go")

        XCTAssertEqual(t.steps[0].toolCalls[0].argumentsJSON, "{}",
                       "fail-open: keep the original args when repair also fails the schema")
        let calls = await gen.recordedConstrainedCalls()
        XCTAssertEqual(calls, 1, "repair should have been attempted exactly once")
    }

    func testConstrainDisabledSkipsRepair() async {
        let gen = RepairMockGenerator(
            freeResponses: [hermesCall("bash", "{}"), "done"],
            constrainedReply: #"{"command":"x"}"#)
        let loop = AgentLoop(
            generator: gen, tools: ToolRegistry([RequiredArgTool()]), constrainToolArgs: false)
        let t = await loop.run(user: "go")

        XCTAssertEqual(t.steps[0].toolCalls[0].argumentsJSON, "{}", "repair must be off when disabled")
        let calls = await gen.recordedConstrainedCalls()
        XCTAssertEqual(calls, 0)
    }

    func testReasoningIsStrippedFromFinalAnswer() async {
        let gen = MockGenerator(responses: [
            "<think>2+2 is basic arithmetic, the result is 4.</think>The answer is 4.",
        ])
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([StubTool()]))
        let t = await loop.run(user: "What is 2+2?")

        XCTAssertEqual(t.finalText, "The answer is 4.", "reasoning must not leak into the final answer")
        XCTAssertEqual(t.steps[0].assistantText, "The answer is 4.")
    }

    func testReasoningIsStrippedFromToolCallStepButRawIsFedBack() async {
        let gen = MockGenerator(responses: [
            "<think>I should run the command first.</think>Checking.\n"
                + hermesCall("bash", #"{"command":"echo hi"}"#),
            "<think>The output looks right.</think>Done.",
        ])
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([StubTool(reply: "hi")]))
        let t = await loop.run(user: "go")

        // Display text is stripped of reasoning on both the tool step and the final.
        XCTAssertEqual(t.steps[0].assistantText, "Checking.")
        XCTAssertEqual(t.finalText, "Done.")
        // But the raw assistant turn (with reasoning) is preserved in history so
        // the model keeps its own context.
        XCTAssertTrue(
            t.messages.contains {
                $0["role"] == "assistant" && ($0["content"] ?? "").contains("<think>")
            },
            "raw model output (including reasoning) must remain in the message history")
    }

    func testMultipleReasoningBlocksAreAllStripped() async {
        // Small local models can emit several reasoning blocks in one turn;
        // every block must be stripped from the displayed answer, not just the
        // first (the shared parser strips only the first block per call).
        let gen = MockGenerator(responses: [
            "<think>first thought</think>Part one. <think>second thought</think>Part two.",
        ])
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([StubTool()]))
        let t = await loop.run(user: "go")

        XCTAssertEqual(t.finalText, "Part one. Part two.")
        XCTAssertFalse(t.finalText.contains("thought"), "no reasoning block may leak")
    }

    func testContinuationCarriesPriorConversation() async {
        // First turn establishes context; the second turn continues from the
        // prior transcript's messages and must see that history (and not
        // re-inject the tool system turn).
        let gen1 = MockGenerator(responses: ["First answer."])
        let loop = AgentLoop(generator: gen1, tools: ToolRegistry([StubTool()]))
        let t1 = await loop.run(user: "first task")
        XCTAssertEqual(t1.finalText, "First answer.")
        let firstCount = t1.messages.count

        let gen2 = MockGenerator(responses: ["Second answer."])
        let loop2 = AgentLoop(generator: gen2, tools: ToolRegistry([StubTool()]))
        let t2 = await loop2.run(user: "second task", priorMessages: t1.messages)

        XCTAssertEqual(t2.finalText, "Second answer.")
        // The second run was seeded with the prior messages plus the new user
        // turn and the assistant reply, so it strictly grows the history.
        XCTAssertGreaterThan(t2.messages.count, firstCount)
        XCTAssertTrue(
            t2.messages.contains { ($0["content"] ?? "").contains("first task") },
            "continuation must retain the prior user turn")
        XCTAssertEqual(t1.messages.last, ["role": "assistant", "content": "First answer."],
            "a final answer must stay in the history the next turn sees")
        XCTAssertTrue(
            t2.messages.contains { ($0["content"] ?? "").contains("second task") },
            "continuation must include the new user turn")
        // Exactly one tool system turn (not re-injected on continuation).
        let systemTurns = t2.messages.filter { $0["role"] == "system" }.count
        XCTAssertLessThanOrEqual(systemTurns, 1, "tool system turn must not be duplicated")
    }

    func testPermissionBoxIsRereadAfterApprovedPromotionInSameTurn() async {
        let box = PermissionBox(mode: .plan, deny: ["bash"])
        let gate = LoopQuestionGate([UserAnswer(optionIndex: 0)])
        let calls = hermesCall("request_execute", #"{"summary":"Write it"}"#)
            + hermesCall("write_file", #"{"command":"content"}"#)
        let loop = AgentLoop(
            generator: MockGenerator(responses: [calls, "done"]),
            tools: ToolRegistry([
                RequestExecuteTool(box: box, gate: gate),
                StubTool(name: "write_file", reply: "WROTE", isFileEdit: true),
            ]),
            permission: PermissionPolicy(mode: .plan, deny: ["bash"]),
            permissionBox: box)
        let transcript = await loop.run(user: "go")
        XCTAssertEqual(transcript.steps[0].toolCalls[1].result.content, "WROTE")
        XCTAssertFalse(transcript.steps[0].toolCalls[1].result.content.contains("Permission denied"))
        XCTAssertTrue(box.policy.deny.contains("bash"))
    }

    func testDeclinedPromotionKeepsLaterSameTurnEditDenied() async {
        let box = PermissionBox(mode: .plan)
        let gate = LoopQuestionGate([UserAnswer(optionIndex: 2)])
        let calls = hermesCall("request_execute", #"{"summary":"Write it"}"#)
            + hermesCall("write_file", #"{"command":"content"}"#)
        let loop = AgentLoop(
            generator: MockGenerator(responses: [calls, "done"]),
            tools: ToolRegistry([
                RequestExecuteTool(box: box, gate: gate),
                StubTool(name: "write_file", reply: "WROTE", isFileEdit: true),
            ]),
            permission: PermissionPolicy(mode: .plan),
            permissionBox: box)
        let transcript = await loop.run(user: "go")
        XCTAssertTrue(transcript.steps[0].toolCalls[1].result.content.contains("Permission denied"))
        XCTAssertEqual(box.effective, .plan)
    }

    func testAdaptiveDeniedThenPromotesThenAllowsEdit() async {
        let box = PermissionBox(mode: .adaptive)
        let gate = LoopQuestionGate([])
        let generator = MockGenerator(responses: [
            hermesCall("write_file", #"{"command":"first"}"#),
            hermesCall("request_execute", #"{"summary":"Ready"}"#),
            hermesCall("write_file", #"{"command":"second"}"#),
            "done",
        ])
        let loop = AgentLoop(
            generator: generator,
            tools: ToolRegistry([
                RequestExecuteTool(box: box, gate: gate),
                StubTool(name: "write_file", reply: "WROTE", isFileEdit: true),
            ]),
            permission: PermissionPolicy(mode: .plan),
            permissionBox: box)
        let transcript = await loop.run(user: "go")
        XCTAssertTrue(transcript.steps[0].toolCalls[0].result.content.contains("request_execute"))
        XCTAssertEqual(transcript.steps[2].toolCalls[0].result.content, "WROTE")
        XCTAssertEqual(gate.count, 0)
    }

    /// The runaway guard must not treat a post-promotion retry as a loop. A model
    /// denied `write_file(X)` in planning naturally re-emits the IDENTICAL call
    /// once promoted; if the denial poisoned the signature cache that retry is
    /// silently dropped, `freshCalls` empties, and the run ends having changed
    /// nothing. Observed end-to-end on gemma-4-12b-agentic before the posture was
    /// folded into the signature. Note the args here are byte-identical - the
    /// neighbouring test varies them, which is why it never caught this.
    func testIdenticalCallRetriedAfterPromotionIsNotDedupedAsALoop() async {
        let box = PermissionBox(mode: .adaptive)
        let args = #"{"path":"note.txt","content":"world"}"#
        let loop = AgentLoop(
            generator: MockGenerator(responses: [
                hermesCall("write_file", args),
                hermesCall("request_execute", #"{"summary":"Ready"}"#),
                hermesCall("write_file", args),
                "done",
            ]),
            tools: ToolRegistry([
                RequestExecuteTool(box: box, gate: LoopQuestionGate([])),
                StubTool(name: "write_file", reply: "WROTE", isFileEdit: true),
            ]),
            permission: PermissionPolicy(mode: .plan),
            permissionBox: box)
        let transcript = await loop.run(user: "go")

        XCTAssertTrue(
            transcript.steps[0].toolCalls[0].result.isError,
            "the planning-phase write must be denied")
        XCTAssertEqual(
            transcript.steps[2].toolCalls.first?.result.content, "WROTE",
            "the identical write must actually run after promotion, not be dropped as a repeat")
        XCTAssertEqual(box.effective, .acceptEdits)
    }

    func testAskUserAnswerReachesTranscriptAndLoopContinues() async {
        let gate = LoopQuestionGate([UserAnswer(text: "SQLite", optionIndex: 0)])
        let loop = AgentLoop(
            generator: MockGenerator(responses: [
                hermesCall("ask_user", #"{"question":"Which store?","options":["SQLite"]}"#),
                "I used SQLite.",
            ]),
            tools: ToolRegistry([AskUserTool(gate: gate)]),
            permission: PermissionPolicy(mode: .plan))
        let transcript = await loop.run(user: "choose")
        XCTAssertEqual(transcript.finalText, "I used SQLite.")
        XCTAssertTrue(transcript.messages.contains {
            $0["role"] == "user"
                && ($0["content"] ?? "").contains("Tool result (ask_user):")
                && ($0["content"] ?? "").contains("SQLite")
        })
    }

    func testRegistrySpecsPreserveOrderAndDedupe() {
        let reg = ToolRegistry([
            StubTool(name: "read"),
            StubTool(name: "bash"),
            StubTool(name: "read"),  // duplicate ignored
        ])
        let specs = reg.specs()
        XCTAssertEqual(specs.map(\.name), ["read", "bash"])
        XCTAssertNotNil(reg.tool(named: "bash"))
        XCTAssertNil(reg.tool(named: "missing"))
    }

    // MARK: - Unknown tool name: grammar-constrained re-pick
    //
    // A model trained on another harness's vocabulary names the right capability
    // with the wrong word. Two layers handle it, cheapest first: deterministic
    // normalization, then a constrained re-pick against an enum of the offered
    // names. These tests pin the layering, not just the outcome - a re-pick that
    // fires when normalization already had the answer costs a whole generation.

    func testUnresolvableNameIsRepairedByConstrainedRepick() async {
        // "ReadTheFile" is not a casing/separator/alias variant of "read_file",
        // so no deterministic rule can bridge it and the re-pick must run.
        let gen = RepairMockGenerator(
            freeResponses: [hermesCall("ReadTheFile", "{}"), "done"],
            constrainedReply: #"{"tool":"read_file"}"#)
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([StubTool(name: "read_file")]))
        let t = await loop.run(user: "go")

        let inv = t.steps[0].toolCalls[0]
        XCTAssertEqual(inv.name, "read_file", "the unknown name must resolve to the offered tool")
        XCTAssertFalse(inv.result.isError, "the tool should actually run, not report unknown")
        let calls = await gen.recordedConstrainedCalls()
        XCTAssertEqual(calls, 1, "the constrained re-pick should fire exactly once")
    }

    func testAliasResolvesWithoutSpendingAGeneration() async {
        // `Read` -> `read_file` is in the deterministic alias table, so the cheap
        // layer must settle it and the model must NOT be asked to re-pick.
        let gen = RepairMockGenerator(
            freeResponses: [hermesCall("Read", "{}"), "done"],
            constrainedReply: #"{"tool":"SHOULD_NOT_BE_USED"}"#)
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([StubTool(name: "read_file")]))
        let t = await loop.run(user: "go")

        XCTAssertEqual(t.steps[0].toolCalls[0].name, "read_file")
        let calls = await gen.recordedConstrainedCalls()
        XCTAssertEqual(calls, 0, "a deterministic alias must not cost a repair pass")
    }

    func testKnownNameSkipsTheRepick() async {
        let gen = RepairMockGenerator(
            freeResponses: [hermesCall("read_file", "{}"), "done"],
            constrainedReply: #"{"tool":"SHOULD_NOT_BE_USED"}"#)
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([StubTool(name: "read_file")]))
        let t = await loop.run(user: "go")

        XCTAssertEqual(t.steps[0].toolCalls[0].name, "read_file")
        let calls = await gen.recordedConstrainedCalls()
        XCTAssertEqual(calls, 0, "an offered name must not trigger a re-pick")
    }

    func testFailOpenWhenRepickDoesNotNameAnOfferedTool() async {
        // The constrained pass returns a name outside the offered set. Keep the
        // original and let the "unknown tool" observation reach the model, which
        // is the conventional recovery signal - never dispatch a guess.
        let gen = RepairMockGenerator(
            freeResponses: [hermesCall("ReadTheFile", "{}"), "done"],
            constrainedReply: #"{"tool":"not_a_real_tool"}"#)
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([StubTool(name: "read_file")]))
        let t = await loop.run(user: "go")

        let inv = t.steps[0].toolCalls[0]
        XCTAssertEqual(inv.name, "ReadTheFile", "an unusable re-pick must not rename the call")
        XCTAssertTrue(inv.result.isError)
        XCTAssertTrue(inv.result.content.contains("unknown tool"))
    }

    func testRepickIsDisabledWithConstrainToolArgsOff() async {
        let gen = RepairMockGenerator(
            freeResponses: [hermesCall("ReadTheFile", "{}"), "done"],
            constrainedReply: #"{"tool":"read_file"}"#)
        let loop = AgentLoop(
            generator: gen, tools: ToolRegistry([StubTool(name: "read_file")]),
            constrainToolArgs: false)
        let t = await loop.run(user: "go")

        XCTAssertEqual(t.steps[0].toolCalls[0].name, "ReadTheFile")
        let calls = await gen.recordedConstrainedCalls()
        XCTAssertEqual(calls, 0, "--no-constrain-args must opt out of the re-pick too")
    }

    func testCancelledRunDoesNotRunAToolApprovedAfterCancellation() async {
        let ran = RanFlag()
        let gen = MockGenerator(responses: [hermesCall("bash", #"{"command":"ls"}"#), "done"])
        let loop = AgentLoop(
            generator: gen, tools: ToolRegistry([FlagTool(flag: ran)]),
            permission: PermissionPolicy(mode: .ask), gate: ApproveAfterCancelGate())
        let task = Task { await loop.run(user: "go") }
        try? await Task.sleep(for: .milliseconds(200))
        task.cancel()
        let t = await task.value

        XCTAssertTrue(t.wasCancelled)
        XCTAssertFalse(ran.value, "a tool approved after Ctrl-C must not run")
    }

    func testCancelledTurnAnswersEveryUnrunToolCall() async {
        let two = hermesCall("bash", #"{"command":"a"}"#) + hermesCall("bash", #"{"command":"b"}"#)
        let gen = MockGenerator(responses: [two, "done"])
        let loop = AgentLoop(
            generator: gen, tools: ToolRegistry([StubTool()]),
            permission: PermissionPolicy(mode: .ask), gate: ApproveAfterCancelGate())
        let task = Task { await loop.run(user: "go") }
        try? await Task.sleep(for: .milliseconds(200))
        task.cancel()
        let t = await task.value

        let answers = t.messages.filter { $0["content"]?.hasPrefix("Tool result (bash)") == true }
        XCTAssertEqual(answers.count, 2, "each call needs a result: \(t.messages)")
    }

    func testProviderFailureEndsRunWithoutAFinalAnswer() async {
        let gen = MockGenerator(responses: [HarnessFailure.wrap("Codex CLI failed: boom")])
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([StubTool()]))
        let t = await loop.run(user: "go")

        XCTAssertEqual(t.failure, "Codex CLI failed: boom")
        XCTAssertEqual(t.finalText, "")
        XCTAssertTrue(t.steps.isEmpty)
    }

    func testAskModeWithoutATerminalSaysNoTerminal() async {
        let gen = MockGenerator(responses: [hermesCall("bash", #"{"command":"ls"}"#), "done"])
        let loop = AgentLoop(
            generator: gen, tools: ToolRegistry([StubTool()]),
            permission: PermissionPolicy(mode: .ask))
        let t = await loop.run(user: "go")

        let result = t.steps[0].toolCalls[0].result
        XCTAssertTrue(result.isError)
        XCTAssertTrue(result.content.contains("no terminal"), result.content)
        XCTAssertFalse(result.content.contains("the user declined"))
    }

    func testToolArgumentsKeepSlashesUnescaped() async {
        let gen = MockGenerator(responses: [hermesCall("bash", #"{"command":"ls /tmp/a"}"#), "done"])
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([StubTool()]))
        let t = await loop.run(user: "go")

        XCTAssertEqual(t.steps[0].toolCalls[0].argumentsJSON, #"{"command":"ls /tmp/a"}"#)
    }

    func testThinkingEscalatesOnlyAfterToolError() async {
        let gen = EscalationMockGenerator(responses: [
            hermesCall("edit_file", #"{"command":"bad"}"#),
            hermesCall("edit_file", #"{"command":"good"}"#),
            "fixed",
        ])
        let loop = AgentLoop(generator: gen, tools: ToolRegistry([FailsOnceEditTool()]))
        let t = await loop.run(user: "fix it")

        XCTAssertEqual(t.finalText, "fixed")
        let flags = await gen.recordedEscalations()
        XCTAssertEqual(flags, [false, true, false])
    }

    func testThinkingEscalationCanBeDisabled() async {
        let gen = EscalationMockGenerator(responses: [
            hermesCall("edit_file", #"{"command":"bad"}"#),
            "done",
        ])
        let loop = AgentLoop(
            generator: gen, tools: ToolRegistry([FailsOnceEditTool()]),
            escalateThinkingOnError: false)
        _ = await loop.run(user: "fix it")

        let flags = await gen.recordedEscalations()
        XCTAssertEqual(flags, [false, false])
    }
}

private actor EscalationMockGenerator: HarnessGenerator {
    nonisolated let toolFormat: ToolCalling.ToolFormat = .hermes
    private let responses: [String]
    private var idx = 0
    private var escalations: [Bool] = []

    init(responses: [String]) { self.responses = responses }

    func complete(messages: [[String: String]]) async -> String {
        defer { idx += 1 }
        return idx < responses.count ? responses[idx] : "done"
    }

    func complete(
        messages: [[String: String]],
        constrainingToolNames toolNames: [String],
        escalateThinking: Bool
    ) async -> String {
        escalations.append(escalateThinking)
        return await complete(messages: messages)
    }

    func recordedEscalations() async -> [Bool] { escalations }
}
