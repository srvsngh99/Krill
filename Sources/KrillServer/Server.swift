import Foundation
@preconcurrency import NIOCore
@preconcurrency import NIOPosix
@preconcurrency import NIOHTTP1
import Logging
import KrillCore
import KrillEngine
import KrillRegistry
import KrillSampler
import KrillTooling
import KrillHarness
import KrillObs

/// Krill HTTP server providing OpenAI-compatible and Ollama-compatible endpoints.
///
/// Endpoints:
///   POST /v1/chat/completions   - OpenAI chat API (streaming SSE)
///   GET  /v1/models             - OpenAI models list
///   POST /api/chat              - Ollama compatibility
///   POST /api/generate          - Ollama compatibility
///   GET  /api/tags              - Ollama model list
///   GET  /healthz               - Health check
public final class KrillServer: Sendable {
    private let host: String
    private let port: Int
    /// LRU pool of resident engines (follow-up #8 Stage A). Replaces the
    /// former single `engine` reference so `MAX_LOADED_MODELS > 1` works.
    private let engines: EngineRegistry
    /// Synchronously-readable active-engine mirror for display endpoints.
    private let activeRef: ActiveEngineRef
    /// The base (possibly unloaded) engine used for display when nothing is
    /// resident — keeps `/healthz` etc. reporting "no model" cleanly.
    private let fallbackEngine: InferenceEngine
    private let registry: Registry
    private let compat: CompatMode
    private let embedEngine: EmbeddingEngine
    private let rerankEngine: RerankEngine
    private let decisionEngine: DecisionEngine
    private let auxKeepAlive: AuxKeepAlive
    private let embedDevice: EmbedDevice
    let autoRestartOnUpgrade: Bool
    private let logger = KrillLogging.makeLogger("krill.server")

    private let apiKey: String?
    private let corsOrigins: [String]
    private let defaultContextLimit: Int?
    let genQueue: GenerationQueue
    /// Shared agent-session table: every connection handler sees the same
    /// sessions, so a phone can reconnect from a new connection and resume.
    private let agentSessions = AgentSessionStore()

    public init(host: String = "127.0.0.1", port: Int = 57455,
                compat: CompatMode = .both,
                engines: EngineRegistry, activeRef: ActiveEngineRef,
                fallbackEngine: InferenceEngine, registry: Registry,
                embedEngine: EmbeddingEngine = EmbeddingEngine(),
                rerankEngine: RerankEngine = RerankEngine(),
                decisionEngine: DecisionEngine = DecisionEngine(),
                apiKey: String? = nil,
                corsOrigins: [String] = ["http://localhost", "http://127.0.0.1", "https://localhost"],
                defaultContextLimit: Int? = nil,
                numParallel: Int = 1, maxQueue: Int = 512,
                auxKeepAliveSeconds: Int = 300,
                embedDevice: EmbedDevice = .gpu,
                autoRestartOnUpgrade: Bool = true) {
        self.autoRestartOnUpgrade = autoRestartOnUpgrade
        self.auxKeepAlive = AuxKeepAlive(defaultSeconds: auxKeepAliveSeconds)
        self.embedDevice = embedDevice
        self.host = host
        self.port = port
        self.compat = compat
        self.apiKey = apiKey
        self.corsOrigins = corsOrigins
        self.engines = engines
        self.activeRef = activeRef
        self.fallbackEngine = fallbackEngine
        self.registry = registry
        self.embedEngine = embedEngine
        self.rerankEngine = rerankEngine
        self.decisionEngine = decisionEngine
        self.defaultContextLimit = defaultContextLimit
        self.genQueue = GenerationQueue(numParallel: numParallel, maxQueue: maxQueue)
    }

    internal static func _makeHTTPHandlerForTesting(
        engine: InferenceEngine,
        registry: Registry,
        compat: CompatMode = .both,
        embedEngine: EmbeddingEngine = EmbeddingEngine(),
        rerankEngine: RerankEngine = RerankEngine(),
        decisionEngine: DecisionEngine = DecisionEngine(),
        apiKey: String? = nil,
        maxBodySizeOverride: Int? = nil,
        trace: RequestTrace = RequestTrace()
    ) -> any ChannelHandler & Sendable {
        let activeRef = ActiveEngineRef(engine.isLoaded ? engine : nil)
        let engines = EngineRegistry(
            preloaded: engine.isLoaded ? engine : nil,
            preloadedName: engine.modelName,
            maxLoaded: 1, registry: registry,
            prefixCache: engine.prefixCache, activeRef: activeRef)
        return HTTPHandler(engines: engines, activeRef: activeRef,
                    fallbackEngine: engine, registry: registry, compat: compat,
                    embedEngine: embedEngine,
                    rerankEngine: rerankEngine,
                    decisionEngine: decisionEngine,
                    apiKey: apiKey,
                    genQueue: GenerationQueue(numParallel: 1, maxQueue: 512),
                    maxBodySizeOverride: maxBodySizeOverride,
                    trace: trace)
    }

    /// Start the HTTP server (blocks until shutdown).
    public func start() async throws {
        let group = MultiThreadedEventLoopGroup(numberOfThreads: System.coreCount)

        let bootstrap = ServerBootstrap(group: group)
            .serverChannelOption(.backlog, value: 256)
            .serverChannelOption(.socketOption(.so_reuseaddr), value: 1)
            .childChannelInitializer { channel in
                let trace = RequestTrace()
                return channel.pipeline.configureHTTPServerPipeline().flatMap {
                    channel.pipeline.addHandler(RequestLogHandler(trace: trace))
                }.flatMap {
                    channel.pipeline.addHandler(
                        HTTPHandler(engines: self.engines, activeRef: self.activeRef,
                                    fallbackEngine: self.fallbackEngine, registry: self.registry,
                                    compat: self.compat, embedEngine: self.embedEngine,
                                    rerankEngine: self.rerankEngine,
                                    decisionEngine: self.decisionEngine,
                                    auxKeepAlive: self.auxKeepAlive,
                                    embedDevice: self.embedDevice,
                                    apiKey: self.apiKey,
                                    corsOrigins: self.corsOrigins,
                                    defaultContextLimit: self.defaultContextLimit,
                                    genQueue: self.genQueue,
                                    agentSessions: self.agentSessions,
                                    trace: trace)
                    )
                }
            }
            .childChannelOption(.socketOption(.so_reuseaddr), value: 1)
            .childChannelOption(.maxMessagesPerRead, value: 1)

        let channel = try await bootstrap.bind(host: host, port: port).get()
        logger.info("Krill server listening on http://\(host):\(port)")
        _ = ProcessStats.startDate   // pin the process start before anything reads uptime
        Obs.emit("server_start", [
            ("version", .string(KrillVersion)), ("host", .string(host)), ("listen_port", .int(port)),
            ("compat", .string(compat.rawValue)), ("embed_device", .string(embedDevice.rawValue)),
            ("binary", .string(CommandLine.arguments.first.map { URL(fileURLWithPath: $0).path } ?? "")),
            ("auth", .bool(apiKey != nil)),
        ])
        print("Krill server listening on http://\(host):\(port)  (compat: \(compat.rawValue))")
        if compat.openAIEnabled {
            print("OpenAI API: http://\(host):\(port)/v1/chat/completions")
        }
        if compat.ollamaEnabled {
            print("Ollama API: http://\(host):\(port)/api/chat")
        }
        let anePackages = EmbedDeviceRouter.installedPackages(in: registry)
        let aneInstalled = !anePackages.isEmpty
        let effectiveEmbed = EmbedDeviceRouter.effective(
            setting: embedDevice, packageInstalled: aneInstalled, coreML: ANEPlatform.coreMLAvailable)
        print("Embeddings and rerank: embed_device = \(embedDevice.rawValue) -> \(effectiveEmbed.rawValue)"
              + (effectiveEmbed == .ane ? " (Neural Engine packages: \(anePackages.map { $0.directory.lastPathComponent }.joined(separator: ", ")))" : ""))
        if embedDevice == .ane, effectiveEmbed != .ane {
            let why = ANEPlatform.coreMLAvailable
                ? "no ANE package is installed (make ane-package; docs/ANE_EMBEDDER.md)" : "Core ML is unavailable here"
            let msg = "WARNING: embed_device = ane but \(why); embedding and rerank requests are served on the GPU."
            print(msg); logger.warning("\(msg)")
        }
        let uiHost = (host == "0.0.0.0" || host == "::") ? "localhost" : host
        print("Agent UI: http://\(uiHost):\(port)/ui")
        if host != "127.0.0.1", host != "localhost", let ts = Self.tailscaleIP() {
            print("Agent UI via Tailscale: http://\(ts):\(port)/ui  (open on your phone)")
        }
        if port == 57455 {
            print("Tip: 57455 is Krill's default port (\"KRILL\" on a keypad); it coexists with Ollama on 11434. For a drop-in Ollama replacement, run with --port 11434 (or set OLLAMA_HOST).")
        } else if port == 11434 {
            print("Note: 11434 is Ollama's default port; if Ollama is running this will conflict. Krill's own default is 57455.")
        }
        print("Press Ctrl+C to stop.")

        // WS-E: background auto-unload, now per model. Each resident model
        // carries its own keep-alive deadline; this tick evicts exactly those
        // whose deadline has passed and which are not in-flight, leaving other
        // resident models loaded. At MAX_LOADED_MODELS=1 this matches the
        // prior single-model behavior.
        let pool = engines
        let evictor = Task {
            var ticks = 0
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 10 * 1_000_000_000)
                ticks += 1
                if ticks % 8640 == 0 {   // once a day: age/size retention for logs and sessions
                    DispatchQueue.global(qos: .utility).async {
                        Retention.pruneIfDue(settings: Obs.settings, minInterval: 20 * 3600)
                    }
                }
                let evicted = await pool.evictExpired()
                if !evicted.isEmpty {
                    self.logger.info("[KrillServer] auto-unloaded \(evicted.count) idle model(s): \(evicted.joined(separator: ", "))")
                    for name in evicted {
                        Obs.emit("keepalive_unload", [("model", .string(name)), ("kind", .string("generation")),
                                                      ("rss_mb", .int(ProcessStats.physFootprintBytes() / 1_048_576))])
                    }
                }
                let auxEvicted = await self.auxKeepAlive.evictExpired(
                    embedEngine: self.embedEngine, rerankEngine: self.rerankEngine,
                    decisionEngine: self.decisionEngine)
                if !auxEvicted.isEmpty {
                    self.logger.info("[KrillServer] auto-unloaded idle embed/rerank/decide model(s): \(auxEvicted.map(\.name).joined(separator: ", "))")
                    for name in auxEvicted {
                        Obs.emit("keepalive_unload", [("model", .string(name.name)), ("kind", .string(name.kind)),
                                                      ("rss_mb", .int(ProcessStats.physFootprintBytes() / 1_048_576))])
                    }
                }
            }
        }
        defer { evictor.cancel() }

        // SIGINT / SIGTERM: stop accepting, drain in-flight requests for a bounded
        // grace period, unload, exit 0. See ShutdownSignals for why the default
        // disposition was not enough.
        ShutdownSignals.installDefaults()
        ShutdownSignals.setHandler { [self] sig in
            logger.info("[KrillServer] signal \(sig): shutting down")
            Obs.emit("shutdown_signal", [("signal", .int(Int(sig)))])
            print("Received signal \(sig); shutting down...")
            let grace = ShutdownSignals.graceSeconds()
            // Backstop that does not depend on the async runtime being responsive.
            DispatchQueue.global().asyncAfter(deadline: .now() + grace + 1) {
                ShutdownSignals.exitNow(0)
            }
            Task { await self.gracefulShutdown(channel: channel, evictor: evictor, grace: grace) }
        }

        let upgradeWatch = startUpgradeWatch(channel: channel, evictor: evictor)
        defer { upgradeWatch?.cancel() }

        try await channel.closeFuture.get()
        // The signal handler closes the listener itself and then drains, unloads and exits the
        // process; returning here would end `main` (and cut in-flight requests) before that.
        await ShutdownSignals.parkWhileShuttingDown()
        try await group.shutdownGracefully()
    }

    /// Stop accepting, let in-flight requests finish for up to `grace` seconds,
    /// unload what is resident, then exit 0. If requests are still running when
    /// the grace expires the unload is skipped (unloading under a live forward is
    /// the race), and the process still exits 0.
    func gracefulShutdown(channel: Channel, evictor: Task<Void, Never>, grace: Double,
                          finish: (@Sendable () -> Void)? = nil) async {
        evictor.cancel()
        try? await channel.close().get()          // listener closed: no new connections
        let queue = genQueue
        var drained = true
        if await ShutdownSignals.waitForDrain(grace: grace, pending: { await queue.pending }) {
            await engines.unloadAll()
            _ = embedEngine.unload()
            _ = rerankEngine.unload()
            _ = decisionEngine.unload()
        } else {
            drained = false
            logger.info("[KrillServer] shutdown grace expired with requests in flight; exiting without unload")
        }
        Obs.emit("server_stop", [
            ("version", .string(KrillVersion)), ("drained", .bool(drained)),
            ("uptime_s", .int(Int(ProcessStats.uptimeSeconds()))),
            ("requests", .int(ServerMetrics.shared.totalRequests)), ("errors", .int(ServerMetrics.shared.totalErrors)),
        ])
        Obs.shutdown()          // flush, then clear the unclean-exit marker
        if let finish { finish() } else { ShutdownSignals.exitNow(0) }
    }

    /// Best-effort Tailscale IPv4 of this machine, so the startup banner can
    /// print a phone-ready URL when serving beyond loopback. Never required:
    /// any failure (no binary, daemon down) just skips the hint.
    public static func tailscaleIP() -> String? {
        let candidates = [
            "/usr/local/bin/tailscale",
            "/opt/homebrew/bin/tailscale",
            "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
        ]
        guard let bin = candidates.first(where: { FileManager.default.fileExists(atPath: $0) })
        else { return nil }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: bin)
        proc.arguments = ["ip", "-4"]
        let out = Pipe()
        proc.standardOutput = out
        proc.standardError = Pipe()
        guard (try? proc.run()) != nil else { return nil }
        proc.waitUntilExit()
        guard proc.terminationStatus == 0 else { return nil }
        let text = String(decoding: out.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        let ip = text.split(separator: "\n").first?.trimmingCharacters(in: .whitespaces)
        return (ip?.isEmpty == false) ? ip : nil
    }
}

// MARK: - HTTP Handler

@preconcurrency
final class HTTPHandler: ChannelInboundHandler, @unchecked Sendable {
    typealias InboundIn = HTTPServerRequestPart
    typealias OutboundOut = HTTPServerResponsePart

    let engines: EngineRegistry
    let activeRef: ActiveEngineRef
    private let fallbackEngine: InferenceEngine
    /// Request-scoped engine resolved by ``routeGenerate(_:body:run:)`` before
    /// a generate handler runs (nil on non-generate paths). Set/read only on
    /// the channel's event loop, so single-channel-sequential access is safe.
    private var requestEngine: InferenceEngine?

    /// The engine the current handler acts on. Generate paths see the
    /// request-scoped resolved engine; everything else falls back to the
    /// active resident engine, then the (possibly unloaded) base. Keeping
    /// this a computed property lets every existing `engine.` read work
    /// unchanged after the single-engine → registry refactor.
    var engine: InferenceEngine { requestEngine ?? activeRef.current ?? fallbackEngine }

    /// The active resident engine for *display* endpoints (`/healthz`,
    /// `/v1/status`, `/api/ps`, `/metrics`): always the live active model,
    /// never the request-scoped one.
    private var displayEngine: InferenceEngine { activeRef.current ?? fallbackEngine }

    let registry: Registry
    private let compat: CompatMode
    private let embedEngine: EmbeddingEngine
    private let rerankEngine: RerankEngine
    private let decisionEngine: DecisionEngine
    private let auxKeepAlive: AuxKeepAlive
    private let embedDevice: EmbedDevice
    private let logger = KrillLogging.makeLogger("krill.http")

    /// Tower keep-alive clocks a request must hold: vision for images/video, audio for audio.
    private func towerControllers(for inputs: [EmbeddingInput]) -> [KeepAliveController] {
        var out: [KeepAliveController] = []
        if inputs.contains(where: { $0.usesVision }) { out.append(auxKeepAlive.vision) }
        if inputs.contains(where: { $0.usesAudio }) { out.append(auxKeepAlive.audio) }
        return out
    }
    /// Per-request facts shared with ``RequestLogHandler`` (model, tokens, queue wait, error).
    let trace: RequestTrace

    private let maxBodySize: Int
    private let apiKey: String?

    private var requestHead: HTTPRequestHead?
    private var body: ByteBuffer = ByteBuffer()

    private let corsOrigins: [String]
    private let defaultContextLimit: Int?
    let genQueue: GenerationQueue
    private var currentOrigin: String?
    /// Server-wide agent session table (shared across connections).
    let agentSessions: AgentSessionStore
    /// This connection's live SSE tail of an agent session's events, torn down
    /// on channel close so a dead phone connection never accumulates sinks.
    var agentEventsSub: (session: RemoteAgentSession, token: UUID, ping: RepeatedTask)?

    init(engines: EngineRegistry, activeRef: ActiveEngineRef,
         fallbackEngine: InferenceEngine, registry: Registry,
         compat: CompatMode = .both, embedEngine: EmbeddingEngine = EmbeddingEngine(),
         rerankEngine: RerankEngine = RerankEngine(),
         decisionEngine: DecisionEngine = DecisionEngine(),
         auxKeepAlive: AuxKeepAlive = AuxKeepAlive(defaultSeconds: 300),
         embedDevice: EmbedDevice = .gpu,
         apiKey: String? = nil,
         corsOrigins: [String] = ["http://localhost", "http://127.0.0.1", "https://localhost"],
         defaultContextLimit: Int? = nil,
         genQueue: GenerationQueue = GenerationQueue(numParallel: 1, maxQueue: 512),
         agentSessions: AgentSessionStore = AgentSessionStore(),
         maxBodySizeOverride: Int? = nil,
         trace: RequestTrace = RequestTrace()) {
        self.trace = trace
        self.engines = engines
        self.activeRef = activeRef
        self.fallbackEngine = fallbackEngine
        self.registry = registry
        self.compat = compat
        self.embedEngine = embedEngine
        self.rerankEngine = rerankEngine
        self.decisionEngine = decisionEngine
        self.auxKeepAlive = auxKeepAlive
        self.embedDevice = embedDevice
        self.apiKey = apiKey
        self.corsOrigins = corsOrigins
        self.defaultContextLimit = defaultContextLimit
        self.genQueue = genQueue
        self.agentSessions = agentSessions
        self.maxBodySize = maxBodySizeOverride ?? ServerLimits.maxBodySize
    }

    /// Tear down this connection's SSE subscription when the channel dies
    /// (phone locked, network switch, tab closed).
    func channelInactive(context: ChannelHandlerContext) {
        if let sub = agentEventsSub {
            sub.session.unsubscribe(sub.token)
            sub.ping.cancel()
            agentEventsSub = nil
        }
        context.fireChannelInactive()
    }

    /// Record activity for the per-model auto-unload; honors a per-request
    /// `keep_alive` override (seconds; nil=default, <0=pin, 0=evict-after) and
    /// applies it to the model this request is bound to (the request-scoped
    /// engine), so each resident model has its own idle deadline.
    private func touchKeepAlive(_ override: Int?) {
        let pool = engines
        let eng = engine
        Task { await pool.touch(eng, keepAlive: override) }
    }

    /// Resolve the `Access-Control-Allow-Origin` value for a request Origin.
    /// `*` in the allowlist (or no Origin header) yields `*`; an allowed
    /// Origin is echoed back; anything else gets no CORS grant.
    private func allowedOrigin(for origin: String?) -> String? {
        if corsOrigins.contains("*") { return "*" }
        guard let origin else { return nil }
        return corsOrigins.contains(origin) ? origin : nil
    }

    func corsHeaders() -> [(String, String)] {
        guard let ao = allowedOrigin(for: currentOrigin) else { return [] }
        return [
            ("Access-Control-Allow-Origin", ao),
            ("Access-Control-Allow-Methods", "GET, POST, DELETE, HEAD, OPTIONS"),
            ("Access-Control-Allow-Headers", "Content-Type, Authorization"),
            ("Vary", "Origin"),
        ]
    }

    /// Best-effort load of file bytes for a path. Returns nil if the path is
    /// nil or the read fails.
    static func loadDataIfPath(_ path: String?) -> Data? {
        guard let path else { return nil }
        return try? Data(contentsOf: URL(fileURLWithPath: path))
    }

    /// Load a request's decoded image temp files: the FIRST image (single-image
    /// runtimes) and the FULL ordered list (multi-image mllama). Delegates to
    /// ``DecodedMedia/loadImages()`` so the contract is tested in one place.
    static func loadImages(_ media: DecodedMedia?) -> (first: Data?, all: [Data]) {
        media?.loadImages() ?? (nil, [])
    }

    func channelRead(context: ChannelHandlerContext, data: NIOAny) {
        let part = unwrapInboundIn(data)

        switch part {
        case .head(let head):
            requestHead = head
            body.clear()
            currentOrigin = head.headers.first(name: "Origin")
            // Upgrade-watcher quiet period; liveness/status polls must not count as activity.
            if head.method != .GET || !["/healthz", "/v1/status"].contains(where: { head.uri.hasPrefix($0) }) {
                RequestActivity.note()
            }
            // OPTIONS stays open so CORS preflights (which cannot carry
            // credentials) succeed; /healthz stays open so liveness probes
            // (launchd, uptime monitors) keep working — it leaks nothing
            // beyond liveness and the active model name. The /ui shell (static
            // HTML/manifest/icon, no data) is open too: a phone browser cannot
            // send Authorization on a page load, so the page itself asks for
            // the key and sends it on every API call it makes.
            let requestPath = head.uri.split(separator: "?").first.map(String.init) ?? head.uri
            // "/" redirects to the UI shell, so a phone user typing just
            // host:port lands on the app instead of a bare API 401.
            let isUIShell = requestPath == "/ui" || requestPath.hasPrefix("/ui/")
                || (head.method == .GET && requestPath == "/")
            if head.method != .OPTIONS, requestPath != "/healthz", !isUIShell,
               !ServerSecurity.isAuthorized(
                    authorization: head.headers.first(name: "Authorization"),
                    apiKey: apiKey
               ) {
                sendJSON(
                    context: context,
                    status: .unauthorized,
                    body: ["error": "Unauthorized"],
                    extraHeaders: [("WWW-Authenticate", "Bearer")]
                )
                requestHead = nil
            }
        case .body(var buf):
            guard let head = requestHead else { return }
            let systemOne = head.method == .POST
                && head.uri.split(separator: "?", maxSplits: 1).first == Substring(SystemOneRequest.path)
            let limit = systemOne ? SystemOneRequest.maxBodySize : maxBodySize
            if buf.readableBytes > limit - body.readableBytes {
                if systemOne {
                    sendJSON(context: context, status: .payloadTooLarge,
                             body: ["error": "request body must not exceed 32 MiB"],
                             extraHeaders: [("Connection", "close")])
                } else {
                    let response = HTTPResponseHead(version: .http1_1, status: .payloadTooLarge)
                    context.write(wrapOutboundOut(.head(response)), promise: nil)
                    context.writeAndFlush(wrapOutboundOut(.end(nil)), promise: nil)
                }
                context.close(promise: nil)
                requestHead = nil
                return
            }
            body.writeBuffer(&buf)
        case .end:
            guard let head = requestHead else { return }
            handleRequest(context: context, head: head, body: body)
            requestHead = nil
        }
    }

    private func handleRequest(context: ChannelHandlerContext, head: HTTPRequestHead, body: ByteBuffer) {
        let path = head.uri.split(separator: "?").first.map(String.init) ?? head.uri

        // CORS preflight (WS-G / T3-1): answer any OPTIONS with the grant.
        if head.method == .OPTIONS {
            var headers = HTTPHeaders()
            for (k, v) in corsHeaders() { headers.add(name: k, value: v) }
            headers.add(name: "Content-Length", value: "0")
            let h = HTTPResponseHead(version: .http1_1, status: .noContent, headers: headers)
            context.write(wrapOutboundOut(.head(h)), promise: nil)
            context.writeAndFlush(wrapOutboundOut(.end(nil)), promise: nil)
            return
        }

        // The phone/web UI shell and the agent-session API (path-parameterized).
        if head.method == .GET, path == "/" {
            var headers = HTTPHeaders()
            headers.add(name: "Location", value: "/ui")
            headers.add(name: "Content-Length", value: "0")
            let h = HTTPResponseHead(version: .http1_1, status: .temporaryRedirect, headers: headers)
            context.write(wrapOutboundOut(.head(h)), promise: nil)
            context.writeAndFlush(wrapOutboundOut(.end(nil)), promise: nil)
            return
        }
        if path == "/ui" || path.hasPrefix("/ui/") {
            handleWebUI(context: context, method: head.method, path: path)
            return
        }
        if path == "/v1/agent/sessions" || path.hasPrefix("/v1/agent/") {
            handleAgentRoute(context: context, head: head, path: path, body: body)
            return
        }

        // Path-parameter routes (matched before the exact-match switch).
        if path.hasPrefix("/api/blobs/") {
            guard compat.ollamaEnabled else { return sendCompatDisabled(context: context, path: path) }
            handleBlob(context: context, method: head.method,
                       digest: String(path.dropFirst("/api/blobs/".count)), body: body)
            return
        }
        if head.method == .GET, path.hasPrefix("/v1/models/"),
           path != "/v1/models/load", path != "/v1/models/unload" {
            guard compat.openAIEnabled else { return sendCompatDisabled(context: context, path: path) }
            handleModelDetail(context: context, id: String(path.dropFirst("/v1/models/".count)))
            return
        }

        switch (head.method, path) {
        // OpenAI endpoints
        case (.POST, "/v1/chat/completions"):
            guard compat.openAIEnabled else { return sendCompatDisabled(context: context, path: path) }
            routeGenerate(context: context, body: body) { self.handleChatCompletions(context: $0, body: $1) }
        case (.POST, "/v1/completions"):
            guard compat.openAIEnabled else { return sendCompatDisabled(context: context, path: path) }
            routeGenerate(context: context, body: body) { self.handleCompletions(context: $0, body: $1) }
        case (.GET, "/v1/models"):
            guard compat.openAIEnabled else { return sendCompatDisabled(context: context, path: path) }
            handleModels(context: context)
        case (.POST, "/v1/rerank"):
            guard compat.openAIEnabled else {
                sendJSON(context: context, status: .notFound,
                         body: ["error": "Not found"])
                return
            }
            handleRerank(context: context, body: body)
        case (.POST, "/v1/decide"):
            guard compat.openAIEnabled else { return sendCompatDisabled(context: context, path: path) }
            handleDecide(context: context, body: body)
        case (.POST, "/v1/tune"):
            guard compat.openAIEnabled else { return sendCompatDisabled(context: context, path: path) }
            handleTune(context: context, body: body)
        case (.POST, SystemOneRequest.path):
            guard compat.ollamaEnabled else { return sendCompatDisabled(context: context, path: path) }
            handleSystemOne(context: context, body: body)
        case (.POST, "/v1/embeddings"):
            guard compat.openAIEnabled else { return sendCompatDisabled(context: context, path: path) }
            handleEmbeddings(context: context, body: body, style: .openAI)
        case (.POST, "/v1/messages"):
            guard compat.openAIEnabled else { return sendCompatDisabled(context: context, path: path) }
            routeGenerate(context: context, body: body) { self.handleAnthropicMessages(context: $0, body: $1) }
        case (.POST, "/v1/responses"):
            guard compat.openAIEnabled else { return sendCompatDisabled(context: context, path: path) }
            routeGenerate(context: context, body: body) { self.handleResponses(context: $0, body: $1) }

        // Model management (Krill-native, available in any compat mode)
        case (.POST, "/v1/models/load"):
            handleLoadModel(context: context, body: body)
        case (.POST, "/v1/models/unload"):
            handleUnloadModel(context: context)

        // Deep research (Krill-native): run the in-process DeepResearch loop over
        // the configured search backend (DuckDuckGo by default) and return a
        // cited answer. The shared capability every Krill client gets via the server.
        case (.POST, "/research"):
            routeGenerate(context: context, body: body) { self.handleResearch(context: $0, body: $1) }

        // Status
        case (.GET, "/v1/status"):
            handleStatus(context: context)

        // Model discovery: the pullable-model catalog
        case (.GET, "/v1/catalog"):
            handleCatalog(context: context)

        // Ollama endpoints
        case (.POST, "/api/chat"):
            guard compat.ollamaEnabled else { return sendCompatDisabled(context: context, path: path) }
            routeGenerate(context: context, body: body) { self.handleOllamaChat(context: $0, body: $1) }
        case (.POST, "/api/generate"):
            guard compat.ollamaEnabled else { return sendCompatDisabled(context: context, path: path) }
            routeGenerate(context: context, body: body) { self.handleOllamaGenerate(context: $0, body: $1) }
        case (.GET, "/api/tags"):
            guard compat.ollamaEnabled else { return sendCompatDisabled(context: context, path: path) }
            handleOllamaTags(context: context)

        // Ollama discovery (WS-A2)
        case (.GET, "/api/version"):
            guard compat.ollamaEnabled else { return sendCompatDisabled(context: context, path: path) }
            sendJSON(context: context, status: .ok, body: OllamaCompat.versionPayload())
        case (.GET, "/api/ps"):
            guard compat.ollamaEnabled else { return sendCompatDisabled(context: context, path: path) }
            handleOllamaPS(context: context)
        case (.POST, "/api/show"):
            guard compat.ollamaEnabled else { return sendCompatDisabled(context: context, path: path) }
            handleOllamaShow(context: context, body: body)
        case (.POST, "/api/embed"):
            guard compat.ollamaEnabled else { return sendCompatDisabled(context: context, path: path) }
            handleEmbeddings(context: context, body: body, style: .ollamaBatch)
        case (.POST, "/api/embeddings"):
            guard compat.ollamaEnabled else { return sendCompatDisabled(context: context, path: path) }
            handleEmbeddings(context: context, body: body, style: .ollamaLegacy)

        // Ollama lifecycle (WS-A3)
        case (.POST, "/api/pull"):
            guard compat.ollamaEnabled else { return sendCompatDisabled(context: context, path: path) }
            handleOllamaPull(context: context, body: body)
        case (.POST, "/api/create"):
            guard compat.ollamaEnabled else { return sendCompatDisabled(context: context, path: path) }
            handleOllamaCreate(context: context, body: body)
        case (.DELETE, "/api/delete"):
            guard compat.ollamaEnabled else { return sendCompatDisabled(context: context, path: path) }
            handleOllamaDelete(context: context, body: body)
        case (.POST, "/api/copy"):
            guard compat.ollamaEnabled else { return sendCompatDisabled(context: context, path: path) }
            handleOllamaCopy(context: context, body: body)

        // Health and metrics (always available)
        case (.GET, "/healthz"), (.GET, "/health"):
            sendJSON(context: context, status: .ok, body: [
                "status": "ok",
                "model_loaded": displayEngine.isLoaded,
                "model": displayEngine.modelName ?? "none",
                "family": displayEngine.family ?? "none"
            ])
        case (.GET, "/metrics"):
            handleMetrics(context: context)

        default:
            sendJSON(context: context, status: .notFound,
                     body: ["error": "Not found: \(head.method) \(path)"])
        }
    }

    // MARK: - Stage A: per-request engine routing

    /// Peek the requested model name from a generate request body without a
    /// full typed parse (`model`, then Ollama's `name` fallback).
    private func peekModel(_ body: ByteBuffer) -> String? {
        guard let json = parseJSON(body) else { return nil }
        if let m = json["model"] as? String, !m.isEmpty { return m }
        if let n = json["name"] as? String, !n.isEmpty { return n }
        return nil
    }

    /// Historically true for mlx-lm-sidecar MoE models so they were not loaded
    /// as a native ``InferenceEngine``. The sidecar is gone and every family
    /// (including all MoE families) is native, so nothing is bridge-routed; the
    /// hook is kept (always false) for the call site's routing guard.
    private func isBridgeRouted(_ name: String) -> Bool {
        return false
    }

    /// Resolve (route-or-load) the engine for the request's `model`, then run
    /// the generate handler with `requestEngine` set so it — and every
    /// `engine.` read inside it — acts on the right resident model.
    ///
    /// Routing rules (Stage A, "routing first"):
    /// - No `model` field, or a bridge-routed family ⇒ pin to the current
    ///   active engine (the handler's `requireModel`/bridge logic still runs).
    /// - Installed native model ⇒ `engines.activate` it (loading on demand,
    ///   evicting the LRU resident when at `MAX_LOADED_MODELS`), then run.
    ///   This supersedes the per-handler "not loaded" mismatch checks (now
    ///   removed) for installed models.
    /// - Named but NOT installed ⇒ preserve prior semantics: reject as a
    ///   mismatch (400) only when a *different* model is already loaded;
    ///   otherwise fall through so media-shape validation and the no-model
    ///   503 gate inside the handler still run (these must fire even with no
    ///   model loaded — see MultimodalEndpointsTests).
    ///
    /// Concurrency: each branch sets `requestEngine` and invokes `run` inside
    /// a single event-loop turn; the handler captures its engine into a local
    /// (`let eng = engine`) synchronously before spawning generation, so a
    /// later request on the same channel cannot retarget an in-flight one.
    private func routeGenerate(context: ChannelHandlerContext, body: ByteBuffer,
                               run: @escaping @Sendable (ChannelHandlerContext, ByteBuffer) -> Void) {
        let requested = peekModel(body)
        guard let requested, !isBridgeRouted(requested) else {
            requestEngine = activeRef.current
            run(context, body)
            return
        }
        if registry.hasModel(requested) {
            let el = context.eventLoop
            nonisolated(unsafe) let ctx = context
            Task {
                do {
                    let eng = try await engines.activate(name: requested)
                    el.execute {
                        self.requestEngine = eng
                        run(ctx, body)
                    }
                } catch let busy as EngineRegistry.PoolBusy {
                    el.execute {
                        self.sendJSON(context: ctx, status: .serviceUnavailable, body: [
                            "error": "All \(busy.maxLoaded) model slot(s) are loaded and busy; "
                                + "cannot load '\(requested)' right now. Raise KRILL_MAX_LOADED_MODELS "
                                + "to keep more models resident, then retry."])
                    }
                } catch {
                    let msg = String(describing: error).prefix(200)
                    el.execute {
                        self.sendJSON(context: ctx, status: .serviceUnavailable, body: [
                            "error": "Failed to load model '\(requested)': \(msg)"])
                    }
                }
            }
            return
        }
        // Named model is not installed.
        if let active = activeRef.current, active.isLoaded,
           let loaded = active.modelName, loaded != requested {
            sendJSON(context: context, status: .badRequest, body: [
                "error": "Requested model '\(requested)' is not loaded. Currently loaded: '\(loaded)'."
            ])
            return
        }
        requestEngine = activeRef.current
        run(context, body)
    }

    /// WS-E queue: acquire a generation slot, or return false having sent a
    /// 503. Callers must `leaveQueue()` (deferred) once done. Concurrent
    /// requests are queued up to `maxQueue`; beyond that they get 503 so the
    /// single-flight engine + prefix/KV caches are never entered in
    /// parallel.
    private func enterQueueOr503(_ ctx: ChannelHandlerContext,
                                 _ eventLoop: EventLoop,
                                 retaining eng: InferenceEngine? = nil) async -> Bool {
        // Register the in-flight hold on the resident engine BEFORE queueing
        // (PR #20 review P1, now per model via the registry): a request
        // accepted while the model is loaded must keep it loaded even while it
        // waits behind another request. retain() bumps both the eviction-
        // safety refcount and the model's own keep-alive in-flight count, so
        // neither LRU eviction nor idle eviction can unload the model in the
        // slot-handoff/queue-wait window and leave the resumed waiter
        // generating against an unloaded engine. Balanced by release() in the
        // catch below and in leaveQueue.
        if ShutdownSignals.isShuttingDown {
            sendJSONOnLoop(context: ctx, eventLoop: eventLoop, status: .serviceUnavailable,
                           body: ["error": "server is shutting down"])
            return false
        }
        await engines.retain(eng)
        do {
            let waitStart = DispatchTime.now().uptimeNanoseconds
            try await genQueue.enter()
            trace.addQueueWait(ms: Double(DispatchTime.now().uptimeNanoseconds &- waitStart) / 1e6)
            return true
        } catch {
            await engines.release(eng)     // rejected: balance the in-flight hold
            sendJSONOnLoop(context: ctx, eventLoop: eventLoop,
                           status: .serviceUnavailable,
                           body: ["error": "server busy: max queue exceeded (KRILL_MAX_QUEUE)"])
            return false
        }
    }

    private func leaveQueue(releasing eng: InferenceEngine? = nil) {
        let q = genQueue
        let pool = engines
        // Release the queue slot first so the next waiter resumes, then drop
        // this request's in-flight hold. Any queued waiter already holds its
        // own retain()-registered hold (taken before it queued), so the
        // model's in-flight count never transiently hits 0 during the handoff
        // and the evictor can't unload between requests (PR #20 review P1).
        Task { await q.leave(); await pool.release(eng) }
    }

    /// Slot acquire that just returns success/failure (for streaming paths
    /// whose 200 head is already on the wire, so a JSON 503 is impossible -
    /// the caller closes the stream with a terminal error instead).
    private func tryEnterQueue(retaining eng: InferenceEngine? = nil) async -> Bool {
        await engines.retain(eng)          // hold from acceptance (P1), per model
        do {
            let waitStart = DispatchTime.now().uptimeNanoseconds
            try await genQueue.enter()
            trace.addQueueWait(ms: Double(DispatchTime.now().uptimeNanoseconds &- waitStart) / 1e6)
            return true
        } catch {
            await engines.release(eng)     // rejected: balance the in-flight hold
            return false
        }
    }

    /// Run a generation through the engine's per-model ``BatchScheduler``
    /// (follow-up #8, Stage B wiring) so concurrent same-model requests can be
    /// coalesced into one batched forward. The scheduler returns the SAME
    /// `(stream, stats)` contract as ``InferenceEngine/generate(messages:...)``
    /// and itself falls through to the serial path for `KRILL_NUM_PARALLEL < 2`,
    /// ineligible families, multimodal, or seeded sampling, so this is a
    /// transparent swap for the direct `eng.generate(...)` call. If the engine
    /// is somehow not pooled, call it directly.
    private func runGenerate(
        _ eng: InferenceEngine,
        messages: [[String: String]],
        params: SamplingParams,
        maxTokens: Int,
        useSpeculative: Bool? = nil,
        usePrefixCache: Bool = true,
        imageData: Data? = nil,
        audioData: Data? = nil,
        contextLimit: Int? = nil,
        promptTemplateOverride: String? = nil,
        format: OutputFormat? = nil,
        imagesData: [Data] = [],
        wantLogprobs: Bool = false,
        topLogprobs: Int = 0,
        enableThinking: Bool? = nil,
        reasoningEffort: String? = nil
    ) async -> (stream: AsyncStream<TokenEvent>, stats: @Sendable () -> GenerationStats?) {
        trace.setModel(eng.modelName)
        let t = trace
        // Record token counts on the request trace when the handler reads the final stats.
        func traced(_ r: (stream: AsyncStream<TokenEvent>, stats: @Sendable () -> GenerationStats?))
            -> (stream: AsyncStream<TokenEvent>, stats: @Sendable () -> GenerationStats?) {
            // Streaming handlers may never read the stats themselves; the log handler asks for them
            // once the response has ended.
            t.setStatsProvider { r.stats().map { ($0.promptTokens, $0.generatedTokens, $0.prefillTime, $0.decodeTime) } }
            return (r.stream, {
                let st = r.stats()
                if let st {
                    t.setStats(prompt: st.promptTokens, completion: st.generatedTokens,
                               prefillSeconds: st.prefillTime, decodeSeconds: st.decodeTime)
                }
                return st
            })
        }
        if let sched = await engines.scheduler(for: eng) {
            // Current concurrency drives the load-adaptive spec/batch decision in
            // the scheduler (retain() already counted this request).
            let concurrency = await engines.inFlightCount(for: eng)
            return traced(await sched.submit(
                messages: messages, params: params, maxTokens: maxTokens,
                useSpeculative: useSpeculative, usePrefixCache: usePrefixCache,
                imageData: imageData, audioData: audioData,
                contextLimit: contextLimit, promptTemplateOverride: promptTemplateOverride,
                format: format, currentConcurrency: concurrency, imagesData: imagesData,
                wantLogprobs: wantLogprobs, topLogprobs: topLogprobs,
                enableThinking: enableThinking, reasoningEffort: reasoningEffort))
        }
        return traced(eng.generate(
            messages: messages, params: params, maxTokens: maxTokens,
            useSpeculative: useSpeculative, usePrefixCache: usePrefixCache,
            imageData: imageData, audioData: audioData,
            contextLimit: contextLimit, promptTemplateOverride: promptTemplateOverride,
            format: format, imagesData: imagesData,
            enableThinking: enableThinking, reasoningEffort: reasoningEffort,
            wantLogprobs: wantLogprobs, topLogprobs: topLogprobs))
    }

    /// Prompt-shaped convenience over ``runGenerate(_:messages:...)`` mirroring
    /// `InferenceEngine.generate(prompt:systemPrompt:...)`: it builds the same
    /// `[system?, user]` message list, so a prompt request is batched through
    /// the exact same scheduler path as a chat request.
    private func runGenerate(
        _ eng: InferenceEngine,
        prompt: String,
        systemPrompt: String? = nil,
        params: SamplingParams,
        maxTokens: Int,
        useSpeculative: Bool? = nil,
        usePrefixCache: Bool = true,
        imageData: Data? = nil,
        audioData: Data? = nil,
        contextLimit: Int? = nil,
        promptTemplateOverride: String? = nil,
        format: OutputFormat? = nil,
        imagesData: [Data] = [],
        wantLogprobs: Bool = false,
        topLogprobs: Int = 0,
        enableThinking: Bool? = nil,
        reasoningEffort: String? = nil
    ) async -> (stream: AsyncStream<TokenEvent>, stats: @Sendable () -> GenerationStats?) {
        var messages: [[String: String]] = []
        if let sys = systemPrompt {
            messages.append(["role": "system", "content": sys])
        }
        messages.append(["role": "user", "content": prompt])
        return await runGenerate(
            eng, messages: messages, params: params, maxTokens: maxTokens,
            useSpeculative: useSpeculative, usePrefixCache: usePrefixCache,
            imageData: imageData, audioData: audioData,
            contextLimit: contextLimit, promptTemplateOverride: promptTemplateOverride,
            format: format, imagesData: imagesData,
            wantLogprobs: wantLogprobs, topLogprobs: topLogprobs,
            enableThinking: enableThinking, reasoningEffort: reasoningEffort)
    }

    /// Apply a created model's Modelfile `PARAMETER` overrides (WS-C) as
    /// *defaults*: a value is taken from the Modelfile only when the request
    /// left that knob at its parse default, so an explicit client value
    /// still wins (matches Ollama's Modelfile-as-defaults semantics).
    private func applyModelParams(
        sampling: SamplingParams, maxTokens: Int, contextLimit: Int?
    ) -> (SamplingParams, Int, Int?) {
        guard let name = engine.modelName,
              let p = registry.getModel(name)?.overrides?.parameters,
              !p.isEmpty
        else { return (sampling, maxTokens, contextLimit) }

        var s = sampling
        var mt = maxTokens
        var ctx = contextLimit
        func f(_ k: String) -> Float? { p[k].flatMap { Float($0) } }
        func i(_ k: String) -> Int? { p[k].flatMap { Int($0) } }

        if s.temperature == 0.0, let v = f("temperature") { s.temperature = v }
        if s.topP == 1.0, let v = f("top_p") { s.topP = v }
        if s.topK == 0, let v = i("top_k") { s.topK = v }
        if s.repetitionPenalty == 1.0, let v = f("repeat_penalty") { s.repetitionPenalty = v }
        if s.minP == 0.0, let v = f("min_p") { s.minP = v }
        if s.presencePenalty == 0.0, let v = f("presence_penalty") { s.presencePenalty = v }
        if s.frequencyPenalty == 0.0, let v = f("frequency_penalty") { s.frequencyPenalty = v }
        if s.mirostat == 0, let v = i("mirostat") { s.mirostat = v }
        if let v = i("repeat_last_n") { s.repeatLastN = v }
        if ctx == nil, let v = i("num_ctx") { ctx = v }
        // A Modelfile's `num_predict` applies only when the REQUEST named no
        // ceiling. This used to compare against 512/2048 - the old per-dialect
        // defaults that stood in for "unspecified"; that sentinel is now
        // `TokenBudget.unlimited`, and asking the policy keeps the two in step.
        if TokenBudget.isDerived(mt), let v = i("num_predict"), v > 0 { mt = v }
        if s.seed == nil, let seed = i("seed") { s.seed = UInt64(max(0, seed)) }
        return (s, mt, ctx)
    }

    /// Apply a created model's Modelfile `SYSTEM` override (WS-C): if the
    /// loaded model has a system override and the request carries no system
    /// message, prepend it.
    private func applyModelSystemOverride(
        _ messages: [[String: String]]
    ) -> [[String: String]] {
        guard let name = engine.modelName,
              let sys = registry.getModel(name)?.overrides?.system,
              !sys.isEmpty,
              !messages.contains(where: { $0["role"] == "system" })
        else { return messages }
        return [["role": "system", "content": sys]] + messages
    }

    /// The loaded model's Modelfile `TEMPLATE` override (WS-C), if any.
    /// Passed to `engine.generate(promptTemplateOverride:)` so the engine
    /// renders the prompt with the author's Go text/template instead of
    /// the model's built-in chat template. `nil` when no override exists,
    /// leaving the default rendering path untouched.
    private func modelTemplateOverride() -> String? {
        guard let name = engine.modelName,
              let tmpl = registry.getModel(name)?.overrides?.template,
              !tmpl.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { return nil }
        return tmpl
    }

    /// 404 with a clear reason when an endpoint exists but its compat family
    /// is disabled by `--compat`. 404 (not 403) keeps client probing logic
    /// behaving as if the server simply doesn't speak that protocol.
    private func sendCompatDisabled(context: ChannelHandlerContext, path: String) {
        sendJSON(context: context, status: .notFound, body: [
            "error": "Endpoint \(path) is disabled in compat mode '\(compat.rawValue)'. Restart krill serve with --compat both."
        ])
    }

    /// Guard: returns false and sends 503 if no model is loaded or a swap is in progress.
    private func requireModel(context: ChannelHandlerContext) -> Bool {
        if engine.isSwapping {
            sendJSON(context: context, status: .serviceUnavailable, body: [
                "error": "Model swap in progress. Please retry shortly."
            ])
            return false
        }
        if engine.isLoaded { return true }
        sendJSON(context: context, status: .serviceUnavailable, body: [
            "error": "No model loaded. POST /v1/models/load to load one, or restart with --model."
        ])
        return false
    }

    // MARK: - Family-specific chat routing

    /// Route a chat request to a family-specific handler when the
    /// model family requires one.
    ///
    /// Returns `true` iff the request has been fully handled (a
    /// response was sent, or it was rejected with an error) and the
    /// caller must `return`. Returns `false` for "no special routing
    /// - fall through to the native dense engine path".
    ///
    /// WS3 consolidated the former per-handler
    /// `manifest.family == .qwen25vl` / `.moe` branches into this single
    /// point. Every family now routes to the native dense engine
    /// (`ModelAdapter.chatRouting == .denseEngine`), so this always returns
    /// false today; it is kept as the one place a future family-specific
    /// early-exit would live, driven by `ModelAdapter`.
    private func dispatchFamilyChat(
        context: ChannelHandlerContext,
        request: ServerChatRequest
    ) -> Bool {
        guard let model = request.requestedModel,
              let manifest = registry.getModel(model) else {
            return false
        }
        let adapter = ModelAdapter(family: manifest.family)
        switch adapter.chatRouting {
        case .denseEngine:
            // The single native path. Includes Qwen 2.5-VL (WS5 retired
            // its Python bridge) and every MoE family (Qwen 3 MoE,
            // Mixtral, Qwen2-MoE, OLMoE, DeepSeek-V2): a MoE manifest
            // loads through `loadModel` and runs on the native engine
            // like any other causal LM, so there is no family-specific
            // dispatch here anymore.
            return false
        }
    }

    // MARK: - OpenAI: POST /v1/chat/completions

    private func handleChatCompletions(context: ChannelHandlerContext, body: ByteBuffer) {
        guard let json = parseJSON(body) else {
            sendJSON(context: context, status: .badRequest, body: ["error": "Invalid JSON"])
            return
        }

        let request: ServerChatRequest
        do {
            request = try ServerParsing.openAIChatRequest(from: json)
        } catch let error as ServerRequestError {
            sendJSON(context: context, status: .badRequest, body: ["error": error.message])
            return
        } catch {
            sendJSON(context: context, status: .badRequest, body: ["error": "Invalid request"])
            return
        }

        // Family-specific routing: Qwen 2.5-VL goes to the VLM
        // bridge, MoE to the native runtime or the MoE bridge. One
        // dispatch point shared with the Ollama chat handler (see
        // `dispatchFamilyChat`). Runs before the model-loaded gate
        // so a bridge-backed family is not refused for "no model
        // loaded".
        if dispatchFamilyChat(context: context, request: request) {
            return
        }

        // Model selection is handled up front by `routeGenerate` (Stage A):
        // the requested model has already been routed-or-loaded (or 404'd if
        // not installed), so `engine` here is the right resident model.

        // Multimodal shape validation runs before model gate so it is
        // observable even when no model is loaded.
        do { try validateMediaShape(request.media) } catch let e as MediaDecodeError {
            sendJSON(context: context,
                     status: HTTPResponseStatus(statusCode: e.httpStatus),
                     body: ["error": e.message])
            return
        } catch {
            sendJSON(context: context, status: .badRequest, body: ["error": "Invalid media payload"])
            return
        }

        guard requireModel(context: context) else { return }
        touchKeepAlive(request.keepAlive)

        guard !request.messages.isEmpty else {
            sendJSON(context: context, status: .badRequest, body: ["error": "No valid messages"])
            return
        }

        // Multimodal: validate against loaded model and decode payloads.
        let decodedMedia: DecodedMedia?
        if request.media.isEmpty {
            decodedMedia = nil
        } else {
            do {
                decodedMedia = try decodeMediaForRequest(request.media)
            } catch let error as MediaDecodeError {
                sendJSON(
                    context: context,
                    status: HTTPResponseStatus(statusCode: error.httpStatus),
                    body: ["error": error.message]
                )
                return
            } catch {
                sendJSON(context: context, status: .internalServerError,
                         body: ["error": "Failed to decode media payload"])
                return
            }
        }

        if let media = decodedMedia, media.audioPath != nil,
           !engine.canUseNativeAudio {
            sendJSON(context: context, status: .badRequest,
                     body: ["error": "Audio input requires an audio-capable Gemma 4 checkpoint"])
            return
        }

        if !request.tools.isEmpty {
            handleToolChat(
                context: context, request: request,
                media: decodedMedia, style: .openAI)
            return
        }

        let genMessages = StructuredOutput.injectFormatSystem(
            into: applyModelSystemOverride(request.messages),
            format: request.responseFormat)

        let (effParams, effMax, effCtx) = applyModelParams(
            sampling: request.sampling.samplingParams,
            maxTokens: request.maxTokens,
            contextLimit: request.contextLimit ?? defaultContextLimit)
        if request.stream {
            handleStreamingCompletion(
                context: context, messages: genMessages,
                params: effParams, maxTokens: effMax,
                media: decodedMedia, responseFormat: request.responseFormat,
                contextLimit: effCtx, includeUsage: request.includeUsage,
                wantLogprobs: request.wantLogprobs, topLogprobs: request.topLogprobs,
                enableThinking: request.enableThinking, reasoningEffort: request.reasoningEffort)
        } else {
            handleNonStreamingCompletion(
                context: context, messages: genMessages,
                params: effParams, maxTokens: effMax,
                media: decodedMedia, responseFormat: request.responseFormat,
                contextLimit: effCtx,
                wantLogprobs: request.wantLogprobs, topLogprobs: request.topLogprobs,
                enableThinking: request.enableThinking, reasoningEffort: request.reasoningEffort)
        }
    }

    // MARK: - Anthropic: POST /v1/messages (WS-F)

    private func handleAnthropicMessages(context: ChannelHandlerContext, body: ByteBuffer) {
        guard let json = parseJSON(body) else {
            sendJSON(context: context, status: .badRequest, body: ["error": "Invalid JSON"])
            return
        }
        let p = AnthropicCompat.parse(json)
        guard requireModel(context: context) else { return }
        touchKeepAlive(nil)

        let toolFormat = ToolCalling.ToolFormat.forFamily(engine.family)
        // Inject uses the family (trained) format; PARSE uses the per-alias
        // override (forModel) + the offered tool names (pythonic fallback +
        // casing/params normalization). Captured as values for the closure.
        let parseFormat = ToolCalling.ToolFormat.forModel(engine.modelName, family: engine.family)
        let toolNames = p.tools.map { $0.name }
        var msgs = ToolCalling.injectToolSystem(
            into: p.messages, tools: p.tools, format: toolFormat)
        if p.thinking {
            msgs = StructuredOutput.injectFormatSystem(into: msgs, format: nil)
            msgs.insert(["role": "system",
                         "content": "Think step by step inside <thinking>...</thinking> before your final answer."],
                        at: 0)
        }
        let modelName = engine.modelName ?? p.model ?? "unknown"
        let eventLoop = context.eventLoop
        nonisolated(unsafe) let ctx = context
        let eng = engine
        let wantStream = p.stream
        let (params, maxTokens, ctxLimit) = applyModelParams(
            sampling: p.sampling.samplingParams, maxTokens: p.maxTokens,
            contextLimit: defaultContextLimit)

        Task {
            guard await self.enterQueueOr503(ctx, eventLoop, retaining: eng) else { return }
            defer { self.leaveQueue(releasing: eng) }
            let (tokenStream, getStats) = await self.runGenerate(eng,
                messages: msgs, params: params, maxTokens: maxTokens,
                contextLimit: ctxLimit,
                promptTemplateOverride: modelTemplateOverride())
            var full = ""
            for await ev in tokenStream { if ev.isEnd { break }; full += ev.text }

            // Split out <thinking> / <think> reasoning blocks before
            // any further processing. Anthropic clients carry the
            // captured text through the `thinking` field; Ollama and
            // OpenAI surfaces discard it.
            let (visible, thinking) = ReasoningParser.strip(full)
            // Only parse tool calls when the request actually offered tools
            // (no-tools turns must not misclassify ordinary JSON output as
            // an Anthropic tool_use block - see extractIfToolsOffered).
            let (calls, cleaned) = ToolCalling.extractIfToolsOffered(
                from: visible, hasTools: !p.tools.isEmpty, format: parseFormat,
                knownToolNames: toolNames, tools: p.tools)
            let stats = getStats()
            let inTok = stats?.promptTokens ?? 0
            let outTok = stats?.generatedTokens ?? 0

            if !wantStream {
                let resp = AnthropicCompat.response(
                    model: modelName, text: cleaned, toolCalls: calls,
                    thinking: thinking, inputTokens: inTok, outputTokens: outTok)
                self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop,
                                    status: .ok, body: resp)
                return
            }

            // Minimal but valid Anthropic SSE event sequence.
            self.writeOnLoop(ctx, .head(ServerResponseHeads.openAIStreaming(cors: self.corsHeaders())))
            func sse(_ event: String, _ obj: [String: Any]) {
                if let d = try? JSONSerialization.data(withJSONObject: obj),
                   let s = String(data: d, encoding: .utf8) {
                    self.writeRaw(ctx, "event: \(event)\ndata: \(s)\n\n")
                }
            }
            let msgId = "msg_\(UUID().uuidString.prefix(12))"
            sse("message_start", [
                "type": "message_start",
                "message": ["id": msgId, "type": "message", "role": "assistant",
                            "model": modelName, "content": [[String: Any]](),
                            "stop_reason": NSNull(),
                            "usage": ["input_tokens": inTok, "output_tokens": 0]],
            ])
            sse("ping", ["type": "ping"])
            if calls.isEmpty {
                sse("content_block_start", ["type": "content_block_start", "index": 0,
                    "content_block": ["type": "text", "text": ""]])
                sse("content_block_delta", ["type": "content_block_delta", "index": 0,
                    "delta": ["type": "text_delta", "text": cleaned]])
                sse("content_block_stop", ["type": "content_block_stop", "index": 0])
            } else {
                // Anthropic streaming tool_use: the block opens with an EMPTY
                // input, the JSON arguments arrive as input_json_delta(s), then
                // the block closes. Claude Code accumulates partial_json and
                // parses on content_block_stop - shipping the whole input inside
                // content_block_start (as we used to) leaves its tool input empty.
                for (i, c) in calls.enumerated() {
                    sse("content_block_start", ["type": "content_block_start", "index": i,
                        "content_block": ["type": "tool_use",
                                          "id": "toolu_\(UUID().uuidString.prefix(8))",
                                          "name": c.name, "input": [String: Any]()]])
                    sse("content_block_delta", ["type": "content_block_delta", "index": i,
                        "delta": ["type": "input_json_delta",
                                  "partial_json": c.argumentsJSON]])
                    sse("content_block_stop", ["type": "content_block_stop", "index": i])
                }
            }
            sse("message_delta", ["type": "message_delta",
                "delta": ["stop_reason": calls.isEmpty ? "end_turn" : "tool_use"],
                "usage": ["output_tokens": outTok]])
            sse("message_stop", ["type": "message_stop"])
            self.writeOnLoop(ctx, .end(nil), flush: true)
        }
    }

    // MARK: - OpenAI Responses: POST /v1/responses

    /// OpenAI Responses API. Codex (`wire_api = "responses"`) requires this
    /// surface (it dropped Chat Completions). Mirrors ``handleAnthropicMessages``:
    /// buffered generate, then format as the Responses shape (non-streaming
    /// body or the Responses SSE event sequence). Tool calls become
    /// `function_call` output items; text becomes a `message`/`output_text`
    /// item.
    private func handleResponses(context: ChannelHandlerContext, body: ByteBuffer) {
        guard let json = parseJSON(body) else {
            sendJSON(context: context, status: .badRequest, body: ["error": "Invalid JSON"])
            return
        }
        let p = ResponsesCompat.parse(json)
        guard requireModel(context: context) else { return }
        touchKeepAlive(nil)

        let toolFormat = ToolCalling.ToolFormat.forFamily(engine.family)
        // Inject = family format; PARSE = per-alias override + offered names.
        let parseFormat = ToolCalling.ToolFormat.forModel(engine.modelName, family: engine.family)
        let toolNames = p.tools.map { $0.name }
        let msgs = ToolCalling.injectToolSystem(
            into: p.messages, tools: p.tools, format: toolFormat)
        let modelName = engine.modelName ?? p.model ?? "unknown"
        let eventLoop = context.eventLoop
        nonisolated(unsafe) let ctx = context
        let eng = engine
        let wantStream = p.stream
        let createdAt = Int(Date().timeIntervalSince1970)
        let respId = "resp_\(UUID().uuidString.prefix(24))"
        let (params, maxTokens, ctxLimit) = applyModelParams(
            sampling: p.sampling.samplingParams, maxTokens: p.maxTokens,
            contextLimit: defaultContextLimit)

        Task {
            guard await self.enterQueueOr503(ctx, eventLoop, retaining: eng) else { return }
            defer { self.leaveQueue(releasing: eng) }
            let (tokenStream, getStats) = await self.runGenerate(eng,
                messages: msgs, params: params, maxTokens: maxTokens,
                contextLimit: ctxLimit,
                promptTemplateOverride: modelTemplateOverride())
            var full = ""
            for await ev in tokenStream { if ev.isEnd { break }; full += ev.text }

            let (visible, _) = ReasoningParser.strip(full)
            let (calls0, cleaned) = ToolCalling.extractIfToolsOffered(
                from: visible, hasTools: !p.tools.isEmpty, format: parseFormat,
                knownToolNames: toolNames, tools: p.tools)
            // Constrain auto tool-call arguments to the tool's schema (fixes the
            // empty-args "missing field cmd" loop codex hit on small models).
            let calls = await self.constrainToolArgs(
                calls0, tools: p.tools, baseMessages: msgs, eng: eng, contextLimit: ctxLimit)
            let stats = getStats()
            let inTok = stats?.promptTokens ?? 0
            let outTok = stats?.generatedTokens ?? 0

            if !wantStream {
                let resp = ResponsesCompat.response(
                    id: respId, model: modelName, text: cleaned, toolCalls: calls,
                    createdAt: createdAt, inputTokens: inTok, outputTokens: outTok)
                self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop,
                                    status: .ok, body: resp)
                return
            }

            // Streaming Responses event sequence. First cut emits the assembled
            // text / tool-args as single deltas (buffered, like the Anthropic
            // path); Codex tolerates chunk granularity. Token-incremental
            // deltas are a later enhancement.
            self.writeOnLoop(ctx, .head(ServerResponseHeads.openAIStreaming(cors: self.corsHeaders())))
            var seq = 0
            func sse(_ event: String, _ obj: [String: Any]) {
                var o = obj
                o["sequence_number"] = seq
                seq += 1
                if let d = try? JSONSerialization.data(withJSONObject: o),
                   let s = String(data: d, encoding: .utf8) {
                    self.writeRaw(ctx, "event: \(event)\ndata: \(s)\n\n")
                }
            }

            let output = ResponsesCompat.outputItems(
                messageId: "msg_\(UUID().uuidString.prefix(24))",
                text: cleaned, toolCalls: calls)

            let inProgress = ResponsesCompat.responseObject(
                id: respId, model: modelName, status: "in_progress",
                output: [], createdAt: createdAt, inputTokens: inTok, outputTokens: 0)
            sse("response.created", ["type": "response.created", "response": inProgress])
            sse("response.in_progress", ["type": "response.in_progress", "response": inProgress])

            for (idx, item) in output.enumerated() {
                let itemId = (item["id"] as? String) ?? "item_\(idx)"
                if (item["type"] as? String) == "function_call" {
                    let args = (item["arguments"] as? String) ?? "{}"
                    var added = item
                    added["arguments"] = ""
                    added["status"] = "in_progress"
                    sse("response.output_item.added", ["type": "response.output_item.added",
                        "output_index": idx, "item": added])
                    sse("response.function_call_arguments.delta",
                        ["type": "response.function_call_arguments.delta",
                         "item_id": itemId, "output_index": idx, "delta": args])
                    sse("response.function_call_arguments.done",
                        ["type": "response.function_call_arguments.done",
                         "item_id": itemId, "output_index": idx, "arguments": args])
                    sse("response.output_item.done", ["type": "response.output_item.done",
                        "output_index": idx, "item": item])
                } else {
                    let text = ((item["content"] as? [[String: Any]])?.first?["text"] as? String) ?? cleaned
                    var added = item
                    added["content"] = [Any]()
                    added["status"] = "in_progress"
                    sse("response.output_item.added", ["type": "response.output_item.added",
                        "output_index": idx, "item": added])
                    sse("response.content_part.added", ["type": "response.content_part.added",
                        "item_id": itemId, "output_index": idx, "content_index": 0,
                        "part": ["type": "output_text", "text": "", "annotations": [Any]()]])
                    sse("response.output_text.delta", ["type": "response.output_text.delta",
                        "item_id": itemId, "output_index": idx, "content_index": 0, "delta": text])
                    sse("response.output_text.done", ["type": "response.output_text.done",
                        "item_id": itemId, "output_index": idx, "content_index": 0, "text": text])
                    sse("response.content_part.done", ["type": "response.content_part.done",
                        "item_id": itemId, "output_index": idx, "content_index": 0,
                        "part": ["type": "output_text", "text": text, "annotations": [Any]()]])
                    sse("response.output_item.done", ["type": "response.output_item.done",
                        "output_index": idx, "item": item])
                }
            }

            sse("response.completed", ["type": "response.completed",
                "response": ResponsesCompat.responseObject(
                    id: respId, model: modelName, status: "completed",
                    output: output, createdAt: createdAt,
                    inputTokens: inTok, outputTokens: outTok)])
            self.writeOnLoop(ctx, .end(nil), flush: true)
        }
    }

    // MARK: - Tool/function calling (WS-D D1)

    private enum ToolChatStyle { case openAI, ollama }

    /// Buffered (non-token-streaming) generation for tool-enabled chat.
    /// Tool definitions are injected as a system turn; the completed text is
    /// scanned for tool-call sentinels and shaped into the OpenAI/Ollama
    /// `tool_calls` response. Honors `stream` by emitting the assembled
    /// result as a single well-formed SSE / NDJSON sequence (token-level
    /// tool-call deltas are Phase 4 per the parity plan).
    /// Two-pass argument constraint for AUTO tool calls. When the model emits a
    /// tool call whose arguments do not satisfy the tool's schema (e.g. empty
    /// `{}` missing a required field - the failure that dead-loops codex with
    /// "missing field cmd"), re-generate JUST the arguments under a grammar
    /// constrained to that tool's parameter schema and splice them in. One extra
    /// short greedy pass, ONLY for the bad-args case; fails open (keeps the
    /// original args) if the re-generation still does not satisfy the schema.
    /// Opt out with `KRILL_NO_TOOL_ARG_CONSTRAIN`.
    private func constrainToolArgs(
        _ calls: [ToolCalling.ParsedToolCall],
        tools: [ServerToolSpec],
        baseMessages: [[String: String]],
        eng: InferenceEngine,
        contextLimit: Int?
    ) async -> [ToolCalling.ParsedToolCall] {
        guard !calls.isEmpty, !tools.isEmpty,
              ProcessInfo.processInfo.environment["KRILL_NO_TOOL_ARG_CONSTRAIN"] == nil
        else { return calls }
        var out: [ToolCalling.ParsedToolCall] = []
        for call in calls {
            guard let tool = tools.first(where: { $0.name == call.name }),
                  !ToolCalling.argsSatisfySchema(
                      argumentsJSON: call.argumentsJSON, parametersJSON: tool.parametersJSON)
            else { out.append(call); continue }

            if ProcessInfo.processInfo.environment["KRILL_TOOL_DEBUG"] != nil {
                FileHandle.standardError.write(Data((
                    "[KRILL_TOOL_DEBUG] arg-constrain: tool=\(call.name) "
                    + "pass1_args=\(call.argumentsJSON) -> re-generating under schema\n").utf8))
            }
            let regen = baseMessages + [[
                "role": "user", "content": ToolCalling.argsRegenPrompt(tool: tool)]]
            let (stream, _) = await self.runGenerate(
                eng, messages: regen, params: .greedy, maxTokens: 256,
                contextLimit: contextLimit,
                promptTemplateOverride: modelTemplateOverride(),
                format: .jsonSchemaCompact(tool.parametersJSON))
            var raw = ""
            for await ev in stream { if ev.isEnd { break }; raw += ev.text }
            let (post, _) = ReasoningParser.strip(raw)
            let fixed = ToolCalling.parseArgsObject(post)
            let satisfied = fixed.map {
                ToolCalling.argsSatisfySchema(argumentsJSON: $0, parametersJSON: tool.parametersJSON)
            } ?? false
            if ProcessInfo.processInfo.environment["KRILL_TOOL_DEBUG"] != nil {
                FileHandle.standardError.write(Data((
                    "[KRILL_TOOL_DEBUG] arg-constrain: pass2_args=\(fixed ?? "<none>") "
                    + "satisfied=\(satisfied)\n").utf8))
            }
            if let fixed, satisfied {
                out.append(ToolCalling.ParsedToolCall(name: call.name, argumentsJSON: fixed))
            } else {
                out.append(call)  // fail open: keep the original args
            }
        }
        return out
    }

    private func handleToolChat(
        context: ChannelHandlerContext,
        request: ServerChatRequest,
        media: DecodedMedia?,
        style: ToolChatStyle
    ) {
        let toolFormat = ToolCalling.ToolFormat.forFamily(engine.family)
        // Inject = family (trained) format; PARSE = per-alias override + names.
        let parseFormat = ToolCalling.ToolFormat.forModel(engine.modelName, family: engine.family)
        let toolNames = request.tools.map { $0.name }
        // tool_choice routing: forced calls (.required / .function) are
        // grammar-CONSTRAINED to a valid {name,arguments} JSON (best-effort,
        // name-correct calls); .none suppresses tools; .auto uses the family
        // adapter unconstrained so the model can also answer in prose.
        let forcedSchema: String? = request.toolChoice.forcesCall
            ? ToolCalling.forcedToolCallSchema(tools: request.tools, choice: request.toolChoice)
            : nil
        let messages: [[String: String]]
        let constrainFormat: OutputFormat?
        if let schema = forcedSchema {
            messages = ToolCalling.injectForcedToolSystem(
                into: request.messages, tools: request.tools, choice: request.toolChoice)
            constrainFormat = .jsonSchemaCompact(schema)
        } else if request.toolChoice == .none {
            messages = request.messages           // tools available but suppressed
            constrainFormat = nil
        } else {
            messages = ToolCalling.injectToolSystem(
                into: request.messages, tools: request.tools, format: toolFormat)
            constrainFormat = nil
        }
        if ProcessInfo.processInfo.environment["KRILL_TOOL_DEBUG"] != nil {
            FileHandle.standardError.write(Data(
                "[KRILL_TOOL_DEBUG] family=\(engine.family ?? "nil") fmt=\(toolFormat) choice=\(request.toolChoice) constrained=\(forcedSchema != nil)\n".utf8))
        }
        let eventLoop = context.eventLoop
        nonisolated(unsafe) let ctx = context
        let eng = engine
        let (imageData, imagesData) = Self.loadImages(media)
        let audioData = Self.loadDataIfPath(media?.audioPath)
        let mediaCopy = media
        let modelName = engine.modelName ?? request.requestedModel ?? "unknown"
        let (params, maxTokens, toolCtx) = applyModelParams(
            sampling: request.sampling.samplingParams,
            maxTokens: request.maxTokens,
            contextLimit: request.contextLimit ?? defaultContextLimit)
        let wantStream = request.stream
        let started = CFAbsoluteTimeGetCurrent()

        Task {
            defer { mediaCopy?.cleanup() }
            guard await self.enterQueueOr503(ctx, eventLoop, retaining: eng) else { return }
            defer { self.leaveQueue(releasing: eng) }
            let (tokenStream, getStats) = await self.runGenerate(eng,
                messages: messages, params: params,
                maxTokens: maxTokens, imageData: imageData,
                audioData: audioData,
                contextLimit: toolCtx,
                promptTemplateOverride: modelTemplateOverride(),
                format: constrainFormat,
                imagesData: imagesData,
                wantLogprobs: request.wantLogprobs, topLogprobs: request.topLogprobs,
                enableThinking: request.enableThinking, reasoningEffort: request.reasoningEffort)

            // logprobs (docs/LOGPROBS_PLAN.md §3.3's tool-call note, extended
            // to the Ollama dialect in the 2026-09-30 follow-up): collected
            // the same way as the no-tools path, alongside (not instead of)
            // the whole-string `ReasoningParser.strip` this handler already
            // uses for tool-call extraction below - `full` (used for
            // tool-call parsing) is untouched; the aggregator's own filtered
            // text is used only to decide which tokens' entries survive.
            let wantLogprobs = request.wantLogprobs
            let logprobsAgg = wantLogprobs ? LogprobsAggregator(engine: eng, enabled: true) : nil
            var full = ""
            for await event in tokenStream {
                if event.isEnd { break }
                full += event.text
                _ = logprobsAgg?.consume(event)
            }
            _ = logprobsAgg?.finish()
            if ProcessInfo.processInfo.environment["KRILL_TOOL_DEBUG"] != nil {
                FileHandle.standardError.write(Data(
                    "[KRILL_TOOL_DEBUG] raw=<<<\(full)>>>\n".utf8))
            }
            // Strip reasoning blocks (<thinking> / <think>) before
            // tool-call extraction so a model that wraps its tool
            // call in a reasoning preamble still yields the call.
            let (postReasoning, _) = ReasoningParser.strip(full)
            var calls: [ToolCalling.ParsedToolCall]
            let cleaned: String
            if forcedSchema != nil {
                // Constrained output is a bare {name,arguments} JSON object.
                if let c = ToolCalling.parseForcedToolCall(postReasoning) {
                    calls = [c]; cleaned = ""
                } else {
                    // tool_choice forced a call but the (schema-constrained)
                    // output did not parse as one - e.g. the compact mask fell
                    // open on a tokenizer lacking a bare value-start piece. Log
                    // it unconditionally so the failed forcing is never silent;
                    // the client gets the prose with no tool_calls.
                    calls = []; cleaned = postReasoning
                    FileHandle.standardError.write(Data((
                        "[Krill] tool_choice forced a call but the constrained "
                        + "output did not parse as {name,arguments}; returning "
                        + "content with no tool_calls.\n").utf8))
                }
            } else if request.toolChoice == .none {
                calls = []; cleaned = postReasoning   // tools suppressed
            } else {
                (calls, cleaned) = ToolCalling.extractToolCalls(
                    from: postReasoning, format: parseFormat,
                    knownToolNames: toolNames, tools: request.tools)
                // Constrain auto tool-call arguments to the tool's schema so a
                // small model cannot emit empty/invalid args (which dead-loop
                // strict agents like codex).
                calls = await self.constrainToolArgs(
                    calls, tools: request.tools, baseMessages: messages,
                    eng: eng, contextLimit: toolCtx)
            }
            let stats = getStats()
            let totalNs = Int64((CFAbsoluteTimeGetCurrent() - started) * 1_000_000_000)

            let response: [String: Any]
            switch style {
            case .openAI:
                var message: [String: Any] = ["role": "assistant"]
                if calls.isEmpty {
                    message["content"] = cleaned
                } else {
                    message["content"] = NSNull()
                    message["tool_calls"] = ToolCalling.openAIToolCalls(calls)
                }
                // Tool-call logprobs parity (2026-09-30) - see
                // `toolChatLogprobsJSON`'s doc comment and docs/LOGPROBS_
                // PLAN.md's "Tool-call logprobs (2026-09-30)" section for the
                // full sourcing on why a tool_calls turn gets a real
                // `{content: null, refusal: null}` logprobs object rather
                // than a bare `logprobs: null`.
                let choiceLogprobs = toolChatLogprobsJSON(
                    wantLogprobs: wantLogprobs, hasToolCalls: !calls.isEmpty,
                    content: logprobsAgg?.entries ?? [])
                response = [
                    "id": "chatcmpl-\(UUID().uuidString.prefix(8))",
                    "object": "chat.completion",
                    "created": Int(Date().timeIntervalSince1970),
                    "model": modelName,
                    "choices": [[
                        "index": 0,
                        "message": message,
                        // "length" is the OpenAI signal for a reply cut off at
                        // the ceiling. Clients (Krill's own hosted generator
                        // included) rely on it to tell truncation from a
                        // finished answer, so it must reflect the real stop
                        // reason rather than always claiming "stop".
                        "finish_reason": calls.isEmpty
                            ? (stats?.hitTokenLimit == true ? "length" : "stop")
                            : "tool_calls",
                        "logprobs": choiceLogprobs,
                    ]],
                    "usage": [
                        "prompt_tokens": stats?.promptTokens ?? 0,
                        "completion_tokens": stats?.generatedTokens ?? 0,
                        "total_tokens": (stats?.promptTokens ?? 0) + (stats?.generatedTokens ?? 0),
                    ],
                ]
            case .ollama:
                var message: [String: Any] = ["role": "assistant",
                                              "content": calls.isEmpty ? cleaned : ""]
                if !calls.isEmpty {
                    message["tool_calls"] = ToolCalling.ollamaToolCalls(calls)
                }
                var ollamaResponse: [String: Any] = [
                    "model": modelName,
                    "message": message,
                    "done": true,
                    // Ollama's equivalent of "length" is "limit".
                    "done_reason": calls.isEmpty
                        ? (stats?.hitTokenLimit == true ? "limit" : "stop")
                        : "tool_calls",
                    "total_duration": totalNs,
                    "prompt_eval_count": stats?.promptTokens ?? 0,
                    "eval_count": stats?.generatedTokens ?? 0,
                ]
                // Same rule as the OpenAI dialect above: a tool_calls reply
                // never gets entries (the raw pre-extraction text is not
                // what `message.content` shows). Ollama's own convention for
                // "nothing to report" is to OMIT the field entirely (Go
                // `omitempty`) rather than send an explicit null object, so -
                // unlike the OpenAI dialect, which now sends a real
                // `{content: null, refusal: null}` object for a tool_calls
                // turn to match real OpenAI's wire shape - the Ollama
                // dialect's parity move is simply to keep omitting the key,
                // which is already Ollama's own idiomatic "nothing here".
                // A plain-content reply (tools offered, not used) still gets
                // the real entries.
                if wantLogprobs, calls.isEmpty, let logprobsAgg, !logprobsAgg.entries.isEmpty {
                    ollamaResponse["logprobs"] = ollamaLogprobsArrayJSON(entries: logprobsAgg.entries)
                }
                response = ollamaResponse
            }

            if !wantStream {
                self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop,
                                    status: .ok, body: response)
                return
            }

            // Streaming clients: emit the assembled result as one chunk.
            switch style {
            case .openAI:
                let choice = (response["choices"] as? [[String: Any]])?.first ?? [:]
                let msg = choice["message"] as? [String: Any] ?? [:]
                var delta: [String: Any] = ["role": "assistant"]
                if let tc = msg["tool_calls"] { delta["tool_calls"] = tc }
                if let c = msg["content"] as? String { delta["content"] = c }
                var streamedChoice: [String: Any] = [
                    "index": 0, "delta": delta,
                    "finish_reason": choice["finish_reason"] ?? "stop",
                ]
                // Carry the same `logprobs` this turn's assembled response
                // choice got (null for tool_calls, entries otherwise) onto
                // this single SSE chunk (docs/LOGPROBS_PLAN.md §3.3).
                if let lp = choice["logprobs"] { streamedChoice["logprobs"] = lp }
                let chunk: [String: Any] = [
                    "id": response["id"] ?? "chatcmpl",
                    "object": "chat.completion.chunk",
                    "created": Int(Date().timeIntervalSince1970),
                    "model": modelName,
                    "choices": [streamedChoice],
                ]
                self.writeOnLoop(ctx, .head(ServerResponseHeads.openAIStreaming(cors: self.corsHeaders())))
                self.writeSSEJSON(ctx, chunk)
                if request.includeUsage {
                    let chunkId = (response["id"] as? String) ?? "chatcmpl"
                    self.writeRaw(ctx, sseUsageChunk(
                        id: chunkId,
                        promptTokens: stats?.promptTokens ?? 0,
                        completionTokens: stats?.generatedTokens ?? 0))
                }
                self.writeRaw(ctx, "data: [DONE]\n\n")
                self.writeOnLoop(ctx, .end(nil), flush: true)
            case .ollama:
                self.writeOnLoop(ctx, .head(ServerResponseHeads.ollamaStreaming(cors: self.corsHeaders())))
                self.writeNDJSON(ctx, response)
                self.writeOnLoop(ctx, .end(nil), flush: true)
            }
        }
    }

    private func writeSSEJSON(_ ctx: ChannelHandlerContext, _ obj: [String: Any]) {
        guard let d = try? JSONSerialization.data(withJSONObject: obj),
              let s = String(data: d, encoding: .utf8) else { return }
        writeRaw(ctx, "data: \(s)\n\n")
    }

    private func writeNDJSON(_ ctx: ChannelHandlerContext, _ obj: [String: Any]) {
        guard let d = try? JSONSerialization.data(withJSONObject: obj) else { return }
        var b = ByteBufferAllocator().buffer(capacity: d.count + 1)
        b.writeBytes(d); b.writeString("\n")
        writeOnLoop(ctx, .body(.byteBuffer(b)), flush: true)
    }

    func writeRaw(_ ctx: ChannelHandlerContext, _ s: String) {
        var b = ByteBufferAllocator().buffer(capacity: s.utf8.count)
        b.writeString(s)
        writeOnLoop(ctx, .body(.byteBuffer(b)), flush: true)
    }

    // MARK: - Media decoding shared helper

    /// Pre-flight checks that don't require a loaded model.
    private func validateMediaShape(_ payload: ServerMediaPayload) throws {
        // Multiple images are accepted only by a runtime that attends each one
        // separately (mllama); every other VLM is single-image.
        if payload.images.count > 1 && !engine.supportsMultiImage {
            throw MediaDecodeError.tooManyImages
        }
        try ServerMultimodal.validatePayloadSizes(payload)
    }

    /// Validate a parsed media payload against the loaded model and decode it
    /// to temp files. Caller is responsible for ``DecodedMedia.cleanup()``.
    private func decodeMediaForRequest(_ payload: ServerMediaPayload) throws -> DecodedMedia {
        try validateMediaShape(payload)
        // Capability check.
        if !payload.images.isEmpty && !engine.supportsNativeImage {
            throw MediaDecodeError.mediaNotSupported(
                reason: "Loaded model does not support image input. Image input requires a Gemma 4 model."
            )
        }
        if payload.audio != nil && !engine.supportsAudio {
            throw MediaDecodeError.mediaNotSupported(
                reason: "Loaded model does not support audio input. Audio input requires a Gemma 4 model."
            )
        }

        var imagePaths: [String] = []
        var audioPath: String? = nil

        // Decode every image for a multi-image runtime; otherwise just the first
        // (validateMediaShape already rejected >1 for single-image runtimes).
        let imagesToDecode = engine.supportsMultiImage
            ? payload.images : Array(payload.images.prefix(1))
        for (idx, img) in imagesToDecode.enumerated() {
            let path = try ServerMultimodal.decodeAndWrite(
                base64: img,
                field: payload.images.count > 1 ? "images[\(idx)]" : "images",
                sniffImage: true)
            imagePaths.append(path)
        }
        if let aud = payload.audio {
            let ext = (payload.audioFormat?.lowercased()).flatMap {
                ["wav", "mp3", "flac", "ogg", "m4a"].contains($0) ? $0 : nil
            } ?? "wav"
            audioPath = try ServerMultimodal.decodeAndWrite(
                base64: aud, field: "audio", preferredExtension: ext
            )
        }

        return DecodedMedia(imagePaths: imagePaths, audioPath: audioPath)
    }


    private func handleStreamingCompletion(
        context: ChannelHandlerContext,
        messages: [[String: String]],
        params: SamplingParams, maxTokens: Int,
        media: DecodedMedia? = nil,
        responseFormat: ResponseFormat? = nil,
        contextLimit: Int? = nil,
        includeUsage: Bool = false,
        wantLogprobs: Bool = false,
        topLogprobs: Int = 0,
        enableThinking: Bool? = nil,
        reasoningEffort: String? = nil
    ) {
        // Write the SSE head synchronously within the channelRead call
        // chain (NIO requires the response begin here, not from a detached
        // Task - doing the latter trips a ChannelPipeline precondition).
        var headers = HTTPHeaders()
        headers.add(name: "Content-Type", value: "text/event-stream")
        headers.add(name: "Cache-Control", value: "no-cache")
        headers.add(name: "Connection", value: "keep-alive")
        for (k, v) in corsHeaders() { headers.add(name: k, value: v) }
        let head = HTTPResponseHead(version: .http1_1, status: .ok, headers: headers)
        context.write(wrapOutboundOut(.head(head)), promise: nil)

        nonisolated(unsafe) let ctx = context
        let eng = engine
        let (imageData, imagesData) = Self.loadImages(media)
        let audioData = Self.loadDataIfPath(media?.audioPath)
        let mediaCopy = media

        Task {
            defer { mediaCopy?.cleanup() }
            // Hold a generation slot for the whole token loop (WS-E). The
            // 200 SSE head is already sent, so on overflow we close the
            // stream with a valid terminal error chunk + [DONE].
            guard await self.tryEnterQueue(retaining: eng) else {
                let errChunk = "data: {\"error\":\"server busy: max queue exceeded\"}\n\n"
                var b = ByteBufferAllocator().buffer(capacity: errChunk.utf8.count)
                b.writeString(errChunk + "data: [DONE]\n\n")
                self.writeOnLoop(ctx, .body(.byteBuffer(b)), flush: true)
                self.writeOnLoop(ctx, .end(nil), flush: true)
                return
            }
            defer { self.leaveQueue(releasing: eng) }

            let (tokenStream, getStats) = await self.runGenerate(eng,
                messages: messages,
                params: params, maxTokens: maxTokens,
                imageData: imageData, audioData: audioData,
                contextLimit: contextLimit,
                promptTemplateOverride: modelTemplateOverride(),
                format: StructuredOutput.engineFormat(for: responseFormat),
                imagesData: imagesData,
                wantLogprobs: wantLogprobs, topLogprobs: topLogprobs,
                enableThinking: enableThinking, reasoningEffort: reasoningEffort)

            let id = "chatcmpl-\(UUID().uuidString.prefix(8))"
            // Strip <think>/<thinking> from streamed chunks (and, when
            // logprobs were requested, collect the logprobs.content[] entry
            // for each chunk's token alongside the same filtering decision -
            // docs/LOGPROBS_PLAN.md §3.3/§4.3). Holds tokens only while an
            // opening tag prefix is ambiguous; pure passthrough once outside
            // any reasoning block.
            let logprobsAgg = LogprobsAggregator(engine: eng, enabled: wantLogprobs)

            for await event in tokenStream {
                if event.isEnd {
                    let tailEntryCountBefore = logprobsAgg.entries.count
                    let tail = logprobsAgg.finish()
                    // A truncated (max_tokens) stream can end mid-hold: any
                    // token still pending gets resolved here (finish() drains
                    // everything - docs/LOGPROBS_PLAN.md finding #1), which
                    // may add entries even when `tail` itself is empty (e.g.
                    // the held text turns out to be reasoning and is
                    // discarded, but a PRECEDING visible token was also
                    // waiting on this same resolution). Send the chunk
                    // whenever there is text OR new entries to carry.
                    let tailEntries = wantLogprobs
                        ? Array(logprobsAgg.entries[tailEntryCountBefore...]) : []
                    if !tail.isEmpty || !tailEntries.isEmpty {
                        let chunk = sseChunk(id: id, content: tail, finishReason: nil,
                                             logprobs: wantLogprobs ? logprobsChoiceJSON(content: tailEntries) : nil)
                        var buf = ByteBufferAllocator().buffer(capacity: chunk.utf8.count)
                        buf.writeString(chunk)
                        self.writeOnLoop(ctx, .body(.byteBuffer(buf)))
                    }
                    let chunk = sseChunk(id: id, content: nil, finishReason: "stop",
                                         logprobs: wantLogprobs ? NSNull() : nil)
                    var buf = ByteBufferAllocator().buffer(capacity: chunk.utf8.count)
                    buf.writeString(chunk)
                    self.writeOnLoop(ctx, .body(.byteBuffer(buf)))

                    // Optional usage chunk (OpenAI stream_options.include_usage)
                    // before the terminator, so harnesses can read token counts.
                    if includeUsage {
                        let stats = getStats()
                        let usage = sseUsageChunk(
                            id: id,
                            promptTokens: stats?.promptTokens ?? 0,
                            completionTokens: stats?.generatedTokens ?? 0)
                        var ubuf = ByteBufferAllocator().buffer(capacity: usage.utf8.count)
                        ubuf.writeString(usage)
                        self.writeOnLoop(ctx, .body(.byteBuffer(ubuf)))
                    }

                    // Send [DONE]
                    let done = "data: [DONE]\n\n"
                    var doneBuf = ByteBufferAllocator().buffer(capacity: done.utf8.count)
                    doneBuf.writeString(done)
                    self.writeOnLoop(ctx, .body(.byteBuffer(doneBuf)))
                    break
                }

                let entryCountBefore = logprobsAgg.entries.count
                let emit = logprobsAgg.consume(event)
                // Only the entries THIS call added belong on this chunk - can
                // be several (a call can drain more than one previously-held
                // token at once, docs/LOGPROBS_PLAN.md finding #1).
                let newEntries = wantLogprobs ? Array(logprobsAgg.entries[entryCountBefore...]) : []
                // A call that resolves pending tokens as VISIBLE but with no
                // characters of their own (a byte-fallback piece whose own
                // decode is "") can add entries while `emit` is still empty;
                // that chunk must still go out so the entries are not lost -
                // previously such a chunk "carried no content" and was
                // skipped outright.
                if emit.isEmpty && newEntries.isEmpty { continue }
                let chunkLogprobs: Any? = wantLogprobs ? logprobsChoiceJSON(content: newEntries) : nil
                let chunk = sseChunk(id: id, content: emit, finishReason: nil, logprobs: chunkLogprobs)
                var buf = ByteBufferAllocator().buffer(capacity: chunk.utf8.count)
                buf.writeString(chunk)
                self.writeOnLoop(ctx, .body(.byteBuffer(buf)), flush: true)
            }

            self.writeOnLoop(ctx, .end(nil), flush: true)
        }
    }

    private func handleNonStreamingCompletion(
        context: ChannelHandlerContext,
        messages: [[String: String]],
        params: SamplingParams, maxTokens: Int,
        media: DecodedMedia? = nil,
        responseFormat: ResponseFormat? = nil,
        contextLimit: Int? = nil,
        wantLogprobs: Bool = false,
        topLogprobs: Int = 0,
        enableThinking: Bool? = nil,
        reasoningEffort: String? = nil
    ) {
        let eventLoop = context.eventLoop
        nonisolated(unsafe) let ctx = context
        let eng = engine
        let (imageData, imagesData) = Self.loadImages(media)
        let audioData = Self.loadDataIfPath(media?.audioPath)
        let mediaCopy = media

        Task {
            defer { mediaCopy?.cleanup() }
            guard await self.enterQueueOr503(ctx, eventLoop, retaining: eng) else { return }
            defer { self.leaveQueue(releasing: eng) }
            let (tokenStream, getStats) = await self.runGenerate(eng,
                messages: messages,
                params: params, maxTokens: maxTokens,
                imageData: imageData, audioData: audioData,
                contextLimit: contextLimit,
                promptTemplateOverride: modelTemplateOverride(),
                format: StructuredOutput.engineFormat(for: responseFormat),
                imagesData: imagesData,
                wantLogprobs: wantLogprobs, topLogprobs: topLogprobs,
                enableThinking: enableThinking, reasoningEffort: reasoningEffort)

            // logprobsAgg is built (and, when `wantLogprobs` is true, driven
            // per-token below) ONLY on the logprobs path; the plain path
            // below is untouched from before this feature existed - same
            // whole-string accumulate-then-`ReasoningParser.strip` behavior,
            // byte-for-byte, so a request that doesn't ask for logprobs never
            // pays for or risks the incremental filter (docs/LOGPROBS_PLAN.md
            // §5.2 "zero cost when off").
            let logprobsAgg = wantLogprobs ? LogprobsAggregator(engine: eng, enabled: true) : nil
            var fullContent = ""
            for await event in tokenStream {
                if event.isEnd { break }
                if let logprobsAgg {
                    fullContent += logprobsAgg.consume(event)
                } else {
                    fullContent += event.text
                }
            }
            if let logprobsAgg { fullContent += logprobsAgg.finish() }
            // Strip reasoning before structured-output coercion so
            // schema validators do not choke on `<think>` blocks. On the
            // logprobs path `fullContent` is already reasoning-free (the
            // aggregator already filtered it token-by-token so its entries
            // line up with the visible text); `.strip` is then a no-op
            // pass-through. On the plain path this is the ONLY stripping
            // pass, unchanged from before.
            fullContent = ReasoningParser.strip(fullContent).visible
            fullContent = StructuredOutput.coerce(fullContent, format: responseFormat)

            let stats = getStats()
            let response: [String: Any] = [
                "id": "chatcmpl-\(UUID().uuidString.prefix(8))",
                "object": "chat.completion",
                "created": Int(Date().timeIntervalSince1970),
                "choices": [[
                    "index": 0,
                    "message": ["role": "assistant", "content": fullContent],
                    "finish_reason": stats?.hitTokenLimit == true ? "length" : "stop",
                    "logprobs": logprobsAgg.map { logprobsChoiceJSON(content: $0.entries) as Any } ?? NSNull(),
                ]],
                "usage": [
                    "prompt_tokens": stats?.promptTokens ?? 0,
                    "completion_tokens": stats?.generatedTokens ?? 0,
                    "total_tokens": (stats?.promptTokens ?? 0) + (stats?.generatedTokens ?? 0)
                ]
            ]
            self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop, status: .ok, body: response)
        }
    }

    // MARK: - OpenAI: POST /v1/completions

    private func handleCompletions(context: ChannelHandlerContext, body: ByteBuffer) {
        guard let json = parseJSON(body) else {
            sendJSON(context: context, status: .badRequest, body: ["error": "Invalid JSON"])
            return
        }

        let request: ServerCompletionRequest
        do {
            request = try ServerParsing.openAICompletionRequest(from: json)
        } catch let error as ServerRequestError {
            sendJSON(context: context, status: .badRequest, body: ["error": error.message])
            return
        } catch {
            sendJSON(context: context, status: .badRequest, body: ["error": "Invalid request"])
            return
        }

        // Model selection handled by `routeGenerate` (Stage A).

        guard requireModel(context: context) else { return }
        touchKeepAlive(nil)

        let eventLoop = context.eventLoop
        nonisolated(unsafe) let ctx = context
        let eng = engine

        let wantLogprobs = request.logprobs != nil
        let topLogprobs = request.logprobs ?? 0

        Task {
            // WS-E: /v1/completions is engine-touching too - serialize it.
            guard await self.enterQueueOr503(ctx, eventLoop, retaining: eng) else { return }
            defer { self.leaveQueue(releasing: eng) }

            // `echo` (Phase 3, docs/LOGPROBS_PLAN.md §3.2/§5.4): the prompt
            // text (and, combined with `logprobs`, a raw logprob for every
            // PROMPT token) is computed by a dedicated ECHO-ONLY engine path
            // (`InferenceEngine.echoPromptLogprobs`) that never touches
            // `generate(messages:)` - so a non-echo request's prefill is
            // provably byte-for-byte unaffected by this feature's existence.
            // `promptEntries` stays empty for every non-echo request (the
            // pre-existing behavior, unchanged).
            var promptEntries: [[String: Any]] = []
            var promptTokenCount = 0
            if request.echo || request.maxTokens == 0 {
                // Cheap tokenize-only count (includes the implicit leading
                // BOS the model actually consumes - `usage.prompt_tokens`
                // measures real cost, unlike the echoed `tokens` array below,
                // which strips it so it lines up with the returned text) for
                // `usage.prompt_tokens` when there is no generation call to
                // read it from below (`max_tokens: 0`, or `echo` without
                // `logprobs`). Computed unconditionally so it stays
                // consistent with the `wantLogprobs` branch just below,
                // which reports one fewer count for its OWN (BOS-stripped)
                // `tokenIds` - two different questions ("how many tokens did
                // the model process" vs. "how many tokens does the echoed
                // text decompose into").
                promptTokenCount = eng.promptTokenIds(request.prompt).count
            }
            if request.echo, wantLogprobs,
               let echoResult = eng.echoPromptLogprobs(prompt: request.prompt, topLogprobs: topLogprobs) {
                promptEntries = zip(echoResult.tokenStrings, echoResult.infos).map { tokenString, info in
                    echoPromptLogprobEntry(tokenString: tokenString, info: info, eng: eng)
                }
            }

            var fullText = request.echo ? request.prompt : ""
            var completionEntries: [[String: Any]] = []
            var stats: GenerationStats?
            // `max_tokens: 0` (confirmed against the OpenAI SDK's
            // `completion_create_params.py` doc comment for `echo`: "echo:
            // true with max_tokens: 0 returns just the scored prompt") skips
            // generation entirely - no engine call, no TokenBudget
            // resolution, just the (optionally scored) prompt.
            if request.maxTokens > 0 {
                let (tokenStream, getStats) = await self.runGenerate(eng,
                    prompt: request.prompt,
                    params: request.sampling.samplingParams,
                    maxTokens: request.maxTokens,
                    promptTemplateOverride: modelTemplateOverride(),
                    wantLogprobs: wantLogprobs, topLogprobs: topLogprobs)

                // logprobs (2026-09-30 follow-up, docs/LOGPROBS_PLAN.md §3.2):
                // built the same way as `handleNonStreamingCompletion` - the
                // aggregator is only constructed (and only pays the incremental
                // reasoning-filter cost) on the logprobs path, so a request that
                // never sets `logprobs` is byte-for-byte unchanged from before
                // this field existed (same whole-string accumulate-then-strip as
                // always).
                let logprobsAgg = wantLogprobs ? LogprobsAggregator(engine: eng, enabled: true) : nil
                var completionText = ""
                for await event in tokenStream {
                    if event.isEnd { break }
                    if let logprobsAgg {
                        completionText += logprobsAgg.consume(event)
                    } else {
                        completionText += event.text
                    }
                }
                if let logprobsAgg { completionText += logprobsAgg.finish() }
                // /v1/completions has no thinking field; just drop the block. On
                // the logprobs path `completionText` is already reasoning-free
                // (the aggregator filtered it token-by-token so its entries line
                // up with the returned text), so this is then a no-op
                // pass-through, same pattern as `handleNonStreamingCompletion`.
                completionText = ReasoningParser.strip(completionText).visible
                completionEntries = logprobsAgg?.entries ?? []
                fullText += completionText
                stats = getStats()
            }

            var choice: [String: Any] = [
                "text": fullText,
                "index": 0,
                "finish_reason": request.maxTokens == 0
                    ? "length" : (stats?.hitTokenLimit == true ? "length" : "stop")
            ]
            // The `logprobs` key is added ONLY when the request asked for it
            // (`request.logprobs != nil`) - unlike the chat endpoint's
            // always-present `logprobs: null`, a request that never sets
            // `logprobs` here must get the EXACT SAME response bytes as
            // before this field existed (no new key at all). Prompt entries
            // (empty for every non-echo request) come first, so the combined
            // `text_offset` runs across prompt then completion.
            if wantLogprobs {
                choice["logprobs"] = legacyCompletionLogprobsJSON(
                    entries: promptEntries + completionEntries)
            }
            let usagePromptTokens = stats?.promptTokens ?? promptTokenCount
            let response: [String: Any] = [
                "id": "cmpl-\(UUID().uuidString.prefix(8))",
                "object": "text_completion",
                "created": Int(Date().timeIntervalSince1970),
                "choices": [choice],
                "usage": [
                    "prompt_tokens": usagePromptTokens,
                    "completion_tokens": stats?.generatedTokens ?? 0,
                    "total_tokens": usagePromptTokens + (stats?.generatedTokens ?? 0)
                ]
            ]
            self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop, status: .ok, body: response)
        }
    }

    // MARK: - Metrics: GET /metrics

    private func handleMetrics(context: ChannelHandlerContext) {
        // Prometheus text format. Uptime is the PROCESS's age (kernel start time); memory is the
        // physical footprint (includes Metal/MLX buffers, which resident_size does not).
        let body = Self.metricsBody(modelLoaded: displayEngine.isLoaded)

        var headers = HTTPHeaders()
        headers.add(name: "Content-Type", value: "text/plain; version=0.0.4")
        let data = body.data(using: .utf8) ?? Data()
        headers.add(name: "Content-Length", value: "\(data.count)")
        let head = HTTPResponseHead(version: .http1_1, status: .ok, headers: headers)

        context.write(wrapOutboundOut(.head(head)), promise: nil)
        var buf = ByteBufferAllocator().buffer(capacity: data.count)
        buf.writeBytes(data)
        context.write(wrapOutboundOut(.body(.byteBuffer(buf))), promise: nil)
        context.writeAndFlush(wrapOutboundOut(.end(nil)), promise: nil)
    }

    /// The `/metrics` document (also used by tests).
    static func metricsBody(modelLoaded: Bool, metrics: ServerMetrics = .shared) -> String {
        let footprintMB = Double(ProcessStats.physFootprintBytes()) / 1_048_576
        let residentMB = Double(ProcessStats.residentBytes()) / 1_048_576
        let mlxActiveMB = Double(EngineMemory.activeBytes) / 1_048_576
        let mlxPeakMB = Double(EngineMemory.peakBytes) / 1_048_576
        var o = """
        # HELP krill_up Whether the server is up
        # TYPE krill_up gauge
        krill_up 1
        # HELP krill_model_loaded Whether a model is loaded
        # TYPE krill_model_loaded gauge
        krill_model_loaded \(modelLoaded ? 1 : 0)
        # HELP krill_memory_footprint_mb Process physical footprint in MB (includes Metal/MLX buffers)
        # TYPE krill_memory_footprint_mb gauge
        krill_memory_footprint_mb \(String(format: "%.1f", footprintMB))
        # HELP krill_resident_memory_mb Process resident set size in MB (does NOT include MLX weights; prefer krill_memory_footprint_mb)
        # TYPE krill_resident_memory_mb gauge
        krill_resident_memory_mb \(String(format: "%.1f", residentMB))
        # HELP krill_mlx_active_memory_mb MLX arrays currently alive, in MB
        # TYPE krill_mlx_active_memory_mb gauge
        krill_mlx_active_memory_mb \(String(format: "%.1f", mlxActiveMB))
        # HELP krill_mlx_peak_memory_mb MLX active-memory high-water mark, in MB
        # TYPE krill_mlx_peak_memory_mb gauge
        krill_mlx_peak_memory_mb \(String(format: "%.1f", mlxPeakMB))
        # HELP krill_uptime_seconds Seconds since this server process started
        # TYPE krill_uptime_seconds counter
        krill_uptime_seconds \(String(format: "%.0f", ProcessStats.uptimeSeconds()))

        """
        o += metrics.prometheus()
        return o
    }

    // MARK: - OpenAI: GET /v1/models

    private func handleModels(context: ChannelHandlerContext) {
        let models = registry.listModels().map { manifest -> [String: Any] in
            [
                "id": manifest.name,
                "object": "model",
                "owned_by": "local",
                "created": Int(manifest.pulledAt.timeIntervalSince1970)
            ]
        }
        sendJSON(context: context, status: .ok, body: ["data": models, "object": "list"])
    }

    // MARK: - Ollama: POST /api/chat

    private func handleOllamaChat(context: ChannelHandlerContext, body: ByteBuffer) {
        guard let json = parseJSON(body) else {
            sendJSON(context: context, status: .badRequest, body: ["error": "Invalid JSON"])
            return
        }

        let request: ServerChatRequest
        do {
            request = try ServerParsing.ollamaChatRequest(from: json)
        } catch let error as ServerRequestError {
            sendJSON(context: context, status: .badRequest, body: ["error": error.message])
            return
        } catch {
            sendJSON(context: context, status: .badRequest, body: ["error": "Invalid request"])
            return
        }

        // Family-specific routing (Qwen 2.5-VL bridge, MoE) - the
        // same dispatch point as `handleChatCompletions`. Runs
        // BEFORE the InferenceEngine model-loaded gate so a
        // bridge-backed request is not refused for "no model loaded".
        if dispatchFamilyChat(context: context, request: request) {
            return
        }

        // Model selection handled by `routeGenerate` (Stage A).

        do { try validateMediaShape(request.media) } catch let e as MediaDecodeError {
            sendJSON(context: context,
                     status: HTTPResponseStatus(statusCode: e.httpStatus),
                     body: ["error": e.message])
            return
        } catch {
            sendJSON(context: context, status: .badRequest, body: ["error": "Invalid media payload"])
            return
        }

        guard requireModel(context: context) else { return }
        touchKeepAlive(request.keepAlive)

        guard !request.messages.isEmpty else {
            sendJSON(context: context, status: .badRequest, body: ["error": "No valid messages"])
            return
        }

        // Multimodal: validate against loaded model and decode payloads.
        let decodedMedia: DecodedMedia?
        if request.media.isEmpty {
            decodedMedia = nil
        } else {
            do {
                decodedMedia = try decodeMediaForRequest(request.media)
            } catch let error as MediaDecodeError {
                sendJSON(
                    context: context,
                    status: HTTPResponseStatus(statusCode: error.httpStatus),
                    body: ["error": error.message]
                )
                return
            } catch {
                sendJSON(context: context, status: .internalServerError,
                         body: ["error": "Failed to decode media payload"])
                return
            }
        }

        if let media = decodedMedia, media.audioPath != nil,
           !engine.canUseNativeAudio {
            sendJSON(context: context, status: .badRequest,
                     body: ["error": "Audio input requires an audio-capable Gemma 4 checkpoint"])
            return
        }

        if !request.tools.isEmpty {
            handleToolChat(context: context, request: request,
                           media: decodedMedia, style: .ollama)
            return
        }

        let eventLoop = context.eventLoop
        nonisolated(unsafe) let ctx = context
        let eng = engine
        let modelName = engine.modelName ?? request.requestedModel ?? "unknown"
        let (imageData, imagesData) = Self.loadImages(decodedMedia)
        let audioData = Self.loadDataIfPath(decodedMedia?.audioPath)
        let mediaCopy = decodedMedia

        let requestStart = CFAbsoluteTimeGetCurrent()
        let wantStream = request.stream
        let wantLogprobs = request.wantLogprobs
        let topLogprobs = request.topLogprobs

        let genMessages = StructuredOutput.injectFormatSystem(
            into: applyModelSystemOverride(request.messages),
            format: request.responseFormat)
        let respFormat = request.responseFormat
        let (ocParams, ocMax, ocCtx) = applyModelParams(
            sampling: request.sampling.samplingParams,
            maxTokens: request.maxTokens,
            contextLimit: request.contextLimit ?? defaultContextLimit)
        if wantStream {
            // NDJSON head must begin in the channelRead call chain (NIO).
            context.write(wrapOutboundOut(.head(ServerResponseHeads.ollamaStreaming(cors: self.corsHeaders()))), promise: nil)
        }
        Task {
            defer { mediaCopy?.cleanup() }
            // Hold a generation slot for the whole token loop (WS-E).
            if wantStream {
                guard await self.tryEnterQueue(retaining: eng) else {
                    self.writeNDJSON(ctx, ["model": modelName,
                        "error": "server busy: max queue exceeded", "done": true])
                    self.writeOnLoop(ctx, .end(nil), flush: true)
                    return
                }
            } else {
                guard await self.enterQueueOr503(ctx, eventLoop, retaining: eng) else { return }
            }
            defer { self.leaveQueue(releasing: eng) }
            let (tokenStream, getStats) = await self.runGenerate(eng,
                messages: genMessages,
                params: ocParams,
                maxTokens: ocMax,
                imageData: imageData,
                audioData: audioData,
                contextLimit: ocCtx,
                promptTemplateOverride: modelTemplateOverride(),
                format: StructuredOutput.engineFormat(for: respFormat),
                imagesData: imagesData,
                wantLogprobs: wantLogprobs, topLogprobs: topLogprobs,
                enableThinking: request.enableThinking)

            if request.stream {
                var firstTokenTime: Double?
                var generatedCount = 0
                // `LogprobsAggregator` is a pure passthrough (identical to a
                // bare `StreamingReasoningFilter`) when `wantLogprobs` is
                // false, so the off-path below is byte-for-byte unchanged -
                // docs/LOGPROBS_PLAN.md's "2026-09-30 follow-up" section.
                let logprobsAgg = LogprobsAggregator(engine: eng, enabled: wantLogprobs)
                for await event in tokenStream {
                    if !event.isEnd && firstTokenTime == nil {
                        firstTokenTime = CFAbsoluteTimeGetCurrent()
                    }
                    if !event.isEnd { generatedCount += 1 }

                    if event.isEnd {
                        let tailEntryCountBefore = logprobsAgg.entries.count
                        let tail = logprobsAgg.finish()
                        let tailEntries = wantLogprobs
                            ? Array(logprobsAgg.entries[tailEntryCountBefore...]) : []
                        if !tail.isEmpty || !tailEntries.isEmpty {
                            if wantLogprobs {
                                var chunk: [String: Any] = [
                                    "model": modelName,
                                    "message": ["role": "assistant", "content": tail],
                                    "done": false,
                                ]
                                if !tailEntries.isEmpty {
                                    chunk["logprobs"] = ollamaLogprobsArrayJSON(entries: tailEntries)
                                }
                                self.writeNDJSON(ctx, chunk)
                            } else {
                                let escaped = escapeJSON(tail)
                                let line = "{\"model\":\"\(modelName)\",\"message\":{\"role\":\"assistant\",\"content\":\"\(escaped)\"},\"done\":false}\n"
                                var tbuf = ByteBufferAllocator().buffer(capacity: line.utf8.count)
                                tbuf.writeString(line)
                                self.writeOnLoop(ctx, .body(.byteBuffer(tbuf)), flush: true)
                            }
                        }
                        let totalNs = Int64((CFAbsoluteTimeGetCurrent() - requestStart) * 1_000_000_000)
                        let stats = getStats()
                        let prefillNs = Int64((stats?.prefillTime ?? 0) * 1_000_000_000)
                        let decodeNs = Int64((stats?.decodeTime ?? 0) * 1_000_000_000)
                        let promptTokens = stats?.promptTokens ?? 0
                        var finalChunk: [String: Any] = [
                            "model": modelName,
                            "message": ["role": "assistant", "content": ""],
                            "done": true,
                            "total_duration": totalNs,
                            "prompt_eval_count": promptTokens,
                            "prompt_eval_duration": prefillNs,
                            "eval_count": stats?.generatedTokens ?? generatedCount,
                            "eval_duration": decodeNs,
                        ]
                        if let ftt = firstTokenTime {
                            finalChunk["ttft_ns"] = Int64((ftt - requestStart) * 1_000_000_000)
                        }
                        let data = try! JSONSerialization.data(withJSONObject: finalChunk)
                        var buf = ByteBufferAllocator().buffer(capacity: data.count + 1)
                        buf.writeBytes(data)
                        buf.writeString("\n")
                        self.writeOnLoop(ctx, .body(.byteBuffer(buf)), flush: true)
                        break
                    }

                    let entryCountBefore = logprobsAgg.entries.count
                    let emit = logprobsAgg.consume(event)
                    let newEntries = wantLogprobs
                        ? Array(logprobsAgg.entries[entryCountBefore...]) : []
                    if emit.isEmpty && newEntries.isEmpty { continue }
                    if wantLogprobs {
                        var chunk: [String: Any] = [
                            "model": modelName,
                            "message": ["role": "assistant", "content": emit],
                            "done": false,
                        ]
                        if !newEntries.isEmpty {
                            chunk["logprobs"] = ollamaLogprobsArrayJSON(entries: newEntries)
                        }
                        self.writeNDJSON(ctx, chunk)
                    } else {
                        // Fast path: build JSON string directly instead of JSONSerialization
                        let escaped = escapeJSON(emit)
                        let line = "{\"model\":\"\(modelName)\",\"message\":{\"role\":\"assistant\",\"content\":\"\(escaped)\"},\"done\":false}\n"
                        var buf = ByteBufferAllocator().buffer(capacity: line.utf8.count)
                        buf.writeString(line)
                        // Fix 4: dispatch writes onto the event loop.
                        self.writeOnLoop(ctx, .body(.byteBuffer(buf)), flush: true)
                    }
                }
                self.writeOnLoop(ctx, .end(nil), flush: true)
            } else {
                // logprobsAgg is built (and driven) ONLY on the logprobs
                // path - the plain path below is untouched from before this
                // feature existed, so a request that doesn't ask for
                // logprobs never pays for or risks the incremental filter.
                let logprobsAgg = wantLogprobs ? LogprobsAggregator(engine: eng, enabled: true) : nil
                var fullContent = ""
                for await event in tokenStream {
                    if event.isEnd { break }
                    if let logprobsAgg {
                        fullContent += logprobsAgg.consume(event)
                    } else {
                        fullContent += event.text
                    }
                }
                if let logprobsAgg { fullContent += logprobsAgg.finish() }
                // Strip <think>/<thinking> before structured-output
                // coercion so Qwen 3 (which opens a reasoning block
                // by default) does not poison schema validation. On the
                // logprobs path `fullContent` is already reasoning-free, so
                // this is then a no-op pass-through.
                fullContent = ReasoningParser.strip(fullContent).visible
                fullContent = StructuredOutput.coerce(fullContent, format: respFormat)

                let totalNs = Int64((CFAbsoluteTimeGetCurrent() - requestStart) * 1_000_000_000)
                let stats = getStats()
                let prefillNs = Int64((stats?.prefillTime ?? 0) * 1_000_000_000)
                let decodeNs = Int64((stats?.decodeTime ?? 0) * 1_000_000_000)
                var response: [String: Any] = [
                    "model": modelName,
                    "message": ["role": "assistant", "content": fullContent],
                    "done": true,
                    // Ollama's truncation signal. Previously absent entirely,
                    // so a cut-off reply was indistinguishable from a complete
                    // one on this endpoint.
                    "done_reason": stats?.hitTokenLimit == true ? "limit" : "stop",
                    "total_duration": totalNs,
                    "prompt_eval_count": stats?.promptTokens ?? 0,
                    "prompt_eval_duration": prefillNs,
                    "eval_count": stats?.generatedTokens ?? 0,
                    "eval_duration": decodeNs,
                ]
                // Go's `omitempty`: the key is present only when there is at
                // least one entry (matches the real Ollama server, and keeps
                // a logprobs-off/zero-token response byte-for-byte the same
                // as before this field existed).
                if let logprobsAgg, !logprobsAgg.entries.isEmpty {
                    response["logprobs"] = ollamaLogprobsArrayJSON(entries: logprobsAgg.entries)
                }
                self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop, status: .ok, body: response)
            }
        }
    }

    // MARK: - Ollama: POST /api/generate

    private func handleOllamaGenerate(context: ChannelHandlerContext, body: ByteBuffer) {
        guard let json = parseJSON(body) else {
            sendJSON(context: context, status: .badRequest, body: ["error": "Invalid JSON"])
            return
        }

        let request: ServerGenerateRequest
        do {
            request = try ServerParsing.ollamaGenerateRequest(from: json)
        } catch let error as ServerRequestError {
            sendJSON(context: context, status: .badRequest, body: ["error": error.message])
            return
        } catch {
            sendJSON(context: context, status: .badRequest, body: ["error": "Invalid request"])
            return
        }

        // Model selection handled by `routeGenerate` (Stage A).

        do { try validateMediaShape(request.media) } catch let e as MediaDecodeError {
            sendJSON(context: context,
                     status: HTTPResponseStatus(statusCode: e.httpStatus),
                     body: ["error": e.message])
            return
        } catch {
            sendJSON(context: context, status: .badRequest, body: ["error": "Invalid media payload"])
            return
        }

        guard requireModel(context: context) else { return }
        touchKeepAlive(request.keepAlive)

        let modelName = engine.modelName ?? request.requestedModel ?? "unknown"

        // Multimodal: validate and decode media.
        let decodedMedia: DecodedMedia?
        if request.media.isEmpty {
            decodedMedia = nil
        } else {
            do {
                decodedMedia = try decodeMediaForRequest(request.media)
            } catch let error as MediaDecodeError {
                sendJSON(
                    context: context,
                    status: HTTPResponseStatus(statusCode: error.httpStatus),
                    body: ["error": error.message]
                )
                return
            } catch {
                sendJSON(context: context, status: .internalServerError,
                         body: ["error": "Failed to decode media payload"])
                return
            }
        }

        if let media = decodedMedia, media.audioPath != nil,
           !engine.canUseNativeAudio {
            sendJSON(context: context, status: .badRequest,
                     body: ["error": "Audio input requires an audio-capable Gemma 4 checkpoint"])
            return
        }

        let eventLoop = context.eventLoop
        nonisolated(unsafe) let ctx = context
        let eng = engine
        let (imageData, imagesData) = Self.loadImages(decodedMedia)
        let audioData = Self.loadDataIfPath(decodedMedia?.audioPath)
        let mediaCopy = decodedMedia

        let requestStart = CFAbsoluteTimeGetCurrent()
        let wantStream = request.stream
        let wantLogprobs = request.wantLogprobs
        let topLogprobs = request.topLogprobs

        let respFormat = request.responseFormat
        let genSystem: String? = respFormat.map { fmt in
            (request.system.map { $0 + "\n\n" } ?? "")
                + StructuredOutput.systemPrompt(for: fmt)
        } ?? request.system
        let (ogParams, ogMax, ogCtx) = applyModelParams(
            sampling: request.sampling.samplingParams,
            maxTokens: request.maxTokens,
            contextLimit: request.contextLimit ?? defaultContextLimit)
        if wantStream {
            context.write(wrapOutboundOut(.head(ServerResponseHeads.ollamaStreaming(cors: self.corsHeaders()))), promise: nil)
        }
        Task {
            defer { mediaCopy?.cleanup() }
            if wantStream {
                guard await self.tryEnterQueue(retaining: eng) else {
                    self.writeNDJSON(ctx, ["error": "server busy: max queue exceeded",
                                           "done": true])
                    self.writeOnLoop(ctx, .end(nil), flush: true)
                    return
                }
            } else {
                guard await self.enterQueueOr503(ctx, eventLoop, retaining: eng) else { return }
            }
            defer { self.leaveQueue(releasing: eng) }
            let (tokenStream, getStats) = await self.runGenerate(eng,
                prompt: request.prompt,
                systemPrompt: genSystem,
                params: ogParams,
                maxTokens: ogMax,
                imageData: imageData,
                audioData: audioData,
                contextLimit: ogCtx,
                promptTemplateOverride: modelTemplateOverride(),
                format: StructuredOutput.engineFormat(for: respFormat),
                imagesData: imagesData,
                wantLogprobs: wantLogprobs, topLogprobs: topLogprobs,
                enableThinking: request.enableThinking)

            if request.stream {
                var firstTokenTime: Double?
                var generatedCount = 0
                // Pure passthrough when `wantLogprobs` is false - see the
                // matching comment in `handleOllamaChat`.
                let logprobsAgg = LogprobsAggregator(engine: eng, enabled: wantLogprobs)
                for await event in tokenStream {
                    if !event.isEnd && firstTokenTime == nil {
                        firstTokenTime = CFAbsoluteTimeGetCurrent()
                    }
                    if !event.isEnd { generatedCount += 1 }

                    if event.isEnd {
                        let tailEntryCountBefore = logprobsAgg.entries.count
                        let tail = logprobsAgg.finish()
                        let tailEntries = wantLogprobs
                            ? Array(logprobsAgg.entries[tailEntryCountBefore...]) : []
                        if !tail.isEmpty || !tailEntries.isEmpty {
                            if wantLogprobs {
                                var chunk: [String: Any] = [
                                    "model": modelName,
                                    "response": tail,
                                    "done": false,
                                ]
                                if !tailEntries.isEmpty {
                                    chunk["logprobs"] = ollamaLogprobsArrayJSON(entries: tailEntries)
                                }
                                self.writeNDJSON(ctx, chunk)
                            } else {
                                let escaped = escapeJSON(tail)
                                let line = "{\"model\":\"\(modelName)\",\"response\":\"\(escaped)\",\"done\":false}\n"
                                var tbuf = ByteBufferAllocator().buffer(capacity: line.utf8.count)
                                tbuf.writeString(line)
                                self.writeOnLoop(ctx, .body(.byteBuffer(tbuf)), flush: true)
                            }
                        }
                        // Final chunk with Ollama-compatible timing fields
                        let totalNs = Int64((CFAbsoluteTimeGetCurrent() - requestStart) * 1_000_000_000)
                        let stats = getStats()
                        let prefillNs = Int64((stats?.prefillTime ?? 0) * 1_000_000_000)
                        let decodeNs = Int64((stats?.decodeTime ?? 0) * 1_000_000_000)
                        let promptTokens = stats?.promptTokens ?? 0
                        var finalChunk: [String: Any] = [
                            "model": modelName,
                            "response": "",
                            "done": true,
                            "total_duration": totalNs,
                            "prompt_eval_count": promptTokens,
                            "prompt_eval_duration": prefillNs,
                            "eval_count": generatedCount,
                            "eval_duration": decodeNs,
                        ]
                        if let ftt = firstTokenTime {
                            finalChunk["ttft_ns"] = Int64((ftt - requestStart) * 1_000_000_000)
                        }
                        let data = try! JSONSerialization.data(withJSONObject: finalChunk)
                        var buf = ByteBufferAllocator().buffer(capacity: data.count + 1)
                        buf.writeBytes(data)
                        buf.writeString("\n")
                        self.writeOnLoop(ctx, .body(.byteBuffer(buf)), flush: true)
                        break
                    }

                    let entryCountBefore = logprobsAgg.entries.count
                    let emit = logprobsAgg.consume(event)
                    let newEntries = wantLogprobs
                        ? Array(logprobsAgg.entries[entryCountBefore...]) : []
                    if emit.isEmpty && newEntries.isEmpty { continue }
                    if wantLogprobs {
                        var chunk: [String: Any] = [
                            "model": modelName,
                            "response": emit,
                            "done": false,
                        ]
                        if !newEntries.isEmpty {
                            chunk["logprobs"] = ollamaLogprobsArrayJSON(entries: newEntries)
                        }
                        self.writeNDJSON(ctx, chunk)
                    } else {
                        // Fast path: build JSON string directly instead of JSONSerialization
                        let escaped = escapeJSON(emit)
                        let line = "{\"model\":\"\(modelName)\",\"response\":\"\(escaped)\",\"done\":false}\n"
                        var buf = ByteBufferAllocator().buffer(capacity: line.utf8.count)
                        buf.writeString(line)
                        self.writeOnLoop(ctx, .body(.byteBuffer(buf)), flush: true)
                    }
                }
                self.writeOnLoop(ctx, .end(nil), flush: true)
            } else {
                let logprobsAgg = wantLogprobs ? LogprobsAggregator(engine: eng, enabled: true) : nil
                var fullResponse = ""
                for await event in tokenStream {
                    if event.isEnd { break }
                    if let logprobsAgg {
                        fullResponse += logprobsAgg.consume(event)
                    } else {
                        fullResponse += event.text
                    }
                }
                if let logprobsAgg { fullResponse += logprobsAgg.finish() }
                // Strip <think>/<thinking> before structured-output
                // coercion (mirrors the /api/chat path). Already
                // reasoning-free on the logprobs path, so a no-op there.
                fullResponse = ReasoningParser.strip(fullResponse).visible
                fullResponse = StructuredOutput.coerce(fullResponse, format: respFormat)

                let totalNs = Int64((CFAbsoluteTimeGetCurrent() - requestStart) * 1_000_000_000)
                let stats = getStats()
                let prefillNs = Int64((stats?.prefillTime ?? 0) * 1_000_000_000)
                let decodeNs = Int64((stats?.decodeTime ?? 0) * 1_000_000_000)
                var response: [String: Any] = [
                    "model": modelName,
                    "response": fullResponse,
                    "done": true,
                    // Ollama's truncation signal. Previously absent entirely,
                    // so a cut-off reply was indistinguishable from a complete
                    // one on this endpoint.
                    "done_reason": stats?.hitTokenLimit == true ? "limit" : "stop",
                    "total_duration": totalNs,
                    "prompt_eval_count": stats?.promptTokens ?? 0,
                    "prompt_eval_duration": prefillNs,
                    "eval_count": stats?.generatedTokens ?? 0,
                    "eval_duration": decodeNs,
                ]
                if let logprobsAgg, !logprobsAgg.entries.isEmpty {
                    response["logprobs"] = ollamaLogprobsArrayJSON(entries: logprobsAgg.entries)
                }
                self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop, status: .ok, body: response)
            }
        }
    }

    // MARK: - Ollama: GET /api/tags

    private func handleOllamaTags(context: ChannelHandlerContext) {
        let models = registry.listModels().map { manifest -> [String: Any] in
            [
                "name": manifest.name,
                "size": manifest.sizeBytes,
                "details": [
                    "family": manifest.family.rawValue,
                    "parameter_size": manifest.params,
                    "quantization_level": manifest.quant
                ]
            ]
        }
        sendJSON(context: context, status: .ok, body: ["models": models])
    }

    // MARK: - Reranking: POST /v1/rerank

    /// Cohere-/Voyage-style cross-encoder rerank endpoint. Request:
    /// ```
    /// { "model": "bge-reranker-v2-m3",
    ///   "query": "...",
    ///   "documents": ["doc 1", "doc 2", ...],
    ///   "top_n": 3,                       (optional; defaults to all)
    ///   "return_documents": false         (optional; defaults to false)
    /// }
    /// ```
    /// Response: `{ "results": [ { "index": 0, "relevance_score": 0.9998,
    /// "logit": 8.78, "document": {...} }, ... ], "model": "...",
    /// "usage": { ... } }` sorted by `relevance_score` descending.
    ///
    /// `relevance_score` is sigmoid-normalized to `[0, 1]` so clients
    /// can threshold consistently (matches Cohere `/v1/rerank`).
    /// `logit` is the raw pre-sigmoid output for callers (e.g. parity
    /// tests) that need to compare against an upstream model's raw
    /// score. `index` is the original position in the input
    /// `documents` array so clients can reorder their own copy without
    /// `return_documents`.
    private func handleRerank(context: ChannelHandlerContext, body: ByteBuffer) {
        guard let json = parseJSON(body) else {
            sendJSON(context: context, status: .badRequest,
                     body: ["error": "Invalid JSON"])
            return
        }
        guard let name = ollamaModelName(json) else {
            sendJSON(context: context, status: .badRequest,
                     body: ["error": "Missing 'model' field"])
            return
        }
        guard let query = json["query"] as? String, !query.isEmpty else {
            sendJSON(context: context, status: .badRequest,
                     body: ["error": "Missing 'query' (string)"])
            return
        }
        guard let documents = json["documents"] as? [String], !documents.isEmpty else {
            sendJSON(context: context, status: .badRequest,
                     body: ["error": "Missing 'documents' (non-empty array of strings)"])
            return
        }
        guard let manifest = registry.getModel(name) else {
            sendJSON(context: context, status: .notFound, body: [
                "error": "reranker model '\(name)' not found. Install with: krill pull \(name)"
            ])
            return
        }
        guard manifest.family == .reranker else {
            sendJSON(context: context, status: .badRequest, body: [
                "error": "'\(name)' (family \(manifest.family.rawValue)) is not a reranker. Use a dedicated cross-encoder reranker, e.g. krill pull bge-reranker-v2-m3"
            ])
            return
        }

        let topN = (json["top_n"] as? Int) ?? documents.count
        let returnDocs = (json["return_documents"] as? Bool) ?? false
        var rerankOverride: EmbedDevice?
        if let raw = json["device"], !(raw is NSNull) {
            guard let d = EmbedDevice.parse(raw as? String) else {
                sendJSON(context: context, status: .badRequest, body: [
                    "error": "invalid 'device'; use one of: \(EmbedDevice.validValues)"])
                return
            }
            rerankOverride = d
        }
        // The same `embed_device` setting that places embedders places rerankers: a package named
        // `<reranker>-ane-lin8` serves the request on the Neural Engine, otherwise the GPU build does.
        let rerankRoute = EmbedDeviceRouter.route(
            requested: manifest.name, requestedDir: registry.modelPath(name), setting: embedDevice,
            override: rerankOverride,
            installedPackage: EmbedDeviceRouter.installedPackage(for: manifest.name, in: registry),
            coreML: ANEPlatform.coreMLAvailable)
        if let w = rerankRoute.warning, EmbedDeviceRouter.warned.first(manifest.name) {
            logger.warning("[rerank] \(w)")
        }
        let dir = registry.modelPath(name)
        let eventLoop = context.eventLoop
        nonisolated(unsafe) let ctx = context
        let rerank = rerankEngine
        let keepAlive = auxKeepAlive.rerank
        let keepAliveOverride = KeepAliveParse.seconds(from: json["keep_alive"])
        let modelName = manifest.name
        trace.setModel(modelName)

        let started = CFAbsoluteTimeGetCurrent()
        Task {
            guard await self.enterQueueOr503(ctx, eventLoop) else { return }
            defer { self.leaveQueue() }
            // Same keep-alive semantics as chat: hold the model while this
            // request runs, then arm the idle deadline (or unload for 0).
            await keepAlive.beginRequest()
            defer {
                Task {
                    // Arm the deadline from the END of the request, then unload
                    // right away if it is already due (keep_alive: 0).
                    await keepAlive.endRequest()
                    await keepAlive.touch(override: keepAliveOverride)
                    await keepAlive.evictIfDue { rerank.unload() }
                }
            }
            do {
                do {
                    try await rerank.load(directory: rerankRoute.directory)
                } catch where rerankRoute.device == .ane {
                    self.logger.warning("[rerank] ANE package \(rerankRoute.directory.lastPathComponent) failed to load (\(error)); serving \(modelName) on the GPU")
                    try await rerank.load(directory: dir)
                }
                let result = try rerank.score(
                    query: query, documents: documents)
                let totalNs = Int64(
                    (CFAbsoluteTimeGetCurrent() - started) * 1_000_000_000)

                // Sort by relevance score descending, keeping the
                // original index so clients can reorder their own
                // copy without `return_documents`.
                let pairs = result.scores.enumerated().sorted {
                    $0.element > $1.element
                }
                let kept = pairs.prefix(max(0, min(topN, pairs.count)))
                let results: [[String: Any]] = kept.map { (i, score) in
                    var entry: [String: Any] = [
                        "index": i,
                        "relevance_score": score,
                        "logit": result.logits[i],
                    ]
                    if returnDocs {
                        entry["document"] = ["text": documents[i]]
                    }
                    return entry
                }
                let response: [String: Any] = [
                    "model": modelName,
                    "results": results,
                    "usage": [
                        "prompt_tokens": result.totalTokens,
                        "total_tokens": result.totalTokens,
                    ],
                    "total_duration": totalNs,
                ]
                self.sendJSONOnLoop(
                    context: ctx, eventLoop: eventLoop,
                    status: .ok, body: response,
                    extraHeaders: [("x-krill-embed-device", rerank.isLoadedOnANE ? "ane" : "gpu")])
            } catch {
                let msg = String(describing: error).prefix(300)
                self.sendJSONOnLoop(
                    context: ctx, eventLoop: eventLoop,
                    status: .internalServerError,
                    body: ["error": "rerank failed: \(msg)"])
            }
        }
    }

    // MARK: - Decisions: POST /v1/decide and /v1/systemone

    /// Pick one option (or none), or answer yes/no, for each text. `model` is the name of an installed
    /// decision model. Body: `text` | `texts`, then `options` (+ `question`, `allow_none`) or `yes_no`.
    private func handleDecide(context: ChannelHandlerContext, body: ByteBuffer) {
        func fail(_ status: HTTPResponseStatus, _ message: String) {
            sendJSON(context: context, status: status, body: ["error": message])
        }
        guard let json = parseJSON(body) else { return fail(.badRequest, "Invalid JSON") }
        guard let name = ollamaModelName(json) else { return fail(.badRequest, "Missing 'model' field") }

        let texts: [String]
        if let one = json["text"] as? String, json["texts"] == nil {
            texts = [one]
        } else if let many = json["texts"] as? [String], !many.isEmpty, json["text"] == nil {
            texts = many
        } else {
            return fail(.badRequest, "Provide 'text' (string) or 'texts' (non-empty array of strings)")
        }
        if let raw = json["options"], !(raw is [String]) {
            return fail(.badRequest, "'options' must be an array of strings")
        }
        let yesNo = json["yes_no"] as? String
        let options = json["options"] as? [String]
        if json["yes_no"] != nil, yesNo?.isEmpty != false {
            return fail(.badRequest, "'yes_no' must be a non-empty question string")
        }
        if yesNo == nil, options?.isEmpty != false {
            return fail(.badRequest, "Provide 'options' (non-empty array of strings) or 'yes_no' (question string)")
        }
        if yesNo != nil, options != nil {
            return fail(.badRequest, "Provide 'options' or 'yes_no', not both")
        }
        if let q = json["question"], !(q is String) { return fail(.badRequest, "'question' must be a string") }
        if yesNo != nil, json["question"] != nil {
            return fail(.badRequest, "'question' goes with 'options'; for 'yes_no' the question is its value")
        }
        let optionCount = options?.count ?? 2
        let optionLimit = optionCount > DecisionModel.maxOptions && Registry.isValidModelName(name)
            ? DecisionModel.choiceOptionLimit(for: registry.modelPath(name)) : DecisionModel.maxOptions
        do { try DecisionModel.checkCounts(texts: texts.count, options: optionCount, optionLimit: optionLimit) } catch {
            return fail(.badRequest, String(describing: error))
        }
        if let a = json["allow_none"], !(a is Bool) { return fail(.badRequest, "'allow_none' must be a boolean") }
        let question = json["question"] as? String
        let allowNone = json["allow_none"] as? Bool ?? true

        runDecision(context: context, name: name, route: "decide",
                    keepAliveOverride: KeepAliveParse.seconds(from: json["keep_alive"])) { decide, model, manifest in
            let results: [[String: Any]]
            if let yesNo {
                results = try decide.yesNo(model, texts, question: yesNo).map { ["answer": $0.answer, "p_yes": $0.pYes] }
            } else {
                results = try decide.choose(model, texts, options: options ?? [], question: question, allowNone: allowNone)
                    .map {
                        ["label": $0.label as Any? ?? NSNull(), "index": $0.index as Any? ?? NSNull(),
                         "scores": $0.scores, "p_none": $0.pNone]
                    }
            }
            return ["model": manifest.name, "results": results]
        }
    }

    private func handleTune(context: ChannelHandlerContext, body: ByteBuffer) {
        func fail(_ message: String) {
            sendJSON(context: context, status: .badRequest, body: ["error": message])
        }
        guard let json = parseJSON(body) else { return fail("Invalid JSON") }
        guard let model = json["model"] as? String, !model.isEmpty else { return fail("Missing 'model' field") }
        guard let name = json["name"] as? String, !name.isEmpty else { return fail("Missing 'name' field") }
        guard let rows = json["examples"] as? [Any] else { return fail("'examples' must be an array") }
        let options = DecisionTuneOptions()
        let registry = self.registry
        do {
            let examples = try rows.enumerated().map {
                try DecisionTuneExample(json: $0.element as? [String: Any], number: $0.offset + 1)
            }
            try options.validate(examples: examples)
            try registry.requireAvailableModelName(name)
            runDecision(context: context, name: model, route: "tune", keepAliveOverride: nil, forTuning: true) {
                decide, model, manifest in
                let report = try decide.tune(model, base: manifest, name: name, examples: examples,
                                             options: options, registry: registry)
                return ["name": report.accepted ? name as Any : NSNull(), "report": report.jsonObject]
            }
        } catch {
            fail(String(describing: error))
        }
    }

    private func handleSystemOne(context: ChannelHandlerContext, body: ByteBuffer) {
        do {
            let request = try SystemOneRequest(body)
            runDecision(context: context, name: request.model, route: "systemone",
                        keepAliveOverride: request.keepAlive) { decide, model, _ in
                try request.response(using: decide, model: model)
            }
        } catch SystemOneRequest.ParseError.textTooLarge {
            sendJSON(context: context, status: .payloadTooLarge,
                     body: ["error": "text and schema must not exceed 64 KiB"])
        } catch SystemOneRequest.ParseError.invalid(let message) {
            sendJSON(context: context, status: .badRequest, body: ["error": message])
        } catch {
            sendJSON(context: context, status: .badRequest, body: ["error": "Invalid JSON"])
        }
    }

    private func runDecision(
        context: ChannelHandlerContext, name: String, route: String, keepAliveOverride: Int?, forTuning: Bool = false,
        score: @escaping @Sendable (DecisionEngine, DecisionModel, ModelManifest) throws -> [String: Any]
    ) {
        guard let manifest = registry.getModel(name) else {
            return sendJSON(context: context, status: .notFound, body: ["error": "decision model not found"])
        }
        guard manifest.family == .decision else {
            return sendJSON(context: context, status: .badRequest,
                            body: ["error": "'\(name)' (family \(manifest.family.rawValue)) is not a decision model"])
        }
        let dir = registry.modelPath(name)
        let modelName = manifest.name

        let eventLoop = context.eventLoop
        nonisolated(unsafe) let ctx = context
        let decide = decisionEngine
        let keepAlive = auxKeepAlive.decide
        trace.setModel(modelName)

        Task {
            guard await self.enterQueueOr503(ctx, eventLoop) else { return }
            defer { self.leaveQueue() }
            await keepAlive.beginRequest()
            defer {
                Task {
                    await keepAlive.endRequest()
                    await keepAlive.touch(override: keepAliveOverride)
                    await keepAlive.evictIfDue { decide.unload() }
                }
            }
            do {
                let model = try await decide.load(directory: dir, forTuning: forTuning)
                let response = try score(decide, model, manifest)
                self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop, status: .ok,
                                    body: response)
            } catch let e as DecisionError {
                self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop, status: .badRequest,
                                    body: ["error": e.description])
            } catch let e as Registry.RegistryError {
                self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop, status: .badRequest,
                                    body: ["error": e.description])
            } catch {
                self.logger.error("[\(route)] failed: \(String(describing: error).prefix(300))")
                self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop, status: .internalServerError,
                                    body: ["error": "\(route) failed"])
            }
        }
    }

    // MARK: - Embeddings: /api/embed, /api/embeddings, /v1/embeddings

    private enum EmbedStyle {
        case openAI       // POST /v1/embeddings
        case ollamaBatch  // POST /api/embed
        case ollamaLegacy // POST /api/embeddings (single "prompt")
    }

    /// Extract the inputs of an embeddings request across the three shapes
    /// (`input` string | [string | content-part item] for OpenAI/Ollama-batch;
    /// `prompt` string for the Ollama legacy endpoint, text only). Plain strings
    /// parse exactly as before; content parts (images) are described in
    /// `EmbeddingInputParser`. Returns nil for the classic "missing input" case.
    private func embedInputs(_ json: [String: Any], style: EmbedStyle) throws -> [EmbeddingInput]? {
        if style == .ollamaLegacy {
            if let p = json["prompt"] as? String { return [EmbeddingInput(text: p)] }
            return nil
        }
        guard let raw = json["input"], !(raw is NSNull) else { return nil }
        if let arr = raw as? [Any], arr.isEmpty { return nil }
        return try EmbeddingInputParser.parse(raw)
    }

    private func handleEmbeddings(context: ChannelHandlerContext,
                                  body: ByteBuffer, style: EmbedStyle) {
        guard let json = parseJSON(body) else {
            sendJSON(context: context, status: .badRequest, body: ["error": "Invalid JSON"])
            return
        }
        guard let name = ollamaModelName(json) else {
            sendJSON(context: context, status: .badRequest,
                     body: ["error": "Missing 'model' field"])
            return
        }
        let rawInputs: [EmbeddingInput]
        do {
            guard let parsed = try embedInputs(json, style: style), !parsed.isEmpty else {
                sendJSON(context: context, status: .badRequest, body: [
                    "error": style == .ollamaLegacy
                        ? "Missing 'prompt' (string)"
                        : "Missing 'input' (string or array of strings or content-part items)"
                ])
                return
            }
            rawInputs = parsed
        } catch {
            sendJSON(context: context, status: .badRequest, body: ["error": "\(error)"])
            return
        }
        // Optional `instruction` (literal prefix), `task` (named prompt from the
        // model's sentence-transformers table) and `dimensions` (Matryoshka
        // truncation). Instruction-tuned decoder embedders (e5-mistral,
        // gte-Qwen2, SFR, bge-gemma2) need their query-side prompt (e.g.
        // "Instruct: ...\nQuery: "); callers pass it for queries and omit it for
        // documents. The engine applies the prefix and validates against the
        // loaded model.
        let options: EmbeddingRequestOptions
        do {
            options = try EmbeddingRequestOptions.parse(json)
        } catch {
            sendJSON(context: context, status: .badRequest, body: ["error": "\(error)"])
            return
        }
        let inputs = rawInputs
        guard let manifest = registry.getModel(name) else {
            sendJSON(context: context, status: .notFound, body: [
                "error": "embedding model '\(name)' not found. Install with: krill pull \(name)"
            ])
            return
        }
        let dir = registry.modelPath(name)
        // `embed_device` / KRILL_EMBED_DEVICE decides whether an EmbeddingGemma 2 text request
        // runs on the GPU (MLX) or the Neural Engine package. A request may pin the device with
        // a `device` field (e.g. a bulk corpus job that must stay on the full-precision GPU build).
        var deviceOverride: EmbedDevice?
        if let raw = json["device"], !(raw is NSNull) {
            guard let d = EmbedDevice.parse(raw as? String) else {
                sendJSON(context: context, status: .badRequest, body: [
                    "error": "invalid 'device'; use one of: \(EmbedDevice.validValues)"])
                return
            }
            deviceOverride = d
        }
        let initialRoute = EmbedDeviceRouter.route(
            requested: manifest.name, requestedDir: dir, setting: embedDevice, override: deviceOverride,
            installedPackage: EmbedDeviceRouter.installedPackage(for: manifest.name, in: registry),
            coreML: ANEPlatform.coreMLAvailable)
        if let w = initialRoute.warning, EmbedDeviceRouter.warned.first(manifest.name) {
            logger.warning("[embed] \(w)")
        }
        // BERT/nomic encoders are family .bert; decoder-LLM embedders (gte-Qwen2,
        // e5-mistral) keep their causal family (.qwen/.mistral/...) but ship a
        // sentence-transformers pooling head, which the engine detects on disk.
        guard manifest.family == .bert
                || EmbeddingEngine.isDecoderEmbedder(directory: dir) else {
            sendJSON(context: context, status: .badRequest, body: [
                "error": "'\(name)' (family \(manifest.family.rawValue)) is not a sentence-embedding model. Use a dedicated embedding model, e.g. krill pull bge-small-en"
            ])
            return
        }

        let eventLoop = context.eventLoop
        nonisolated(unsafe) let ctx = context
        let embed = embedEngine
        let keepAlive = auxKeepAlive.embed
        let keepAliveOverride = KeepAliveParse.seconds(from: json["keep_alive"])
        let modelName = manifest.name
        trace.setModel(modelName)

        let started = CFAbsoluteTimeGetCurrent()
        Task {
            var route = initialRoute
            var servedBy = "gpu"
            guard await self.enterQueueOr503(ctx, eventLoop) else { return }
            defer { self.leaveQueue() }
            await keepAlive.beginRequest()
            // Media requests also hold (and later re-arm) their tower's own clock.
            let towers = self.towerControllers(for: inputs)
            for t in towers { await t.beginRequest() }
            defer {
                Task {
                    // Arm the deadline from the END of the request, then unload
                    // right away if it is already due (keep_alive: 0). Check and
                    // unload are one actor step, so a request that begins in
                    // between cannot lose its model.
                    await keepAlive.endRequest()
                    await keepAlive.touch(override: keepAliveOverride)
                    await keepAlive.evictIfDue { embed.unload() }
                    for t in towers {
                        await t.endRequest()
                        await t.touch(override: keepAliveOverride)
                    }
                    if towers.contains(where: { $0 === self.auxKeepAlive.vision }) {
                        await self.auxKeepAlive.vision.evictIfDue { embed.unloadVisionTower() }
                    }
                    if towers.contains(where: { $0 === self.auxKeepAlive.audio }) {
                        await self.auxKeepAlive.audio.evictIfDue { embed.unloadAudioTower() }
                    }
                }
            }
            do {
                do {
                    try await embed.load(directory: route.directory, fallbackDirectory: route.fallbackDirectory)
                } catch where route.device == .ane && route.fallbackDirectory != nil {
                    // The ANE package would not open (corrupt, Core ML refused it): keep serving on the GPU.
                    self.logger.warning("[embed] ANE package \(route.directory.lastPathComponent) failed to load (\(error)); serving \(modelName) on the GPU")
                    route = EmbedDeviceRouter.Decision(directory: dir, fallbackDirectory: nil, device: .gpu, warning: nil)
                    try await embed.load(directory: dir)
                }
                let result = try embed.embed(inputs: inputs, options: options)
                servedBy = result.servedBy.rawValue
                self.trace.setEmbed(device: servedBy, promptTokens: result.promptTokens, inputs: inputs.count)
                self.logger.debug("[embed] \(modelName): \(inputs.count) input(s) served by \(servedBy)")
                let totalNs = Int64((CFAbsoluteTimeGetCurrent() - started) * 1_000_000_000)
                let response: [String: Any]
                switch style {
                case .openAI:
                    response = [
                        "object": "list",
                        "model": modelName,
                        "data": result.vectors.enumerated().map { i, v in
                            ["object": "embedding", "index": i, "embedding": v]
                        },
                        "usage": [
                            "prompt_tokens": result.promptTokens,
                            "total_tokens": result.promptTokens,
                        ],
                    ]
                case .ollamaBatch:
                    response = [
                        "model": modelName,
                        "embeddings": result.vectors,
                        "total_duration": totalNs,
                        "prompt_eval_count": result.promptTokens,
                    ]
                case .ollamaLegacy:
                    response = ["embedding": result.vectors.first ?? []]
                }
                self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop,
                                    status: .ok, body: response,
                                    extraHeaders: [("x-krill-embed-device", servedBy)])
            } catch let e as EmbeddingError {
                if case .invalidOption(let m) = e {
                    self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop,
                                        status: .badRequest, body: ["error": m])
                } else {
                    self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop,
                                        status: .internalServerError,
                                        body: ["error": "embedding failed: \(e)"])
                }
            } catch {
                let msg = String(describing: error).prefix(300)
                self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop,
                                    status: .internalServerError,
                                    body: ["error": "embedding failed: \(msg)"])
            }
        }
    }

    /// The `embed_device` block of `/v1/status`.
    private func embedDeviceStatus() -> [String: Any] {
        let pkgs = EmbedDeviceRouter.installedPackages(in: registry)
        let pkg = pkgs.first?.directory
        let coreML = ANEPlatform.coreMLAvailable
        return [
            "setting": embedDevice.rawValue,
            "effective": EmbedDeviceRouter.effective(
                setting: embedDevice, packageInstalled: pkg != nil, coreML: coreML).rawValue,
            "ane_package": pkg?.lastPathComponent ?? NSNull(),
            "ane_packages": pkgs.map { ["model": $0.model, "package": $0.directory.lastPathComponent] },
            "core_ml": coreML,
        ]
    }

    // MARK: - Ollama discovery: GET /api/ps

    /// Extract the model name from an Ollama request body (`model` or the
    /// legacy `name` field).
    private func ollamaModelName(_ json: [String: Any]?) -> String? {
        guard let json else { return nil }
        if let m = json["model"] as? String, !m.isEmpty { return m }
        if let n = json["name"] as? String, !n.isEmpty { return n }
        return nil
    }

    private func handleOllamaPS(context: ChannelHandlerContext) {
        // Empty pool: respond synchronously (no resident models, no async
        // hop). `activeRef.current == nil` iff nothing is resident - the
        // registry keeps the active mirror in step on eviction.
        guard activeRef.current != nil else {
            sendJSON(context: context, status: .ok, body: ["models": [[String: Any]]()])
            return
        }
        let pool = engines
        let reg = registry
        // A pinned model (keep_alive < 0) has no deadline; Ollama still
        // returns an expires_at, so report a far-future sentinel for it.
        let pinnedFallback = Date().addingTimeInterval(TimeInterval(KrillConfig.load().idleTimeout))
        let eventLoop = context.eventLoop
        nonisolated(unsafe) let ctx = context
        Task {
            // List EVERY resident model (Stage A-2 multi-model pool), each with
            // its own per-model keep-alive expiry, not just the active one.
            let models = await pool.residentInfo().map { info -> [String: Any] in
                let manifest = reg.getModel(info.name)
                return OllamaCompat.psEntry(
                    manifest: manifest, modelName: info.name,
                    sizeBytes: manifest?.sizeBytes ?? 0,
                    expiresAt: info.expiresAt ?? pinnedFallback)
            }
            self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop,
                                status: .ok, body: ["models": models])
        }
    }

    // MARK: - Ollama discovery: POST /api/show

    private func handleOllamaShow(context: ChannelHandlerContext, body: ByteBuffer) {
        guard let name = ollamaModelName(parseJSON(body)) else {
            sendJSON(context: context, status: .badRequest,
                     body: ["error": "Missing 'model' field"])
            return
        }
        let verbose = (parseJSON(body)?["verbose"] as? Bool) ?? false
        guard let manifest = registry.getModel(name) else {
            sendJSON(context: context, status: .notFound,
                     body: ["error": "model '\(name)' not found"])
            return
        }
        sendJSON(context: context, status: .ok,
                 body: OllamaCompat.showPayload(
                    for: manifest, verbose: verbose,
                    directory: registry.modelPath(manifest.name)))
    }

    // MARK: - OpenAI: GET /v1/models/{id}

    private func handleModelDetail(context: ChannelHandlerContext, id: String) {
        guard let manifest = registry.getModel(id) else {
            sendJSON(context: context, status: .notFound,
                     body: ["error": "model '\(id)' not found"])
            return
        }
        sendJSON(context: context, status: .ok, body: [
            "id": manifest.name,
            "object": "model",
            "owned_by": "local",
            "created": Int(manifest.pulledAt.timeIntervalSince1970),
        ])
    }

    // MARK: - Ollama lifecycle: DELETE /api/delete

    private func handleOllamaDelete(context: ChannelHandlerContext, body: ByteBuffer) {
        guard let name = ollamaModelName(parseJSON(body)) else {
            sendJSON(context: context, status: .badRequest,
                     body: ["error": "Missing 'model' field"])
            return
        }
        guard registry.hasModel(name) else {
            sendJSON(context: context, status: .notFound,
                     body: ["error": "model '\(name)' not found"])
            return
        }
        do {
            try registry.removeModel(name)
            sendJSON(context: context, status: .ok, body: ["status": "success"])
        } catch {
            sendJSON(context: context, status: .internalServerError,
                     body: ["error": "failed to delete '\(name)': \(error)"])
        }
    }

    // MARK: - Ollama lifecycle: POST /api/copy

    private func handleOllamaCopy(context: ChannelHandlerContext, body: ByteBuffer) {
        guard let json = parseJSON(body),
              let source = (json["source"] as? String) ?? (json["src"] as? String),
              let destination = (json["destination"] as? String) ?? (json["dst"] as? String),
              !source.isEmpty, !destination.isEmpty else {
            sendJSON(context: context, status: .badRequest,
                     body: ["error": "Missing 'source' or 'destination'"])
            return
        }
        guard Registry.isValidModelName(source),
              Registry.isValidModelName(destination) else {
            sendJSON(context: context, status: .badRequest, body: [
                "error": "Invalid model name: must not contain path separators, '..', or a leading '.'"
            ])
            return
        }
        guard let srcManifest = registry.getModel(source) else {
            sendJSON(context: context, status: .notFound,
                     body: ["error": "model '\(source)' not found"])
            return
        }
        let fm = FileManager.default
        let srcDir = registry.modelPath(source)
        let dstDir = registry.modelPath(destination)
        do {
            if fm.fileExists(atPath: dstDir.path) {
                try fm.removeItem(at: dstDir)
            }
            if fm.fileExists(atPath: srcDir.path) {
                try fm.copyItem(at: srcDir, to: dstDir)
            }
            let copied = ModelManifest(
                name: destination, family: srcManifest.family,
                params: srcManifest.params, quant: srcManifest.quant,
                source: srcManifest.source, context: srcManifest.context,
                files: srcManifest.files, draftPair: srcManifest.draftPair,
                chatTemplate: srcManifest.chatTemplate,
                sizeBytes: srcManifest.sizeBytes, pulledAt: Date(),
                // Preserve the source's Modelfile PARAMETER/TEMPLATE/SYSTEM
                // overrides — `/api/copy` must match `krill cp` (PR #18
                // rereview); dropping them silently de-customized the copy.
                overrides: srcManifest.overrides)
            try registry.saveManifest(copied)
            sendJSON(context: context, status: .ok, body: ["status": "success"])
        } catch {
            sendJSON(context: context, status: .internalServerError,
                     body: ["error": "copy failed: \(error)"])
        }
    }

    // MARK: - Ollama lifecycle: POST /api/blobs/:digest

    /// Digest blob store backing `ollama create` uploads. `/api/create`
    /// itself is Phase 2 (Modelfile); this provides shape-correct
    /// HEAD/POST so blob-precheck clients don't hard-fail.
    private func blobStorePath(_ digest: String) -> URL {
        let safe = digest.replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "..", with: "_")
        return registry.modelsDir.appendingPathComponent("blobs-sha")
            .appendingPathComponent(safe)
    }

    private func handleBlob(context: ChannelHandlerContext, method: HTTPMethod,
                            digest: String, body: ByteBuffer) {
        let path = blobStorePath(digest)
        switch method {
        case .HEAD:
            let exists = FileManager.default.fileExists(atPath: path.path)
            sendJSON(context: context, status: exists ? .ok : .notFound, body: [:])
        case .POST:
            do {
                try FileManager.default.createDirectory(
                    at: path.deletingLastPathComponent(),
                    withIntermediateDirectories: true)
                var buf = body
                let bytes = buf.readBytes(length: buf.readableBytes) ?? []
                try Data(bytes).write(to: path)
                sendJSON(context: context, status: .created, body: [:])
            } catch {
                sendJSON(context: context, status: .internalServerError,
                         body: ["error": "blob store failed: \(error)"])
            }
        default:
            sendJSON(context: context, status: .methodNotAllowed,
                     body: ["error": "blobs supports HEAD and POST"])
        }
    }

    // MARK: - Ollama lifecycle: POST /api/pull

    private func handleOllamaPull(context: ChannelHandlerContext, body: ByteBuffer) {
        guard let json = parseJSON(body), let name = ollamaModelName(json) else {
            sendJSON(context: context, status: .badRequest,
                     body: ["error": "Missing 'model' field"])
            return
        }
        let stream = (json["stream"] as? Bool) ?? true
        // Consult the model catalog as a fallback, exactly like the
        // `krill pull` CLI - so a catalog-only model discoverable via
        // GET /v1/catalog is also installable over HTTP.
        let catalog = ModelCatalogStore(baseDir: registry.baseDir)
        guard let resolved = AliasMap.resolve(name, catalog: catalog) else {
            sendJSON(context: context, status: .badRequest, body: [
                "error": "Cannot resolve '\(name)'. Use a known alias or an org/repo HuggingFace path."
            ])
            return
        }
        // Defense in depth: a crafted ref like "x/.." resolves to a name
        // that would escape the registry root. Reject before any pull.
        guard Registry.isValidModelName(resolved.name) else {
            sendJSON(context: context, status: .badRequest, body: [
                "error": "Invalid model name: must not contain path separators, '..', or a leading '.'"
            ])
            return
        }

        let reg = registry
        let eventLoop = context.eventLoop
        nonisolated(unsafe) let ctx = context

        let ndjson: @Sendable ([String: Any]) -> Void = { obj in
            guard let data = try? JSONSerialization.data(withJSONObject: obj) else { return }
            var b = ByteBufferAllocator().buffer(capacity: data.count + 1)
            b.writeBytes(data)
            b.writeString("\n")
            self.writeOnLoop(ctx, .body(.byteBuffer(b)), flush: true)
        }

        if stream {
            context.write(wrapOutboundOut(.head(ServerResponseHeads.ollamaStreaming(cors: self.corsHeaders()))), promise: nil)
        }

        Task {
            do {
                let puller = Puller(registry: reg)
                let progress: Puller.ProgressHandler = { done, total, file in
                    if stream {
                        if file == "done" {
                            ndjson(["status": "verifying sha256 digest"])
                        } else {
                            ndjson([
                                "status": "downloading \(file)",
                                "digest": file,
                                "total": total,
                                "completed": done,
                            ])
                        }
                    }
                }
                if stream { ndjson(["status": "pulling manifest"]) }
                _ = try await puller.pull(resolved, force: false, progress: progress)
                if stream {
                    ndjson(["status": "success"])
                    self.writeOnLoop(ctx, .end(nil), flush: true)
                } else {
                    self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop,
                                        status: .ok, body: ["status": "success"])
                }
            } catch {
                let msg = String(describing: error).prefix(300)
                if stream {
                    ndjson(["error": "pull failed: \(msg)"])
                    self.writeOnLoop(ctx, .end(nil), flush: true)
                } else {
                    self.sendJSONOnLoop(context: ctx, eventLoop: eventLoop,
                                        status: .internalServerError,
                                        body: ["error": "pull failed: \(msg)"])
                }
            }
        }
    }

    // MARK: - Ollama lifecycle: POST /api/create (WS-C)

    private func handleOllamaCreate(context: ChannelHandlerContext, body: ByteBuffer) {
        guard let json = parseJSON(body), let name = ollamaModelName(json) else {
            sendJSON(context: context, status: .badRequest,
                     body: ["error": "Missing 'model' field"])
            return
        }
        // Accept the `modelfile` string form (most common). The structured
        // {from, system, parameters,...} form maps onto the same parser by
        // synthesizing a Modelfile.
        var mfText = json["modelfile"] as? String
        if mfText == nil, let from = json["from"] as? String {
            var lines = ["FROM \(from)"]
            if let s = json["system"] as? String { lines.append("SYSTEM \(s)") }
            if let p = json["parameters"] as? [String: Any] {
                for (k, v) in p { lines.append("PARAMETER \(k) \(v)") }
            }
            if let t = json["template"] as? String { lines.append("TEMPLATE \(t)") }
            mfText = lines.joined(separator: "\n")
        }
        guard let mfText else {
            sendJSON(context: context, status: .badRequest,
                     body: ["error": "Missing 'modelfile' or 'from'"])
            return
        }
        let stream = (json["stream"] as? Bool) ?? true
        let reg = registry
        nonisolated(unsafe) let ctx = context

        let ndjson: @Sendable ([String: Any]) -> Void = { obj in
            guard let d = try? JSONSerialization.data(withJSONObject: obj) else { return }
            var b = ByteBufferAllocator().buffer(capacity: d.count + 1)
            b.writeBytes(d); b.writeString("\n")
            self.writeOnLoop(ctx, .body(.byteBuffer(b)), flush: true)
        }

        do {
            let mf = try ModelfileParser.parse(mfText)
            if stream {
                context.write(wrapOutboundOut(.head(ServerResponseHeads.ollamaStreaming(cors: self.corsHeaders()))), promise: nil)
                ndjson(["status": "reading modelfile"])
                ndjson(["status": "creating model layer"])
            }
            _ = try reg.createModel(name: name, from: mf)
            if stream {
                if let w = mf.adapterWarning { ndjson(["status": "warning: \(w)"]) }
                ndjson(["status": "success"])
                writeOnLoop(ctx, .end(nil), flush: true)
            } else {
                sendJSON(context: context, status: .ok, body: ["status": "success"])
            }
        } catch {
            let msg = String(describing: error).prefix(300)
            if stream {
                ndjson(["error": "\(msg)"])
                writeOnLoop(ctx, .end(nil), flush: true)
            } else {
                sendJSON(context: context, status: .badRequest,
                         body: ["error": "\(msg)"])
            }
        }
    }

    // MARK: - Model Management: POST /v1/models/load

    private func handleLoadModel(context: ChannelHandlerContext, body: ByteBuffer) {
        guard let json = parseJSON(body),
              let modelName = json["model"] as? String else {
            sendJSON(context: context, status: .badRequest,
                     body: ["error": "Missing 'model' field"])
            return
        }

        // Only allow loading models from the registry — no arbitrary filesystem paths.
        guard registry.hasModel(modelName) else {
            sendJSON(context: context, status: .notFound,
                     body: ["error": "Model '\(modelName)' not found. Install with: krill pull \(modelName)"])
            return
        }

        // Optional `keep_alive` (Ollama-compatible): pin/evict the model for
        // the rest of its resident life. `< 0` keeps it loaded indefinitely —
        // used by `krill launch` so an attached agent's multi-minute init can
        // never trip the idle evictor mid-session.
        let keepAlive = KeepAliveParse.seconds(from: json["keep_alive"])

        let eventLoop = context.eventLoop
        nonisolated(unsafe) let ctx = context
        let pool = engines

        Task {
            do {
                // Stage A: load into the resident pool (keeping prior models
                // resident up to MAX_LOADED_MODELS, evicting an idle LRU) and
                // make it active, instead of discarding the previously-loaded
                // model via engine.swap(). The old swap()/isSwapping fence
                // guarded against load-time eviction; that specific hazard is
                // now covered by the registry's in-flight-aware EVICTION (a
                // generating model is never chosen as an activate() victim).
                // Explicit teardown (POST /v1/models/unload -> unloadAll) is
                // still an immediate, deliberate force-unload as before, and
                // the idle evictor stays gated by keepAlive in-flight; neither
                // is changed here.
                let eng = try await pool.activate(name: modelName)
                if keepAlive != nil { await pool.touch(eng, keepAlive: keepAlive) }
                let model = eng.modelName ?? modelName
                let family = eng.family ?? "unknown"
                eventLoop.execute {
                    self.sendJSON(context: ctx, status: .ok, body: [
                        "status": "loaded",
                        "model": model,
                        "family": family
                    ])
                }
            } catch {
                let errMsg = String(describing: error).prefix(200)
                eventLoop.execute {
                    self.sendJSON(context: ctx, status: .internalServerError,
                                  body: ["error": "Failed to load model: \(errMsg)"])
                }
            }
        }
    }

    // MARK: - Model Management: POST /v1/models/unload

    private func handleUnloadModel(context: ChannelHandlerContext) {
        // Unload the whole resident pool (Stage A; per-model unload is a
        // later refinement). Matches the prior single-model behavior at
        // MAX_LOADED_MODELS=1.
        let pool = engines
        let eventLoop = context.eventLoop
        nonisolated(unsafe) let ctx = context
        Task {
            await pool.unloadAll()
            eventLoop.execute {
                self.sendJSON(context: ctx, status: .ok, body: ["status": "unloaded"])
            }
        }
    }

    // MARK: - Status: GET /v1/status

    private func handleStatus(context: ChannelHandlerContext) {
        // Process age from the kernel start time. (This used to be a per-connection `Date()`, so it
        // read 0 on every request.)
        let serverUptime = ProcessStats.uptimeSeconds()

        // Physical footprint includes Metal/MLX buffers; resident_size does not.
        let residentMB = Double(ProcessStats.physFootprintBytes()) / 1_048_576

        // Installed models
        let installed = registry.listModels().map { $0.name }

        let active = displayEngine
        var response: [String: Any] = [
            "status": active.isLoaded ? "ready" : "idle",
            "model_loaded": active.isLoaded,
            "uptime_seconds": Int(serverUptime),
            "memory_mb": Int(residentMB),
            "mlx_active_mb": EngineMemory.activeBytes / 1_048_576,
            "mlx_peak_mb": EngineMemory.peakBytes / 1_048_576,
            "installed_models": installed,
            "embed_device": embedDeviceStatus(),
            "version": KrillVersion
        ]

        if active.isLoaded {
            response["model"] = active.modelName ?? "unknown"
            response["family"] = active.family ?? "unknown"
            if let loadedAt = active.loadedAt {
                response["model_loaded_at"] = ISO8601DateFormatter().string(from: loadedAt)
                response["model_uptime_seconds"] = Int(Date().timeIntervalSince(loadedAt))
            }
        }

        sendJSON(context: context, status: .ok, body: response)
    }

    // MARK: - Discovery: GET /v1/catalog

    /// Return the catalog of pullable models: the built-in curated
    /// aliases plus any models from the on-disk catalog cache. Lets
    /// external tooling (managers, bots) discover what `krill pull`
    /// accepts without rebuilding the binary or shelling out to the
    /// CLI. Each model carries a `source` of `builtin` or `catalog`.
    private func handleCatalog(context: ChannelHandlerContext) {
        let store = ModelCatalogStore(baseDir: registry.baseDir)
        let cached = store.load()

        func row(
            alias: String, repo: String, family: String,
            params: String, quant: String, context ctx: Int, source: String
        ) -> [String: Any] {
            ["alias": alias, "repo": repo, "family": family,
             "params": params, "quant": quant, "context": ctx,
             "source": source]
        }

        let builtIn = AliasMap.allAliases
        var models: [[String: Any]] = builtIn.map { name, model in
            row(alias: name, repo: model.repo, family: model.family.rawValue,
                params: model.params, quant: model.quant,
                context: model.context, source: "builtin")
        }

        // Built-in aliases win: a catalog entry that collides with a
        // curated alias is dropped, mirroring `AliasMap.resolve`.
        let builtInNames = Set(builtIn.map { $0.shortName.lowercased() })
        for entry in cached?.models ?? []
        where !builtInNames.contains(entry.alias.lowercased()) {
            models.append(row(
                alias: entry.alias, repo: entry.repo,
                family: entry.family.rawValue, params: entry.params,
                quant: entry.quant, context: entry.context, source: "catalog"))
        }

        sendJSON(context: context, status: .ok, body: [
            "models": models,
            "builtin_count": builtIn.count,
            "catalog_count": cached?.models.count ?? 0,
        ])
    }

    // MARK: - Helpers

    /// Write a response part on the channel's event loop.
    /// If already on the event loop, writes immediately; otherwise dispatches via execute.
    func writeOnLoop(_ context: ChannelHandlerContext, _ part: HTTPServerResponsePart, flush: Bool = false) {
        if context.eventLoop.inEventLoop {
            if flush {
                context.writeAndFlush(wrapOutboundOut(part), promise: nil)
            } else {
                context.write(wrapOutboundOut(part), promise: nil)
            }
        } else {
            nonisolated(unsafe) let ctx = context
            context.eventLoop.execute {
                if flush {
                    ctx.writeAndFlush(self.wrapOutboundOut(part), promise: nil)
                } else {
                    ctx.write(self.wrapOutboundOut(part), promise: nil)
                }
            }
        }
    }

    // MARK: - Deep research

    /// POST /research — run Krill's in-process `DeepResearch` (plan → search →
    /// read → synthesize a cited answer) over the configured search backend, and
    /// return the answer + sources as JSON. Backend-agnostic: it uses whatever
    /// `search_backend` resolves to (DuckDuckGo by default, or Brave/Tavily/
    /// SearXNG). The agentic loop and the synthesis run here, so every Krill
    /// client gets deep research for free by POSTing `{ "question": "..." }`.
    ///
    /// Routed through `routeGenerate`, so it runs on the active (or requested)
    /// model. Body: `{ "question" | "q": String }`.
    private func handleResearch(context: ChannelHandlerContext, body: ByteBuffer) {
        guard let json = parseJSON(body),
              let raw = (json["question"] as? String) ?? (json["q"] as? String),
              !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else {
            sendJSON(context: context, status: .badRequest,
                     body: ["error": "research requires a non-empty 'question'."])
            return
        }
        let question = raw.trimmingCharacters(in: .whitespacesAndNewlines)

        let eng = engine
        guard eng.isLoaded else {
            sendJSON(context: context, status: .serviceUnavailable,
                     body: ["error": "no model loaded; load a model before /research."])
            return
        }
        // Degrade rather than 400: an unusable selected backend falls back to
        // the keyless default so /research always has something to search.
        let (backend, _) = WebSearchTool.resolveBackend()

        let maxTokens = 1536
        let el = context.eventLoop
        nonisolated(unsafe) let ctx = context
        Task {
            let webFetch = WebFetchTool()
            let research = DeepResearch(
                complete: { msgs in
                    let raw = await Self.collectGeneration(
                        eng.generate(messages: msgs, params: .greedy, maxTokens: maxTokens).stream)
                    // Strip reasoning-model <think> channel: otherwise it pollutes
                    // the planner's query list and leaks chain-of-thought into the
                    // answer (Krill defaults thinking-on).
                    return Self.stripThinking(raw)
                },
                backend: backend,
                fetch: { url, maxChars in
                    let args: [String: Any] = ["url": url, "max_chars": maxChars]
                    guard let data = try? JSONSerialization.data(withJSONObject: args),
                          let argsJSON = String(data: data, encoding: .utf8) else { return nil }
                    let r = await webFetch.run(argumentsJSON: argsJSON)
                    return r.isError ? nil : r.content
                })
            let report = await research.run(question: question, onProgress: { _ in })

            let answer: String
            if report.isEmpty {
                answer = "No sources could be gathered from the \(backend.name) "
                    + "index for this question."
            } else {
                let list = DeepResearch.sourcesList(report.sources)
                answer = report.text.isEmpty ? list : report.text + "\n\n" + list
            }
            let sourcesOut: [[String: String]] = report.sources.map {
                ["url": $0.url, "title": $0.title, "summary": $0.summary]
            }
            self.sendJSONOnLoop(context: ctx, eventLoop: el, status: .ok, body: [
                "question": question,
                "answer": answer,
                "backend": backend.name,
                "sources": sourcesOut,
            ])
        }
    }

    /// Collect a generation stream to a single string (drops on cancellation/EOS).
    private static func collectGeneration(_ stream: AsyncStream<TokenEvent>) async -> String {
        var out = ""
        for await event in stream {
            if Task.isCancelled { break }
            if event.isEnd { break }
            out += event.text
        }
        return out
    }

    /// Remove `<think>...</think>` reasoning blocks (and a dangling unclosed
    /// `<think>`) from a completion, so reasoning-model output works in the
    /// research loop: the planner gets clean queries, the answer carries no
    /// chain-of-thought.
    private static func stripThinking(_ s: String) -> String {
        var out = s
        while let start = out.range(of: "<think>") {
            if let end = out.range(of: "</think>", range: start.upperBound..<out.endIndex) {
                out.removeSubrange(start.lowerBound..<end.upperBound)
            } else {
                out.removeSubrange(start.lowerBound..<out.endIndex)
                break
            }
        }
        return out.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    func parseJSON(_ buffer: ByteBuffer) -> [String: Any]? {
        ServerParsing.jsonObject(from: buffer)
    }

    func sendJSON(
        context: ChannelHandlerContext,
        status: HTTPResponseStatus,
        body: [String: Any],
        extraHeaders: [(String, String)] = []
    ) {
        guard let data = try? JSONSerialization.data(withJSONObject: body) else {
            context.close(promise: nil)
            return
        }
        sendJSONData(context: context, status: status, data: data, extraHeaders: extraHeaders)
    }

    func sendJSONOnLoop(
        context: ChannelHandlerContext,
        eventLoop: EventLoop,
        status: HTTPResponseStatus,
        body: [String: Any],
        extraHeaders: [(String, String)] = []
    ) {
        guard let data = try? JSONSerialization.data(withJSONObject: body) else {
            writeOnLoop(context, .end(nil), flush: true)
            return
        }
        nonisolated(unsafe) let ctx = context
        eventLoop.execute {
            self.sendJSONData(context: ctx, status: status, data: data, extraHeaders: extraHeaders)
        }
    }

    func sendJSONData(
        context: ChannelHandlerContext,
        status: HTTPResponseStatus,
        data: Data,
        extraHeaders: [(String, String)] = []
    ) {
        var headers = HTTPHeaders()
        headers.add(name: "Content-Type", value: "application/json")
        headers.add(name: "Content-Length", value: "\(data.count)")
        for (k, v) in corsHeaders() { headers.add(name: k, value: v) }
        for (k, v) in extraHeaders { headers.add(name: k, value: v) }
        let head = HTTPResponseHead(version: .http1_1, status: status, headers: headers)
        if status.code >= 400 { recordErrorBody(data) }

        context.write(wrapOutboundOut(.head(head)), promise: nil)
        var buf = ByteBufferAllocator().buffer(capacity: data.count)
        buf.writeBytes(data)
        context.write(wrapOutboundOut(.body(.byteBuffer(buf))), promise: nil)
        context.writeAndFlush(wrapOutboundOut(.end(nil)), promise: nil)
    }

    /// Copy an error response's message onto the request trace so the event log says WHY it failed.
    private func recordErrorBody(_ data: Data) {
        guard let o = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let e = o["error"] else { return }
        if let s = e as? String { trace.setError(s) }
        else if let d = e as? [String: Any], let m = d["message"] as? String { trace.setError(m) }
        else { trace.setError("\(e)") }
    }
}
