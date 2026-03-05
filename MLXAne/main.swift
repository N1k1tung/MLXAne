//
//  main.swift
//  MLXAne
//
//  Created by Nikita Rodin on 4.02.25.
//

import CoreImage
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import AVFAudio

actor ChatEngine {
    private var session: ChatSession?
    let maxTokens = 50
    private var dualDiagnostics: DualDeviceDiagnostics
//    private let model: ModelConfiguration = LLMRegistry.qwen3_0_6b_4bit
//    private let model: ModelConfiguration = .init(directory: URL(filePath: "/Users/nrodin/models/gptoss20b_8bit"))
    private let model: ModelConfiguration = .init(directory: URL(filePath: "/Users/nrodin/models/nanbeige4.1_3b"))

    init(dualDiagnostics: DualDeviceDiagnostics) {
        self.dualDiagnostics = dualDiagnostics
    }

    private func reportANEDiagnostics(_ label: String) {
        let snapshot = ANE.diagnostics()
        print("[ANE] \(label): \(snapshot)")
        if snapshot.supportedOps > 0 && snapshot.aneDispatches == 0 {
            print("[ANE] No native ANE dispatch succeeded despite supported candidates. Set MLX_ANE_DEBUG=1 to inspect per-op routing/compile failures.")
        }
    }

    private func reportDualDiagnostics(_ label: String) {
        print("[DualDevice] \(label): \(dualDiagnostics)")
    }

    func loadSessionIfNeeded() async throws {
        if session != nil { return }

        let executionDevice = dualDiagnostics.defaultDevice

        guard executionDevice.isAvailable else {
            throw NSError(
                domain: "ChatEngine",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "\(executionDevice) backend is not available on this runtime."]
            )
        }
        guard Device.defaultDevice().deviceType == executionDevice.deviceType else {
            throw NSError(
                domain: "ChatEngine",
                code: 3,
                userInfo: [NSLocalizedDescriptionKey: "Default MLX device does not match configured execution mode."]
            )
        }
        print("Using execution device: \(executionDevice)")
        reportDualDiagnostics("startup")

        let time = try await measure {
            let modelFactory: ModelFactory = LLMModelFactory.shared
            print("Loading model \(model.name)")
            let modelContext = try await modelFactory.load(configuration: model, lazy: true)
            if dualDiagnostics.isDualModeEnabled {
                let policy = dualDiagnostics.policy
                let rewriteResult = rewriteModelForDualDevice(model: modelContext.model, policy: policy)
                dualDiagnostics.rewriteResult = rewriteResult
                print("[DualDevice] rewrite: \(rewriteResult)")
                modelContext.model.rebuildCaches()
            }
            eval(modelContext.model)
            self.session = ChatSession(
                modelContext,
                generateParameters: GenerateParameters(
                    maxTokens: maxTokens,
                    temperature: 0.0
                )
            )
        }
        print("Model loaded in \(time) seconds.")
    }

    func respond(to prompt: String) async throws {
        try await loadSessionIfNeeded()
        guard let session else { throw NSError(domain: "ChatEngine", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to initialize session."]) }
        ANE.resetDiagnostics()
        reportDualDiagnostics("request")
        reportANEDiagnostics("before")
        let time = try await measure {
            for try await response in session.streamDetails(to: prompt, images: [], videos: []) {
                switch response {
                case .chunk(let text):
                    print(text, terminator: "")
                    fflush(stdout)
                case .info(let info):
                    print("\nPP:\t\(info.promptTokensPerSecond)")
                    print("TG:\t\(info.tokensPerSecond)")
                case .toolCall(let tool):
                    print("tool call \(tool)")
                    break
                }

            }
        }
        reportANEDiagnostics("after")
        print("Responded in \(time) seconds.")
    }
}

@MainActor
final class Main {
    private let dualPolicy = DualDevicePolicy()
    private var engine: ChatEngine?

    private var isThinking = false {
        didSet {
            if isThinking {
                inputSource.pause()
            }
            else {
                inputSource.run()
            }
        }
    }
    private let runLoop = RunLoop.current
    private let inputSource = InputSource()

    func main() {
        let dualDiagnostics = DualDeviceDiagnostics.detect(policy: dualPolicy)
        let executionDevice = dualDiagnostics.defaultDevice

        guard executionDevice.isAvailable else {
            print("\(executionDevice) backend is not available. Exiting.")
            return
        }
        Device.setDefault(device: executionDevice)
        engine = ChatEngine(dualDiagnostics: dualDiagnostics)

        print("Using execution device: \(executionDevice)")
        print("[DualDevice] \(dualDiagnostics)")
        print("ANE private runtime available: \(ANE.runtimeIsAvailable)")
        if !ANE.runtimeIsAvailable {
            print("ANE private runtime unavailable reason: \(ANE.runtimeUnavailableReason)")
        }
        let debugSetting = ProcessInfo.processInfo.environment["MLX_ANE_DEBUG"] ?? "0 (default)"
        print("MLX_ANE_DEBUG=\(debugSetting)")
        print("ANE starts with native-runtime defaults. Set MLX_ANE_DEBUG=1 for verbose diagnostics.")
        print("Welcome to the Swift CLI app! Type 'bye' to exit.")

        inputSource.onInput = { [weak self] input in
            guard let self else { return }
            guard self.engine != nil else { return }

            guard !isThinking else { return }

            let prompt = input
            Task { [weak self] in
                await MainActor.run {
                    self?.isThinking = true
                }
                do {
                    try await self?.run(prompt: prompt)
                }
                catch {
                    print(error)
                }
                await MainActor.run {
                    self?.isThinking = false
                }
            }
        }
        runLoop.run()
    }

//    func resolvePrompt(configuration: ModelConfiguration) throws -> String {
//        let prompt = self.prompt ?? configuration.defaultPrompt
//        if prompt.hasPrefix("@") {
//            let names = prompt.split(separator: ",").map { String($0.dropFirst()) }
//            return try names.map { try String(contentsOfFile: $0) }.joined(separator: "\n")
//        } else {
//            return prompt
//        }
//    }

    func loadSession() async throws {
        guard let engine else { return }
        try await engine.loadSessionIfNeeded()
    }

    func run(prompt: String) async throws {
        guard let engine else { return }
        try await engine.respond(to: prompt)
    }

}

@MainActor
class InputSource {
    var onInput: ((String) -> Void)?
    private var isRunning = false
    private let queue = DispatchQueue.global(qos: .background)
    init() {
        run()
    }

    func pause() {
        self.isRunning = false
    }

    func run() {
        isRunning = true
        queue.async { [weak self] in
            guard let self else { return }
            // Background loop to read from stdin
            while true {
                if isRunning {
                    print("\nEnter a command:", terminator: " ")
                }
                guard var input = readLine() else {
                    Thread.sleep(forTimeInterval: 0.1)
                    continue
                }
                if input == "bye" {
                    exit(0)
                }
                if input.starts(with: "readfile:"), FileManager.default.fileExists(atPath: input.replacing("readfile:", with: "")) {
                    input = (try? String(contentsOfFile: input.replacing("readfile:", with: ""), encoding: .utf8)) ?? input
                }
                print("input length: \(input.count)")
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    if self.isRunning {
                        self.onInput?(input)
                    }
                }
                Thread.sleep(forTimeInterval: 0.1)
            }
        }
    }
}

Main().main()

/// Argument package for adjusting and reporting memory use.
struct MemoryTracker: Sendable {

    var memoryStats = false

    var cacheSize: Int?

    var memorySize: Int?

    var startMemory: GPU.Snapshot?

    mutating func start<L>(_ load: @Sendable () async throws -> L) async throws -> L {
        if let cacheSize {
            Memory.cacheLimit = cacheSize * 1024 * 1024
        }

        if let memorySize {
            Memory.memoryLimit = memorySize * 1024 * 1024
        }

        let result = try await load()
        startMemory = Memory.snapshot()

        return result
    }

    mutating func start() {
        if let cacheSize {
            Memory.cacheLimit = cacheSize * 1024 * 1024
        }

        if let memorySize {
            Memory.memoryLimit = memorySize * 1024 * 1024
        }

        startMemory = Memory.snapshot()
    }

    func reportCurrent() {
        if memoryStats {
            let memory = Memory.snapshot()
            print(memory.description)
        }
    }

    func reportMemoryStatistics() {
        if memoryStats, let startMemory {
            let endMemory = Memory.snapshot()

            print("=======")
            print("Memory size: \(Memory.memoryLimit / 1024)K")
            print("Cache size:  \(Memory.cacheLimit / 1024)K")

            print("")
            print("=======")
            print("Starting memory")
            print(startMemory.description)

            print("")
            print("=======")
            print("Ending memory")
            print(endMemory.description)

            print("")
            print("=======")
            print("Growth")
            print(startMemory.delta(endMemory).description)

        }
    }
}

enum Models {
    fileprivate static let local_devstral24B6bit = ModelConfiguration(
        directory: userDir
            .appendingPathComponent("mlx_model"),
        defaultPrompt: "You are a coding assistant, user will ask you to remember a codebase or write new code in it according to his needs using remembered code when possible"
    )

    fileprivate static let mistral24B6bit = ModelConfiguration(
        id: "mlx-community/Mistral-Small-24B-Instruct-2501-6bit",
        defaultPrompt: "You are a coding assistant, user will ask you to remember a codebase or write new code in it according to his needs using remembered code when possible"
    )

    fileprivate static let local_mistral24B6bit = ModelConfiguration(
        directory: userDir
            .appendingPathComponent(".cache/huggingface/hub/models--mlx-community--Mistral-Small-24B-Instruct-2501-6bit")
            .appendingPathComponent("snapshots/cea4074aab7a87d6638060c9301490e59477fc60"),
        defaultPrompt: "You are a coding assistant, user will ask you to remember a codebase or write new code in it according to his needs using remembered code when possible"
    )

    fileprivate static let qwenCoder1_5B4bit = ModelConfiguration(
        id: "mlx-community/Qwen2.5-Coder-1.5B-4bit",
        defaultPrompt: "You are a coding assistant, user will ask you to remember a codebase or write new code in it according to his needs using remembered code when possible"
    )

    fileprivate static let qwenCoder0_5B8bit = ModelConfiguration(
        id: "mlx-community/Qwen2.5-Coder-0.5B-Instruct-8bit",
        defaultPrompt: "You are a coding assistant, user will ask you to remember a codebase or write new code in it according to his needs using remembered code when possible"
    )

    private static let userDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        .deletingLastPathComponent()
}
